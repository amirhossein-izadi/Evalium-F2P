"""Explicit, resumable transfer of completed local spans using the OpenTelemetry SDK encoder."""
from base64 import b64decode
from contextlib import closing
from hashlib import sha256
import json
import os
import sqlite3
from urllib.parse import unquote, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request

from google.protobuf.json_format import MessageToDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import SpanContext, Status, StatusCode

from ..cache import file_lock
from .journal import read_db, metadata


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


RESOURCE = Resource({"service.name": "evalium-worker"})
SCOPE = InstrumentationScope("evalium")


def recorded_span(row, project=None):
    fields = metadata(json.loads(row["attrs"]))
    attrs = {"evalium." + k: v for k, v in fields.items()}
    if project:
        attrs["langsmith.trace.session_name"] = project
    for key in ("arm", "instance", "outcome"):
        if key in fields:
            attrs["langfuse.observation.metadata." + key] = fields[key]
    if "estimated_cost_usd" in fields:
        attrs["mlflow.llm.cost"] = json.dumps({"input_cost": fields["estimated_input_usd"],
                                               "output_cost": fields["estimated_output_usd"],
                                               "total_cost": fields["estimated_cost_usd"]})
        attrs["langsmith.metadata.estimated_cost_usd"] = fields["estimated_cost_usd"]
    if "reported_cost_usd" in fields:
        attrs["langsmith.metadata.reported_cost_usd"] = fields["reported_cost_usd"]
    if row["name"] in {"llm.call", "auxiliary.embedding", "auxiliary.decision"}:
        attrs.update({"langfuse.observation.type": "generation", "gen_ai.operation.name": "chat",
                      "gen_ai.request.model": fields["model"]})
        attrs["langsmith.span.kind"] = "llm"
        if row["name"] == "auxiliary.embedding":
            attrs.update({"langsmith.span.kind": "embedding", "gen_ai.operation.name": "embeddings"})
        if "reported_cost_usd" in fields:
            attrs["langfuse.observation.cost_details"] = json.dumps({"total": fields["reported_cost_usd"]})
        counters = {"input_tokens": "input_tokens", "output_tokens": "output_tokens",
                    "reasoning_tokens": "reasoning.output_tokens",
                    "cache_read_tokens": "cache_read.input_tokens", "cache_write_tokens": "cache_creation.input_tokens"}
        for field, key in counters.items():
            if field in fields:
                attrs["gen_ai.usage." + key] = fields[field]
    elif row["name"].startswith("tool."):
        attrs.update({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": row["name"].removeprefix("tool.")})
    elif row["name"] in {"agent.draft", "agent.refine"}:
        attrs["gen_ai.operation.name"] = "invoke_agent"
    def context(span_id):
        return SpanContext(trace_id=int(row["trace"], 16), span_id=int(span_id, 16), is_remote=False)
    return ReadableSpan(name=row["name"], context=context(row["id"]), parent=context(row["parent"]) if row["parent"] else None,
                        start_time=row["start_ns"], end_time=row["end_ns"], attributes=attrs, resource=RESOURCE,
                        instrumentation_scope=SCOPE, status=Status(StatusCode.ERROR if row["state"] == "error" else StatusCode.OK))


def payload(rows, protocol, project=None):
    message = encode_spans([recorded_span(row, project) for row in rows])
    if protocol == "http/protobuf":
        return message.SerializeToString()
    # OTLP/JSON uses hexadecimal trace/span IDs rather than ProtoJSON base64.
    data = MessageToDict(message, use_integers_for_enums=True)
    for resource in data["resourceSpans"]:
        for scope in resource["scopeSpans"]:
            for span in scope["spans"]:
                for key in ("traceId", "spanId", "parentSpanId"):
                    if key in span:
                        span[key] = b64decode(span[key]).hex()
    return json.dumps(data).encode()


def export(root, backend="otlp"):
    project = None
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")
    if backend == "langsmith":
        endpoint = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/") + "/otel/v1/traces"
        project = os.environ.get("LANGSMITH_PROJECT", "evalium")
    url = urlsplit(endpoint)
    if (not url.hostname or url.username or url.password or url.query or url.fragment or
            not (url.scheme == "https" or url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1"))):
        raise ValueError("Set OTEL_EXPORTER_OTLP_TRACES_ENDPOINT to an HTTPS or loopback traces URL")
    protocol = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/json")
    if backend == "langsmith":
        protocol = "http/protobuf"
    if protocol not in {"http/json", "http/protobuf"}:
        raise ValueError("Choose http/protobuf or http/json for OTEL_EXPORTER_OTLP_TRACES_PROTOCOL")
    mime = "application/x-protobuf" if protocol == "http/protobuf" else "application/json"
    headers = {}
    for part in os.environ.get("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "").split(","):
        if part:
            key, value = part.split("=", 1)
            headers[key.strip().lower()] = unquote(value.strip())
    if backend == "langsmith":
        from ..models.provider import credential
        headers = {"x-api-key": credential("LANGSMITH_API_KEY")}
        workspace = os.getenv("LANGSMITH_WORKSPACE_ID")
        if workspace:
            headers["x-tenant-id"] = workspace
    headers.update({"content-type": mime, "accept": mime})
    routing = {k: headers[k] for k in ("x-mlflow-workspace", "x-mlflow-experiment-id", "x-mlflow-run-id", "langsmith-project", "x-tenant-id") if k in headers}
    if project:
        routing["project"] = project
    key = json.dumps([endpoint, routing], sort_keys=True) if routing else endpoint
    dest = sha256(key.encode()).hexdigest()[:32]
    ledger = root / "telemetry" / ("export-" + dest + ".sqlite3")
    sent = 0
    with closing(read_db(root)) as source, file_lock(ledger.with_suffix(".lock")), closing(sqlite3.connect(ledger)) as ack:
        source.row_factory = sqlite3.Row
        ack.execute("CREATE TABLE IF NOT EXISTS sent (id TEXT PRIMARY KEY)")
        source.execute("ATTACH DATABASE ? AS ledger", (ledger.resolve().as_uri() + "?mode=ro",))
        while True:
            rows = source.execute("""SELECT * FROM spans WHERE end_ns IS NOT NULL AND
                NOT EXISTS (SELECT 1 FROM ledger.sent WHERE sent.id=spans.id) ORDER BY start_ns LIMIT 128""").fetchall()
            if not rows:
                break
            req = Request(endpoint, data=payload(rows, protocol, project), headers=headers, method="POST")
            with build_opener(NoRedirect()).open(req, timeout=15) as response:
                if response.status != 200:
                    raise RuntimeError("OTLP receiver did not confirm delivery")
                if response.headers.get_content_type() == "application/x-protobuf":
                    rejected = ExportTraceServiceResponse.FromString(response.read()).partial_success.rejected_spans
                else:
                    rejected = int(json.load(response).get("partialSuccess", {}).get("rejectedSpans", 0))
                if rejected:
                    raise RuntimeError("OTLP receiver rejected spans; batch retained for inspection and retry")
            ack.executemany("INSERT INTO sent VALUES (?)", [(r["id"],) for r in rows])
            ack.commit()
            sent += len(rows)
    return sent
