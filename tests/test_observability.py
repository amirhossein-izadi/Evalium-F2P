"""Operate the worker journal during a run and exercise a real OTLP/HTTP round trip."""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sqlite3
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from evalium.cohort import cohort_directory
from evalium.observability.journal import recording, span, status
from evalium.observability.otlp import export


class TraceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "study"

    def test_live_lock_and_resume_distinguish_abandoned_work(self):
        with cohort_directory(self.root, False):
            with recording(self.root, assigned=1):
                with span("instance", instance="demo", prompt="PRIVATE"), span("sandbox.observe", revision="base"):
                    state = status(self.root, timeline=True)
                    self.assertTrue(state["worker_lock_held"])
                    self.assertEqual(len(state["open_spans"]), 3)
                    self.assertNotIn("PRIVATE", json.dumps(state))
                    self.assertEqual(state["timeline"][2]["parent_id"], state["timeline"][1]["span_id"])
        self.assertFalse(status(self.root)["worker_lock_held"])
        with closing(sqlite3.connect(self.root / "telemetry/traces.sqlite3")) as db:
            db.execute("UPDATE spans SET state='open', end_ns=NULL WHERE name='sandbox.observe'")
            db.commit()
        with recording(self.root, resumed=True):
            state = status(self.root, instance="demo")
            self.assertEqual(state["last_issues"][0]["state"], "interrupted")
            self.assertIsNone(state["last_issues"][0]["duration_ms"])
        self.assertEqual(status(self.root)["attempts"], 2)

    def test_sdk_encoder_preserves_binary_span_and_parent_ids(self):
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
        from evalium.observability.journal import read_db
        from evalium.observability.otlp import payload
        self.root.mkdir()
        with recording(self.root), span("llm.call", model="fixture"):
            pass
        with closing(read_db(self.root)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM spans ORDER BY start_ns").fetchall()
        message = ExportTraceServiceRequest.FromString(payload(rows, "http/protobuf"))
        parent, child = message.resource_spans[0].scope_spans[0].spans
        self.assertEqual(parent.trace_id.hex(), rows[0]["trace"])
        self.assertEqual(parent.span_id, child.parent_span_id)
        self.assertEqual(child.start_time_unix_nano, rows[1]["start_ns"])
        self.assertEqual(child.end_time_unix_nano, rows[1]["end_ns"])

    def test_export_receipts_partial_acceptance_and_privacy(self):
        calls = []
        class Receiver(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                assert self.path == "/v1/traces"
                calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"partialSuccess":{"rejectedSpans":"1"}}' if len(calls) == 1 else b'{}')

        self.root.mkdir()
        with recording(self.root):
            with span("llm.call", model="demo", source_code="SENSITIVE") as fields:
                fields.update(input_tokens=42, output_tokens=5, cache_read_tokens=20, dispatched=True,
                              cache_write_tokens=3, reasoning_tokens=4, reported_cost_usd=0)
        with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as httpd:
            thread = Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                url = "http://127.0.0.1:%s/v1/traces" % httpd.server_port
                with patch.dict(os.environ, {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": url, "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "",
                                             "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/json"}):
                    with self.assertRaisesRegex(RuntimeError, "rejected"):
                        export(self.root)
                    self.assertEqual(export(self.root), 2)
                    self.assertEqual(export(self.root), 0)
            finally:
                httpd.shutdown()
                thread.join()
        spans = calls[-1]["resourceSpans"][0]["scopeSpans"][0]["spans"]
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(spans[0]["spanId"], spans[1]["parentSpanId"])
        self.assertNotIn("SENSITIVE", json.dumps(calls))
        usage = {r["key"]: r["value"] for r in spans[1]["attributes"]}
        self.assertEqual(usage["gen_ai.usage.input_tokens"], {"intValue": "42"})
        self.assertEqual(usage["gen_ai.usage.cache_creation.input_tokens"], {"intValue": "3"})
        self.assertEqual(usage["gen_ai.usage.reasoning.output_tokens"], {"intValue": "4"})
        self.assertEqual(json.loads(usage["langfuse.observation.cost_details"]["stringValue"]), {"total": 0})
        self.assertEqual(status(self.root)["reported_tokens"]["input_tokens"], 42)
