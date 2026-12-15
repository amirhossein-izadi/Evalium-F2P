"""Independent two-revision evaluation in disposable, network-disabled containers."""
from dataclasses import replace
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid

from . import clock_replay
from .observability import span
from .patch_coordinates import source_patch
from .case import Case
from .failure_paths import exception_identity, normalize_temp_paths


def added_lines(patch: str) -> dict[str, list[int]]:
    files = {}
    path = None
    line = None
    for entry in patch.splitlines():
        if entry.startswith("diff --git "):
            path = line = None
        elif line is None and entry.startswith("+++ b/"):
            path = entry[6:]
            file = Path(path)
            if (file.suffix != ".py" or file.name.startswith("test_") or file.name.endswith("_test.py")
                    or file.name in {"tests.py", "test.py", "conftest.py"}
                    or file.parts[0] == "test" or {"tests", "doc", "docs"} & set(file.parts[:-1])):
                path = None
        elif entry.startswith("@@ "):
            match = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", entry)
            if not match:
                raise ValueError("Malformed hunk header")
            line = int(match[1])
        elif path and line is not None:
            if entry.startswith("+"):
                files.setdefault(path, []).append(line)
                line += 1
            elif entry.startswith(" "):
                line += 1
    return files


def execution_timeout(seconds=None):
    if seconds is None:
        return Case.sandbox_timeout_seconds
    if type(seconds) is not int or seconds <= 0:
        raise ValueError("sandbox_timeout_seconds must be a positive integer")
    return seconds


def configure_deadline(sandbox, seconds):
    """The case propagates the deadline to all derived snapshots via replace()."""
    deadline = execution_timeout(seconds)
    if deadline != getattr(sandbox.case, "sandbox_timeout_seconds", Case.sandbox_timeout_seconds):
        sandbox.case = replace(sandbox.case, sandbox_timeout_seconds=deadline)


def replay_deadline(sandbox, reports):
    """Use the original per-observation deadline for both authors and every variant."""
    if all("sandbox_timeout_seconds" not in row for row in reports):
        return  # Historical runs use the fresh sandbox default.
    values = {execution_timeout(row.get("sandbox_timeout_seconds")) for row in reports}
    if len(values) != 1:
        raise ValueError("Cannot compare different sandbox deadlines in the same replay")
    configure_deadline(sandbox, values.pop())


class Sandbox:
    def __init__(self, case: Case, image: str, *, platform=None, python="python", native_panel=None):
        self.case = case
        self.platform = platform
        self.python = python
        self.native_panel = native_panel
        self.image = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True
        ).strip()
        self.changed = added_lines(source_patch(case))

    def observe(self, revision, candidate, mode="candidate"):
        with span("sandbox.observe", instance=self.case.instance.instance_id, revision=revision, mode=mode, image_id=self.image) as fields:
            result = self._observe(revision, candidate, mode)
            fields["outcome"] = result["status"]
            return result

    def trace_access(self, focus, *, panel=None):
        return self._observe("base", b"", "trace_access", focus, trace_panel=panel)

    def _observe(self, revision, candidate, mode, focus=None, *, trace_panel=None):
        snapshot = {"base": self.case.base, "head": self.case.head}[revision]
        name = "evalium-" + uuid.uuid4().hex
        worker = Path(__file__).with_name("worker")
        native_runner = Path(__file__).with_name("native_runner")
        args = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only",
                "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--memory", "256m", "--pids-limit", "64", "--cpus", "1",
                "--tmpfs", "/tmp:rw,nosuid,nodev,size=16m", "--workdir", "/repo"]
        if self.platform:
            args.extend(["--platform", self.platform])
        if self.case.coverage_error:
            args.extend(["--env", "EVALIUM_COVERAGE_UNAVAILABLE=" + self.case.coverage_error])
        with tempfile.TemporaryDirectory() as tmp:
            test = Path(tmp) / "candidate.py"
            test.write_bytes(candidate)
            mounts = [(snapshot, "/repo"), (worker / "observe.py", "/observe.py"),
                      (worker, "/worker-lib/evalium_runtime/worker"),
                      (native_runner, "/worker-lib/evalium_runtime/native_runner"),
                      (test, "/candidate.py"), (self.case.coverage_lib, "/coverage-lib")]
            for module in ("developer_selectors.py", "failure_paths.py"):
                mounts.append((Path(__file__).with_name(module), "/worker-lib/evalium_runtime/" + module))
            if self.platform:
                mounts.append((snapshot, "/testbed"))
            for source, dest in mounts:
                args.extend(["--mount", f"type=bind,src={source.resolve()},dst={dest},readonly"])
            args.extend([self.image, self.python, "-I", "-B", "/observe.py", mode,
                         json.dumps(trace_panel or self.native_panel or self.case.instance.panel),
                         json.dumps(focus if focus is not None else self.changed if revision == "head" else {})])
            start = time.monotonic()
            deadline = execution_timeout(self.case.sandbox_timeout_seconds)
            try:
                proc = subprocess.run(args, capture_output=True, text=True, timeout=deadline)
                records = [s[15:] for s in proc.stdout.splitlines() if s.startswith("EVALIUM_RESULT=")]
                if proc.returncode or len(records) != 1:
                    result = {"status": "runner_error", "detail": (proc.stderr or proc.stdout)[-1800:]}
                else:
                    result = json.loads(records[0])
            except subprocess.TimeoutExpired:
                result = {"status": "timeout", "timeout_seconds": deadline, "operation": mode}
                try:
                    cleanup = subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
                    result["cleanup"] = "removed" if cleanup.returncode == 0 else "unconfirmed"
                except (subprocess.TimeoutExpired, OSError):
                    result["cleanup"] = "unconfirmed"
        return dict(result, revision=revision, seconds=round(time.monotonic() - start, 3))

    def verify(self, candidate, repeats):
        observations = [self.observe(side, candidate)
                        for _ in range(repeats) for side in ("base", "head")]
        result = reference_verdict(observations, self.case.instance)
        if result.get("instability_reason") == "failure_message_identity_changed":
            clock_replay.collect(
                observations[::2], observations[1::2],
                lambda second: self._observe("base", candidate, "confirm_clock", trace_panel={"second": second}),
            )
            result = reference_verdict(observations, self.case.instance)
        if result["failure_kind"] == "unattributed_exception":
            from .generation.api_evidence import public_keyword_change

            evidence = public_keyword_change(self.case, self.changed, candidate, result)
            if evidence:
                result["api_failure_evidence"] = evidence
        return result


def failure_signature(observation):
    """Compare full worker identities without treating legacy excerpts as full evidence."""
    kind = observation.get("exception")
    identity = exception_identity(observation)
    subtests = observation.get("subtest_failure_digest")
    if subtests is not None and not isinstance(subtests, str):
        return observation.get("test"), identity, observation.get("test_line"), None, None
    prefix = observation.get("test"), identity, observation.get("test_line"), subtests
    if subtests:
        return (*prefix, ("subtests", subtests))
    if "assertion_fingerprint" in observation or "assertion_scope" in observation:
        scope = observation.get("assertion_scope")
        fingerprint = observation.get("assertion_fingerprint")
        original = observation.get("failure_fingerprint")
        if (scope not in ("unordered-set-v1", "http-body-v1", "list-membership-v1",
                         "mock-call-v1", "generated-uuid-none-v1")
                or observation.get("status") != "assertion_failure" or identity != "builtins.AssertionError"
                or observation.get("in_test_body") is not True
                or not all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)
                           for x in (original, fingerprint))):
            return (*prefix, None)
        return (*prefix, (scope, fingerprint))
    if "failure_fingerprint" in observation:
        digest = observation["failure_fingerprint"]
        return (*prefix, ("message_v1", digest) if isinstance(digest, str) and digest else None)
    lines = (observation.get("detail") or "").rstrip().splitlines()
    if kind:
        for index in range(len(lines) - 1, -1, -1):
            if lines[index] == kind or lines[index].startswith(kind + ":"):
                lines = lines[index:]
                break
    legacy_detail = normalize_temp_paths("\n".join(lines))
    return (*prefix, legacy_detail or None)


def _instability_reason(before, after):
    """Report the first unmet repeatability requirement for a raw flip."""
    if any(r["status"] != "passed" for r in after):
        return "head_not_repeatable"
    if any(r["status"] != before[0]["status"] for r in before):
        return "base_status_changed"
    signatures = {failure_signature(r) for r in before}
    test = before[0].get("test")
    if len({s[0] for s in signatures}) > 1 or (test and any(r.get("test") != test for r in after)):
        return "test_identity_changed"
    if any(s[-1] is None for s in signatures):
        return "failure_identity_missing"
    if len({s[1:3] for s in signatures}) > 1:
        return "failure_location_or_type_changed"
    if len({s[3] for s in signatures}) > 1:
        return "subtest_evidence_changed"
    if len(signatures) > 1:
        return "failure_message_identity_changed"
    return None


def reference_verdict(observations, instance):
    """Apply the same repeated F2P attribution rule to either test origin."""
    before = [r for r in observations if r["revision"] == "base"]
    after = [r for r in observations if r["revision"] == "head"]
    raw = after[0]["status"] == "passed" and before[0]["status"] in {
        "assertion_failure", "error", "load_error"
    }
    reason = _instability_reason(before, after) if raw else None
    scope = before[0].get("assertion_scope")
    if reason == "failure_message_identity_changed" and clock_replay.confirmed(before, after):
        reason, scope = None, "clock-replay-v1"
    stable = raw and reason is None
    failure_kind = classify_base_failure(before[0], instance) if stable else None
    behavioral = stable and failure_kind in {"assertion_in_test", "product_exception", "configured_exception"}
    behavioral = behavioral and all(classify_base_failure(r, instance) == failure_kind for r in before)
    variation = {}
    if stable and scope and not before[0].get("subtest_failure_digest"):
        variation = {"stability_evidence": {
            "scope": scope,
            "distinct_messages": len({r["failure_fingerprint"] for r in before}),
        }}
    return {
        **variation,
        **({"instability_reason": reason} if reason else {}),
        "raw_flip": raw, "stable_flip": stable, "behavioral_candidate": behavioral,
        "failure_kind": failure_kind, "repeated_assertion_flip": behavioral and before[0]["status"] == "assertion_failure",
        "observations": observations,
    }


def classify_base_failure(observation, instance):
    if not observation.get("in_test_body"):
        return "outside_test_body"
    status, exception = observation["status"], observation.get("exception")
    if status == "assertion_failure" and exception == "AssertionError":
        if observation.get("wrapped_call_error") == "unexpected_keyword":
            return "unattributed_exception"
        return "assertion_in_test"
    if status != "error" or set(observation.get("exception_bases", [])) & {
            "ImportError", "SyntaxError", "MemoryError", "OSError", "RecursionError"} or exception in {
        "ImportError", "ModuleNotFoundError", "SyntaxError", "IndentationError", "TabError", "MemoryError",
        "PermissionError", "FileNotFoundError", "OSError", "TimeoutError", "ConnectionError", "RecursionError",
        "ConnectionRefusedError", "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError",
    }:
        return "setup_or_runtime_error"
    if (getattr(instance, "expected_base_status", None) == status and
            getattr(instance, "expected_base_exception", None) == exception):
        return "configured_exception"
    if observation.get("production_frames"):
        return "product_exception"
    return "unattributed_exception"
