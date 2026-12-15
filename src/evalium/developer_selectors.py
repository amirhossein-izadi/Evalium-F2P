"""Translate frozen developer selectors and read verbose serial Django/unittest results.

This standard-library-only module is also mounted in historical worker images.
"""
import re
import subprocess
from pathlib import PurePosixPath

from .failure_paths import production_frames, traceback_exception_type, traceback_fingerprint
from .native_runner.recipes import COMMAND_RUNNERS, FUNCTION_RUNNERS
from .native_runner.selectors import DOTTED_ID, UNITTEST_DISPLAY as DISPLAY
from .native_runner.selectors import (
    function_selector, resolve_unittest_labels, unittest_label as django_label, unittest_source_selector,
)


def _source_paths(module):
    base = module.replace(".", "/")
    if not base.startswith("tests/"):
        base = "tests/" + base
    return (base + ".py", base + "/__init__.py")


def django_source_selector(root, display_selector):
    """Resolve a historical display ID to one repository-local review source."""
    return unittest_source_selector(root, django_label(display_selector), search_root="tests")


def frozen_patch_paths(root, patch):
    rows = subprocess.run(["git", "apply", "--numstat", "-z", "-"], cwd=root, input=patch,
                          capture_output=True, check=True).stdout.split(b"\0")
    return [row.split(b"\t", 2)[-1].decode() for row in rows if row]


def developer_panel(native, selectors, *, changed_files=None, root=None):
    """Build the existing testbed command with precisely the requested test IDs."""
    if (not selectors or any(not isinstance(s, str) or not s for s in selectors)
            or len(set(selectors)) != len(selectors)):
        return None
    command = native.get("command", [])
    current_env_tox = (native.get("family") == "tox" and "--current-env" in command
                       and command[-2:-1] == ["--"])
    if "pytest" in native or current_env_tox:
        for selector in selectors:
            path = PurePosixPath(selector.split("::")[0])
            if ("::" not in selector or path.suffix != ".py" or path.is_absolute()
                    or ".." in path.parts or selector.startswith("-")):
                return None
        if current_env_tox:
            # Evaluate exact pytest IDs in the same testbed interpreter. Keep
            # the original tox command for the independent pre-existing panel.
            return {"pytest": list(selectors), "options": [], "env": native.get("env", {})}
        return {**native, "pytest": list(selectors)}
    recipe = FUNCTION_RUNNERS.get(native.get("family"))
    if recipe:
        if not command or not all(function_selector(
            selector, search_root=recipe["search_root"], test_glob=recipe["test_glob"],
        ) for selector in selectors):
            return None
        panel = {**native, "function_selectors": list(selectors)}
        if changed_files is not None:
            panel["changed_test_files"] = list(changed_files)
        return panel
    search_root = COMMAND_RUNNERS.get(native.get("family"), {}).get("unittest_search_root")
    if search_root is None:
        return None
    if not command or not re.fullmatch(DOTTED_ID, command[-1], re.ASCII):
        return None
    labels = resolve_unittest_labels(selectors, root, changed_files, search_root=search_root)
    if labels is None:
        return None
    panel = {**native, "command": [*command[:-1], *labels.values()], "unittest_selectors": labels}
    panel.pop("django_selectors", None)
    return panel


def selector_observations(observations, selector):
    """Adapt runner events into the same observation shape as a generated test."""
    result = []
    for run in observations:
        status = run.get("calls", {}).get(selector, "unmeasured")
        failure = run.get("call_failures", {}).get(selector, {})
        if run.get("exit_code") not in (None, 0, 1):
            status = "runner_error"
        elif selector in run.get("setup_or_teardown_errors", []):
            status = "setup_error"
        elif run.get("skipped_subtests", {}).get(selector):
            # Match generated unittest evaluation, which abstains on skipped subtests.
            status = "subtest_skipped"
        elif status == "failed":
            status = "assertion_failure" if failure.get("exception") == "AssertionError" else "error"
        result.append({**failure, "status": status, "test": selector, "revision": run.get("revision"),
                       "detail": failure.get("detail", failure.get("message", ""))})
    return result


def _failure_detail(label, block):
    # Use the final traceback, since errors during exception handling can replace
    # the original failure. Abstain on fixture errors and inherited test frames
    # outside the selected module rather than treating them as behavioral flips.
    if "Traceback (most recent call last):" not in block:
        return None
    trace = block.rsplit("Traceback (most recent call last):", 1)[-1]
    module, _, method = label.rsplit(".", 2)
    endings = tuple("/" + path for path in _source_paths(module))
    frames = re.findall(r'^  File "([^"]+)", line (\d+), in (\S+)\s*$', trace, re.M)
    in_body = any(name == method and ("/" + path).endswith(endings)
                  for path, _, name in frames)
    exception = re.search(r"^([\w.]+)(?::[^\n]*)?$", trace, re.M)
    if not frames or not exception:
        return None
    # The remaining text can contain multiline messages and exception notes.
    return {"exception": exception[1].split(".")[-1], "exception_type": traceback_exception_type(exception[1]),
            "in_test_body": in_body,
            "failure_fingerprint": traceback_fingerprint(exception[0], trace[exception.end() + 1:]),
            "message": exception[0][:1200], "detail": block[-3500:], "production_frames": production_frames(frames)}


def unittest_command_result(process, selectors):
    """Never splice startup output into a verbose test event or join partial reports."""
    streams = {"stderr": process.stderr or "", "stdout": process.stdout or ""}
    reports = [key for key, text in streams.items()
               if any(DISPLAY.match(line) or re.match(r"^(?:Ran \d+ tests?\b|(?:FAIL|ERROR): |(?:OK|FAILED)(?:$| \())", line)
                      for line in text.splitlines())]
    if len(reports) != 1:
        result = django_result("", process.returncode, selectors)
        result["stream_error"] = "conflicting_reports" if reports else "missing_report"
        result["detail"] = "\n".join(text[-1900:] for text in streams.values())
        return result
    stream = reports[0]
    result = django_result(streams[stream], process.returncode, selectors)
    result["result_stream"] = stream
    return result


def django_result(output, exit_code, selectors):
    """Accept only a complete run whose exact node identities and totals agree."""
    result = {"status": "panel_failure", "exit_code": exit_code, "coverage_measured": False,
              "detail": output[-4000:], "calls": {}, "call_failures": {},
              "failure_details": {}, "setup_or_teardown_errors": []}
    by_label = {label: display for display, label in selectors.items()}
    if not by_label or len(by_label) != len(selectors):
        return result
    statuses = {}
    details = {}
    rows = output.splitlines()
    for i, line in enumerate(rows):
        match = DISPLAY.match(line)
        if match:
            label = django_label(match[0])
            tail = line[match.end():]
            if not tail and i + 1 < len(rows):
                # unittest prints the first line of the method docstring as
                # part of its description before the separator and status.
                description, separator, outcome = rows[i + 1].rpartition(" ... ")
                if not separator or DISPLAY.match(description):
                    return result
                tail = separator + outcome
            status = re.fullmatch(r" \.\.\. +(ok|OK|FAIL|ERROR|skipped(?: .*)?)", tail)
            if label not in by_label or label in statuses or not status:
                return result
            token = status[1]
            statuses[label] = "skipped" if token.startswith("skipped") else token.lower()
        elif line.startswith(("ERROR: ", "FAIL: ")):
            kind, display = line.split(": ", 1)
            label = django_label(display)
            if label not in by_label or label in details:
                return result
            end = i + 1
            while end < len(rows) and rows[end] not in {"=" * 70, "-" * 70}:
                end += 1
            # unittest separates a failure's description and traceback with a
            # dashed rule. The next rule or summary ends this failure block.
            if end == len(rows) or rows[end] != "-" * 70:
                return result
            start = end + 1
            end = start
            while end < len(rows) and rows[end] not in {"=" * 70, "-" * 70}:
                end += 1
            block = "\n".join(rows[start:end])
            details[label] = (kind.lower(), block)

    totals = re.findall(r"^Ran (\d+) tests? in [0-9.]+s\s*$", output, re.M)
    summary = re.findall(r"^(OK|FAILED)(?: \(([^)]+)\))?\s*$", output, re.M)
    if totals != [str(len(by_label))] or len(summary) != 1 or statuses.keys() != by_label.keys():
        return result
    failed = {label for label, status in statuses.items() if status in {"error", "fail"}}
    if (details.keys() != failed or any(kind != statuses[label] for label, (kind, _) in details.items())
            or exit_code != int(bool(failed)) or summary[0][0] != ("FAILED" if failed else "OK")):
        return result
    counts = {"errors": list(statuses.values()).count("error"), "failures": list(statuses.values()).count("fail"),
              "skipped": list(statuses.values()).count("skipped")}
    expected = {key + "=" + str(value) for key, value in counts.items() if value}
    reported = set(summary[0][1].split(", ")) if summary[0][1] else set()
    if expected != reported:
        return result
    for label, token in statuses.items():
        selector = by_label[label]
        if token in {"ok", "skipped"}:
            result["calls"][selector] = "passed" if token == "ok" else "skipped"
            continue
        _, block = details[label]
        evidence = _failure_detail(label, block)
        result["failure_details"][selector] = block[-2200:]
        if evidence:
            result["call_failures"][selector] = evidence
        if evidence and evidence["in_test_body"]:
            result["calls"][selector] = "failed"
        else:
            result["calls"][selector] = "error"
            result["setup_or_teardown_errors"].append(selector)
    if all(value == "passed" for value in result["calls"].values()):
        result["status"] = "passed"
    return result
