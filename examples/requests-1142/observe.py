"""Run one reviewed control in a fresh interpreter, recording unittest's outcome."""
import importlib
import json
from pathlib import Path
import sys
import traceback
import unittest


def observe():
    try:
        import requests
        root = Path(__file__).resolve().parent
        if Path(requests.__file__).resolve().parent != root / "requests":
            raise RuntimeError("Loaded requests from outside the snapshot")
        module = importlib.import_module("test_candidate")
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        result = unittest.TestResult()
        suite.run(result)
        if result.testsRun != 1:
            return {"status": "runner_error", "count": result.testsRun}
        if result.errors:
            status, detail = "error", result.errors[0][1]
        elif result.failures:
            status, detail = "assertion_failure", result.failures[0][1]
        elif result.skipped or result.expectedFailures or result.unexpectedSuccesses:
            status, detail = "nonstandard_outcome", str(result.__dict__)
        else:
            status, detail = "passed", ""
        return {"status": status, "detail": detail}
    except Exception:
        return {"status": "load_error", "detail": traceback.format_exc()}


if __name__ == "__main__":
    print(json.dumps(observe()))
