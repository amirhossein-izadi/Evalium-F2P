"""Exercise the real unittest callback with repo and candidate traceback frames."""
from types import SimpleNamespace
import unittest

import pytest

from evalium.sandbox import reference_verdict
from evalium.worker.candidate import run_suite


def observe(body, product="raise TypeError('bad value')"):
    from textwrap import indent

    namespace = {"unittest": unittest, "__name__": "sample"}
    exec(compile("def convert(x):\n" + indent(product, "    "), "/repo/lib.py", "exec"), namespace)
    source = "class Example(unittest.TestCase):\n    def test_value(self):\n" + indent(body, "        ")
    exec(compile(source, "/candidate.py", "exec"), namespace)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(namespace["Example"])
    return run_suite(suite, "/candidate.py", SimpleNamespace(expect=lambda method: None, finish=lambda: None))


def verdict(a, b):
    head = dict(status="passed", test=a["test"], revision="head")
    return reference_verdict([dict(x, revision="base") for x in [a, b]] + [head, head], object())


BODY = """for x in ('left', 'right'):
    with self.subTest(item=x):
        with self.assertRaises(ValueError):
            convert(x)
"""


def test_subtest_product_errors_require_the_same_evidence_on_every_repeat():
    first = observe(BODY)
    assert first["status"] == "error"
    assert first["subtest_failure_count"] == 2
    assert first["exception"] == "TypeError"
    assert verdict(first, observe(BODY))["behavioral_candidate"]
    for changed in (observe(BODY.replace("right", "other")),
                    observe(BODY, "if x == 'left': raise TypeError('bad value')\nraise ValueError()"),
                    observe(BODY, "raise TypeError('bad value' if x == 'left' else 'another')"),
                    observe(BODY, "\nraise TypeError('bad value')")):
        result = verdict(first, changed)
        assert not result["stable_flip"]
        assert result["instability_reason"] == "subtest_evidence_changed"


def test_standard_error_exclusions_still_apply_to_product_subtests():
    error = observe(BODY, "raise FileNotFoundError('missing')")
    assert error["status"] == "nonstandard_outcome"


@pytest.mark.parametrize("product", [
    "if x == 'left': raise TypeError()\nraise TypeError()",
    "raise (TypeError if x == 'left' else FileNotFoundError)()",
    "if x == 'left': return 2\nraise TypeError()",
    "try: raise RuntimeError()\nexcept RuntimeError: raise TypeError()",
])
def test_unrelated_or_chained_exceptions_do_not_inherit_first_trace(product):
    assert observe(BODY, product)["status"] == "nonstandard_outcome"


def test_test_side_error_cannot_be_attributed_to_product():
    assert observe(BODY.replace("convert(x)", "raise TypeError()"))["status"] == "nonstandard_outcome"


def test_later_subtest_cannot_hide_a_wrapped_invalid_keyword():
    result = observe("""with self.subTest(step=1):
    self.fail('first')
with self.subTest(step=2):
    try:
        convert(unknown=1)
    except TypeError as err:
        self.fail(str(err))
""")
    assert result["status"] == "assertion_failure"
    assert not verdict(result, result)["behavioral_candidate"]

def test_same_site_allows_distinct_input_errors_but_detects_nonfirst_type_changes():
    def run(kind):
        return observe(BODY, f"raise (TypeError if x == 'left' else {kind})('same')")

    first = run("RuntimeError")
    assert first["subtest_exception_types"] == ["builtins.RuntimeError", "builtins.TypeError"]
    assert verdict(first, run("RuntimeError"))["behavioral_candidate"]
    assert not verdict(first, run("IndexError"))["stable_flip"]
