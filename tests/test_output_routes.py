import pytest

from evalium.generation.output_routes import output_route


def patch(code):
    lines = code.splitlines()
    return ("--- a/lib.py\n+++ b/lib.py\n@@ -4 +15,%d @@\n-old\n" % len(lines)
            + "".join("+" + line + "\n" for line in lines))


@pytest.mark.parametrize("source", [
    "if flag:\n    result = [a]\nelse:\n    result = [a, b]",
    "if first:\n    return 1\nelif second:\n    return 2\nelse:\n    return 1",
    "match x:\n    case 'a': return x\n    case _: raise ValueError()",
    "if not value:\n    raise TypeError()\nreturn value",
    "if (flag\n        or switch):\n    return first\nreturn second",
])
def test_distinct_paths(source):
    info = output_route(patch(source))
    assert info['enabled']
    assert info['focus'] == dict(kind="alternative outcomes", path="lib.py", line=15)


@pytest.mark.parametrize("code", ["return value, status", "return {'code': item, 'body': text}",
                                  "return (\n    left,\n    right,\n)"])
def test_multiple_fields(code):
    assert output_route(patch(code))["focus"]["kind"] == "multiple returned fields"


@pytest.mark.parametrize("code", [
    "if x:\n    return 1\nelse:\n    return 1",
    "if x:\n    left = 2\nelse:\n    right = 3",
    '"""\nif ok:\n    return a\nelse:\n    return b\n"""',
    "return (item,)", "if first:\n    return value", "if broken(\n    return 1, 2, (",
])
def test_no_evidence(code):
    assert not output_route(patch(code))["enabled"]


def test_unrelated_context_and_hunk_boundaries():
    diff = "--- a/lib.py\n+++ b/lib.py\n@@ -1,3 +1,4 @@\n if ok:\n     return 1\n return 2\n+log()\n"
    assert not output_route(diff)["enabled"]
    assert not output_route(patch("if ok: return a") + "@@ -88 +90 @@\n+return b\n")["enabled"]
    assert not output_route(patch("return a, b").replace('lib.py', 'tests/test_app.py'))['enabled']


def test_clipped_hunk_with_nested_switch():
    diff = patch("    arg,\n):\n    if enabled:\n        if filled:\n            x = [a, b]\n"
                 "        else:\n            x = [a]\n    else:\n        other()")
    assert output_route(diff)['focus']['line'] == 18


def test_unparseable_hunk_does_not_prompt():
    assert not output_route("+++ b/lib.py\n@@ invalid @@\n+if x is None:")["enabled"]


def test_assertion_equality_does_not_imply_a_boundary():
    from evalium.generation.output_routes import input_strategy
    plan = dict(trigger="Compute an offset", behavior="Return prior observation",
                assertions="The previous value must equal the first row")
    assert input_strategy({"kind": "alternative outcomes"}, plan) == "input_branch"
