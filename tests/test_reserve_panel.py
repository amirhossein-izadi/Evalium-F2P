from types import SimpleNamespace

from evalium.discrimination.automatic.proposals import offset_omissions
from evalium.discrimination.replay import calibration_order


def test_replacements_use_only_witness_results_and_preserve_failed_rows():
    pool = [{"id": n, "role": "partial_fix"} for n in range(5)]
    policy = dict(primary_count=2, partial_target=2, control_target=1, limit=3)
    panel = dict(variants=pool, reserve_policy=policy)
    for outcome, size in (("calibrated", 2), ("calibration_failed", 3)):
        report = {"variants": []}
        for v in calibration_order(panel, report):
            report["variants"].append(dict(v, status=outcome if not v["id"] else "calibrated"))
        assert len(report["variants"]) == size
        assert report["variants"][0]["status"] == outcome
        assert report["unused_reserve_ids"] == list(range(size, 5))


def test_offset_is_scoped_to_executed_changed_reads(tmp_path):
    (tmp_path / "a.py").write_text("x = a[i + j]\ny = a[i + f()]\na[i + j] = z\n")
    box = SimpleNamespace(changed={"a.py": [1, 2, 3]}, case=SimpleNamespace(head=tmp_path))
    assert not list(offset_omissions(box, {"a.py": [2, 3]}))
    item, = offset_omissions(box, {"a.py": [1, 2, 3]})
    assert item[2].startswith(b"x = a[i]\n")


def test_ranked_pool_favors_hit_span_then_different_mechanisms():
    from evalium.discrimination.automatic.ranking import ranked, touches_hit

    before = b"a\nb\nc\nd\n"
    changed = b"a\nX\nd\n"
    assert touches_hit(before, changed, [3])
    assert not touches_hit(before, changed, [4])
    def item(data, recipe):
        return ("lib.py", before, data, "partial_fix", recipe)
    pool = [item(before.replace(b"a", b"Z"), "unused"), item(changed, "undo"),
            item(before.replace(b"c", b"Y"), "undo"), item(before.replace(b"c", b"K"), "guard")]
    assert list(ranked(pool, {})) == pool
    assert list(ranked(pool, {"lib.py": [3]})) == [pool[1], pool[3], pool[2], pool[0]]


def test_multiline_conditions_require_a_hit_and_preserve_the_control_ast(tmp_path):
    import ast
    from evalium.discrimination.automatic.proposals import replace_expression
    from evalium.discrimination.automatic.ranking import guard_recipes

    code = b"if (\n    x > 3 and\n    y < 5\n):\n    answer = x\n"
    (tmp_path / "lib.py").write_bytes(code)
    box = SimpleNamespace(changed={"lib.py": [1, 2, 3]}, case=SimpleNamespace(head=tmp_path))
    assert not list(guard_recipes(box, {"lib.py": [5]}, replace_expression))
    rows = list(guard_recipes(box, {"lib.py": [1]}, replace_expression))
    assert sum(row[-1] == "omit_guard_comparison" for row in rows) == 2
    for _, _, data, _, recipe in rows:
        compile(data, "lib.py", "exec")
        if recipe == "ast_equivalent_parentheses":
            assert ast.dump(ast.parse(code)) == ast.dump(ast.parse(data))
