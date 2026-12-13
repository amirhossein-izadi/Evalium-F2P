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
