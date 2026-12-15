from types import SimpleNamespace

import pytest

from evalium.generation.output_routes import output_route
from evalium.patch_coordinates import _aligned, apply_patch, source_patch
from evalium.sandbox import added_lines


def test_applied_lines_match_target_and_keep_patch_identity(tmp_path):
    (tmp_path / "lib.py").write_text("a\nb\nc\nd\ne\nf\ng\n")
    (tmp_path / "second.py").write_text("zero\none\ntwo\nthree\nfour\n")
    patch = """diff --git a/lib.py b/lib.py
--- a/lib.py
+++ b/lib.py
@@ -6,3 +6,4 @@ def old():
 b
-c
+if ready: return 1
+else: return 0
 d
@@ -13,3 +14,3 @@
 e
-f
+z
 g
diff --git a/second.py b/second.py
--- a/second.py
+++ b/second.py
@@ -2,3 +2,3 @@
 two
-three
+changed
 four
"""
    aligned = apply_patch(tmp_path, patch)
    case = SimpleNamespace(patch=patch, aligned_patch=aligned)
    assert case.patch == patch
    assert added_lines(source_patch(case)) == {"lib.py": [3, 4, 7], "second.py": [4]}
    assert output_route(aligned)["focus"]["line"] == 3
    assert "@@ -2,3 +2,4 @@ def old():" in aligned
    assert (tmp_path / "lib.py").read_text().splitlines()[6] == "z"


def test_unshifted_input_stays_byte_identical(tmp_path):
    (tmp_path / "lib.py").write_text("a\nb\nc\n")
    patch = "--- a/lib.py\n+++ b/lib.py\n@@ -1,3 +1,3 @@\n a\n-b\n+changed\n c\n"
    assert apply_patch(tmp_path, patch) is None
    assert source_patch(SimpleNamespace(patch=patch)) == patch


def test_unknown_offsets_are_not_silently_applied():
    with pytest.raises(ValueError, match="shifted Git hunk"):
        _aligned("", "Checking patch file...\nHunk #1 succeeded at 3 (offset 2 lines).")
