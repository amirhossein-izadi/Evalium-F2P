from evalium import failure_paths


def test_only_registered_tempfile_components_normalize(monkeypatch):
    monkeypatch.setattr(failure_paths, "_temp_directories", set())
    first, other = "/tmp/run-a2345678", "/tmp/run-b2345678"
    paths = [first, other, "/tmp/export-b2345678"]
    fp = failure_paths.failure_fingerprint
    assert fp(first+"/x") != fp(other+"/x")
    for path in paths:
        failure_paths.track_temp_directory("tempfile.mkdtemp", (path,))
    assert fp(first+"/x") == fp(other+"/x")
    assert fp(first+"/x") != fp(other+"/y")
    assert fp(first+"/pkg_run_a2345678/x") == fp(other+"/pkg_run_b2345678/x")
    assert fp(first+"/pkg_run_b2345678/x") != fp(other+"/pkg_run_b2345678/x")
    assert fp(first+"/x a2345678") != fp(other+"/x b2345678")
    assert fp(first+"/x a") != fp(other+"/x b")
    assert fp(first+"/x") != fp(paths[2]+"/x")
    assert fp(first+"/x") != fp("/tmp/run-c2345678/x")
    assert fp(first+"/x "+first+"/x") != fp(first+"/x "+other+"/x")
    assert fp("/repo"+first+"/x") != fp("/repo"+other+"/x")
    assert fp(first+"/x") != fp("/tmp/run-<dir-0>/x")


def test_registered_tempfile_is_process_local():
    import subprocess
    import sys

    code = """
import sys
import tempfile
from evalium.failure_paths import failure_fingerprint, track_temp_directory
sys.addaudithook(track_temp_directory)
with tempfile.TemporaryDirectory(dir='/tmp', prefix='output-test-') as path:
    print(failure_fingerprint('output=' + path + '/module/file.py'))
"""
    assert len({subprocess.check_output([sys.executable, "-c", code]) for _ in range(2)}) == 1


def test_escaped_line_breaks_only_expose_observed_temp_paths(monkeypatch):
    monkeypatch.setattr(failure_paths, "_temp_directories", set())
    fp = failure_paths.failure_fingerprint
    for prefix in ("tmp", "out-"):
        a, b = ("/tmp/" + prefix + token for token in ("z1at0a89", "8i01vq0_"))
        left, right = (repr("module\n" + path + "/a.py:3:0: W0611\n") for path in (a, b))
        assert fp(left) != fp(right)
        for path in (a, b):
            failure_paths.track_temp_directory("tempfile.mkdtemp", (path,))
        assert fp(left) == fp(right)
        assert fp(left) != fp(right.replace("a.py", "b.py"))
        assert fp(left) != fp(right.replace("3:0", "4:0"))
        assert fp(left) != fp(right.replace("W0611", "W0612"))
        assert fp(left + left) != fp(left + right)
        for preceding in ("n", r"\\n", "/repo", "foo."):
            assert fp(preceding + a + "/x") != fp(preceding + b + "/x")


def test_nested_temp_paths_require_a_complete_observed_chain(monkeypatch):
    monkeypatch.setattr(failure_paths, "_temp_directories", set())
    left = "/tmp/runner_a1234567/tmpb1234567/tmpc1234567"
    right = "/tmp/runner_d1234567/tmpe1234567/tmpf1234567"
    fp = failure_paths.failure_fingerprint
    for path in (left, right):
        root, middle, _ = path.rsplit("/", 2)
        failure_paths.track_temp_directory("tempfile.mkdtemp", (root,))
        failure_paths.track_temp_directory("tempfile.mkdtemp", (root + "/" + middle,))
    assert fp(left + "/file") != fp(right + "/file")
    for path in (left, right):
        failure_paths.track_temp_directory("tempfile.mkdtemp", (path,))
    assert fp(left + "/file") == fp(right + "/file")
    assert fp(left + "/file") != fp(right + "/other")
    assert fp(left) != fp(right)
    sibling = left[:-1] + "8"
    failure_paths.track_temp_directory("tempfile.mkdtemp", (sibling,))
    assert fp(left + "/x " + left + "/y") != fp(left + "/x " + sibling + "/y")


def test_registered_file_aliases_preserve_diagnostic_and_identity(monkeypatch):
    monkeypatch.setattr(failure_paths, "_temp_files", set())
    fp = failure_paths.failure_fingerprint
    a, b = "tmp2xk7f71_", "tmp4321abcd"
    def message(name):
        return repr("Module " + name + "\n/tmp/" + name + ".py:3:0: W0611: unused abc\n")
    left, right = message(a), message(b)
    assert fp(left) != fp(right)
    for stem in (a, b):
        for ext in (".py", ".txt"):
            failure_paths.track_temp_directory("tempfile.mkstemp", ("/tmp/" + stem + ext,))
    assert fp(left) == fp(right)
    for old, new in ((":3:", ":4:"), ("W0611", "W0612"), ("abc", "xyz"),
                     (".py", ".txt"), (".py", ".pyc"), ("/tmp/", "/repo/tmp/")):
        assert fp(left) != fp(right.replace(old, new))
    assert fp(left + left) != fp(left + right)
    assert fp(left) != fp(right.replace("Module " + b, "Module " + a))
    assert fp(a) != fp(b)
    assert fp(left+" /other/"+a) != fp(right+" /other/"+b)
    assert fp(left+" /tmp/"+a+".txt") != fp(right+" /tmp/"+b+".txt")
    assert fp("/tmp/"+a+".py.bad") != fp("/tmp/"+b+".py.bad")


def test_real_named_file_and_module_are_stable_across_processes():
    import subprocess
    import sys

    code = """
import os, sys, tempfile
from evalium.failure_paths import failure_fingerprint, track_temp_directory
sys.addaudithook(track_temp_directory)
with tempfile.NamedTemporaryFile(dir='/tmp', suffix='.py') as f:
    name = os.path.basename(f.name)[:-3]
    print(failure_fingerprint(repr('Module ' + name + '\\n' + f.name + ':4:8: error')))
"""
    assert len({subprocess.check_output([sys.executable, "-c", code]) for _ in range(2)}) == 1
