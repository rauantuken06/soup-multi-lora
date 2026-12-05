"""The submission notebook generator and the helper blocks shared by every Kaggle notebook (CPU)."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
SHA = "0123456789abcdef0123456789abcdef01234567"


def _blocks() -> dict:
    sys.path.insert(0, str(NOTEBOOKS))
    try:
        import nb_common
    finally:
        sys.path.remove(str(NOTEBOOKS))
    return {"py": nb_common.PY_BLOCK, "pytest": nb_common.PARSE_PYTEST_BLOCK, "commit": nb_common.COMMIT_BLOCK}


def _exec(src: str) -> dict:
    ns: dict = {"re": re}
    exec(compile(src, "nb_common", "exec"), ns)
    return ns


@pytest.fixture(scope="module")
def notebook(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("nb") / "submission.ipynb"
    subprocess.run([sys.executable, str(NOTEBOOKS / "make_submission.py"), "--commit", f"  {SHA.upper()}\n",
                    "--profile", "adaptive-hybrid", "--out", str(out)], check=True, capture_output=True)
    return json.loads(out.read_text(encoding="utf-8"))


def _code(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_every_code_cell_parses(notebook):
    for src in _code(notebook):
        ast.parse(src)


def test_runs_the_exact_brief_command_and_sets_no_profile(notebook):
    src = "\n".join(_code(notebook))
    assert 'STAND_OUT = pathlib.Path("/kaggle/working/stand-out")' in src
    assert 'SOL = pathlib.Path("/kaggle/working/solution")' in src
    assert '["bash", str(KIT / "run_stand.sh"), str(SOL), str(STAND_OUT)]' in src
    assert f'COMMIT = "{SHA.upper()}"' not in src and f'COMMIT = "{SHA}"' in src  # stripped and normalized
    assert 'EXPECTED_PROFILE = "adaptive-hybrid"' in src
    assert "SOUP_PROFILE=" not in src and '"SOUP_PROFILE"]' not in src  # the code default is the submission
    assert 'not k.startswith("SOUP_")' in src  # the run environment drops every SOUP_* variable


def test_never_moves_or_renames_a_results_directory(notebook):
    src = "\n".join(_code(notebook))
    assert "os.rename" not in src and "shutil.move" not in src
    # The only delete of stand-out is the dead-attempt path, which checks twice that no run is alive.
    assert src.count("shutil.rmtree(STAND_OUT)") == 1
    body = src[src.index("def archive_dead_attempt"):src.index("def stop_group")]
    assert body.count("assert not live_runs()") == 2


def test_kit_hashes_match_the_harness_notebook(notebook):
    src = "\n".join(_code(notebook))
    harness = "\n".join(_code(json.loads((NOTEBOOKS / "harness_run.ipynb").read_text(encoding="utf-8"))))
    for name, digest in re.findall(r'"([\w.]+)": "([0-9a-f]{64})"', harness):
        assert f'"{name}": "{digest}"' in src, name


def test_generator_rejects_a_short_or_malformed_commit(tmp_path):
    for bad in ("abc123", "zz" * 20):
        p = subprocess.run([sys.executable, str(NOTEBOOKS / "make_submission.py"), "--commit", bad,
                            "--profile", "stable", "--out", str(tmp_path / "x.ipynb")], capture_output=True)
        assert p.returncode != 0


@pytest.mark.parametrize("stdout, ok, passed", [
    ("tests/gpu/test_x.py::test_overflow_error_is_isolated PASSED\n"
     "==== 27 passed, 3 deselected in 301.20s (0:05:01) ====\n", True, 27),
    ("[measure] failed passes 0\n=== 1 failed, 26 passed in 10.00s ===\n", False, 26),
    ("x\n= 2 passed, 1 error in 3.1s =\n", False, 2),
    ("..\n12 passed in 0.52s\n", True, 12),
    ("collected 0 items\n==== no tests ran in 0.01s ====\n", False, 0),
    ("[stage] 3 jobs failed to export\nTIMEOUT\n", False, 0),  # no summary line: never a pass
])
def test_parse_pytest_reads_only_the_summary_line(stdout, ok, passed):
    parse = _exec(_blocks()["pytest"])["parse_pytest"]
    _, counts, got_ok = parse(stdout)
    assert got_ok is ok and counts.get("passed", 0) == passed


def test_commit_helpers_strip_and_compare_in_full():
    ns = _exec(_blocks()["commit"])
    assert ns["normalize_commit"](f" {SHA.upper()}\n") == SHA
    assert ns["commit_matches"](SHA + "\n", SHA)
    assert not ns["commit_matches"](SHA[:-1] + "8", SHA)
    assert ns["commit_matches"](SHA, SHA[:12])
    with pytest.raises(AssertionError):
        ns["normalize_commit"]("SET_THE_COMMIT_SHA")


def test_no_python_shim_only_explicit_interpreter():
    """Shim wrappers re-entered `python` through PATH and hung on Kaggle (cell 1 timeout): none left."""
    src = _blocks()["py"]
    assert "symlink_to" not in src and "install_python_shim" not in src and "#!/bin/sh" not in src
    assert 'os.environ["PYTHON"] = PY' in src
    # PATH is only ever reduced (old shim dir removed), never prepended to.
    assert src.count('os.environ["PATH"] =') == 1
    assert "if d and d.rstrip(\"/\") != OLD_PYBIN" in src and "shutil.rmtree(OLD_PYBIN" in src


def test_submission_verifies_the_harness_python_after_installing(notebook):
    src = "\n".join(_code(notebook))
    assert src.index("verify_path_python(required=True)") >src.index('"soup-cli[train]==0.78.0"')
    assert src.index("verify_path_python(required=True)") < src.index('["bash", str(KIT / "run_stand.sh")')


@pytest.mark.parametrize("name", ["harness_run.ipynb", "phase5_validation.ipynb"])
def test_generated_notebooks_use_the_shared_blocks(name):
    src = "\n".join(_code(json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))))
    assert "def verify_path_python" in src and "def normalize_commit" in src
    assert "install_python_shim" not in src
    assert "link.symlink_to(PY)" not in src


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("submission_*.ipynb")), ids=lambda p: p.name)
def test_committed_submission_notebooks_match_the_generator(path, tmp_path):
    src = "\n".join(_code(json.loads(path.read_text(encoding="utf-8"))))
    commit = re.search(r'COMMIT = "([0-9a-f]{40})"', src).group(1)
    profile = re.search(r'EXPECTED_PROFILE = "([a-z-]+)"', src).group(1)
    assert path.name == f"submission_{profile}.ipynb"
    out = tmp_path / path.name
    subprocess.run([sys.executable, str(NOTEBOOKS / "make_submission.py"), "--commit", commit, "--profile", profile,
                    "--out", str(out)], check=True, capture_output=True)
    assert out.read_text(encoding="utf-8") == path.read_text(encoding="utf-8"), f"regenerate {path.name}"
