"""Storage helpers of the generated harness notebook (CPU): executed from the .ipynb itself.

The first official runs filled /kaggle/working to 100 %. These tests pin the
notebook's safeguards: raw outputs outside /kaggle/working, compact evidence
without adapter binaries, path-checked deletion, and the free-space gate.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import shutil
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
HELPERS = ("free_gb", "space_report", "check_space", "safe_rmtree", "compact_evidence", "zip_evidence")


def load_helpers(tmp_path: Path, min_free_gb: float = 0.0) -> dict:
    nb = json.loads((NOTEBOOKS / "harness_run.ipynb").read_text(encoding="utf-8"))
    ns: dict = {"json": json, "os": os, "pathlib": pathlib, "shutil": shutil,
                "RAW_OUT": tmp_path / "raw", "OUT": tmp_path / "out", "EVIDENCE": tmp_path / "out" / "evidence",
                "MIN_FREE_GB": min_free_gb, "EVIDENCE_MAX_BYTES": 64}
    for d in (ns["RAW_OUT"], ns["EVIDENCE"]):
        d.mkdir(parents=True)
    found = set()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            keep = (isinstance(node, ast.FunctionDef) and node.name in HELPERS) or (
                isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SKIP_SUFFIXES" for t in node.targets))
            if keep:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "harness_run.ipynb", "exec"), ns)
                found.add(getattr(node, "name", "SKIP_SUFFIXES"))
    assert found == set(HELPERS) | {"SKIP_SUFFIXES"}, found
    return ns


def fake_run(root: Path) -> Path:
    run = root / "experimental"
    (run / "drive").mkdir(parents=True)
    (run / "iso" / "adapters").mkdir(parents=True)
    (run / "score.md").write_text("score")
    (run / "drive" / "score.json").write_text("{}")
    (run / "iso" / "adapters" / "iso-N1b.tar").write_bytes(b"x" * 1000)
    (run / "iso" / "adapters" / "adapter_model.safetensors").write_bytes(b"x" * 1000)
    (run / "solution.log").write_text("line\n" * 100)  # 500 bytes > EVIDENCE_MAX_BYTES
    return run


def test_compact_evidence_copies_text_only_and_tails_large_logs(tmp_path):
    ns = load_helpers(tmp_path)
    run = fake_run(ns["RAW_OUT"])
    ev = ns["compact_evidence"]("experimental", run)
    dest = Path(ev["dir"])
    assert (dest / "score.md").exists() and (dest / "drive" / "score.json").exists()
    assert not list(dest.rglob("*.tar")) and not list(dest.rglob("*.safetensors"))
    tail = dest / "solution.log.tail"
    assert tail.exists() and tail.stat().st_size == 64 and not (dest / "solution.log").exists()
    manifest = json.loads((dest / "MANIFEST.json").read_text())
    assert {e[0] for e in manifest["not_copied"]} >= {"iso/adapters/iso-N1b.tar", "iso/adapters/adapter_model.safetensors"}
    assert Path(ns["zip_evidence"]()).exists()


def test_safe_rmtree_only_deletes_direct_children_of_raw_out(tmp_path):
    ns = load_helpers(tmp_path)
    run = fake_run(ns["RAW_OUT"])
    outside = tmp_path / "precious"
    outside.mkdir()
    with pytest.raises(RuntimeError):
        ns["safe_rmtree"](outside)
    with pytest.raises(RuntimeError):
        ns["safe_rmtree"](ns["RAW_OUT"])
    with pytest.raises(RuntimeError):
        ns["safe_rmtree"](run / "drive")  # nested: not a run directory
    assert outside.exists() and run.exists()
    assert ns["safe_rmtree"](run) is True and not run.exists()
    assert ns["safe_rmtree"](run) is False  # already gone


def test_free_space_gate(tmp_path, monkeypatch):
    ns = load_helpers(tmp_path, min_free_gb=1e9)  # no disk has an exabyte free
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf" / "home"))
    (tmp_path / "hf").mkdir()
    ns["space_report"].__globals__["pathlib"] = _PathShim(tmp_path)
    with pytest.raises(AssertionError, match="not enough free space"):
        ns["check_space"]()


class _PathShim:
    """``pathlib`` stand-in: maps the Kaggle-only absolute paths into the test directory."""

    def __init__(self, root: Path):
        self.root = root

    def Path(self, p):  # noqa: N802 - mirrors pathlib.Path
        if str(p) in ("/kaggle/working", "/tmp"):
            return self.root
        return Path(p)


def test_harness_profiles_cover_the_phase5_candidates():
    nb = json.loads((NOTEBOOKS / "harness_run.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][1]["source"])
    for prof in ("stable", "optimized-single", "optimized-shared", "adaptive-hybrid"):
        assert f'"{prof}": {{"profile": "{prof}"' in src, prof
    assert 'RAW_OUT = pathlib.Path("/tmp/harness-raw")' in src
    assert "shutil.move" not in "".join("".join(c["source"]) for c in nb["cells"])  # never copies previous runs


@pytest.mark.parametrize("notebook", ["harness_run.ipynb", "phase5_validation.ipynb"])
def test_every_subprocess_uses_the_one_verified_interpreter(notebook):
    """Kaggle kernels ran as /usr/bin/python3 while the GPU stack was in /usr/local/bin/python."""
    import re

    nb = json.loads((NOTEBOOKS / notebook).read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert not re.search(r"\[sys\.executable\b", src), "a subprocess is launched with the kernel's interpreter"
    assert '"/usr/local/bin/python"' in src and "PY = resolve_python()" in src
    assert 'os.environ["PYTHON"] = PY' in src  # run.sh
    assert "install_python_shim" not in src and "symlink_to" not in src  # no shim: it hung on Kaggle
    for m in re.finditer(r"\[(\w+), \"-m\", \"(?:pip|pytest)\"", src):
        assert m.group(1) == "PY", m.group(0)
    first = "".join(nb["cells"][1]["source"])
    assert "PY = resolve_python()" in first  # defined in cell 1, before any other cell needs it
