"""Code shared by the notebook generators (pasted into the generated cells as source text).

Kept here so every Kaggle notebook uses the same fixed versions of:

* ``PY_BLOCK``: choose one verified interpreter (imports torch, sees 2 CUDA devices, has pip)
  and expose it as ``python``/``python3``/``pip`` through ``/tmp/soup-pybin``. The shim holds
  small ``exec`` scripts that point at an absolute interpreter path that is never inside the
  shim directory, and the shim is removed from ``PATH`` before anything is resolved. The old
  version symlinked ``python`` to whatever ``shutil.which("python")`` returned; on a rerun that
  was the shim itself, which made ``python`` a link to itself.
* ``PARSE_PYTEST_BLOCK``: read only pytest's final summary line (``N passed ... in Xs``), not
  any line that happens to contain "failed" or "error" (test names and measurements do).
* ``normalize_commit`` (in ``COMMIT_BLOCK``): commit hashes are stripped of whitespace and
  compared in full when 40 hex characters are given.

The blocks need ``os``, ``pathlib``, ``re``, ``shutil``, ``subprocess``, ``sys``, ``log``,
``load_state`` and ``save_stage`` from the cell they are pasted into.
"""

PY_BLOCK = r'''
# ---- one verified Python interpreter for everything (pip, pytest, run.sh, the kit's `python`) ----
# Kaggle kernels have run as /usr/bin/python3 while the GPU stack lives in /usr/local/bin/python.
# The interpreter is chosen once (it must import torch, see 2 CUDA devices and have pip) and is
# exposed as `python`, `python3` and `pip` through exec scripts in PYBIN, first on PATH. PYBIN is
# taken off PATH before resolving, and a candidate inside PYBIN is never chosen, so the shim can
# never point at itself (the recursive-wrapper bug of the first Phase 5 runs).
PYBIN = pathlib.Path("/tmp/soup-pybin")

def _in_pybin(p) -> bool:
    try:
        q = pathlib.Path(p)
        return q.parent == PYBIN or q.resolve().parent == PYBIN.resolve()
    except OSError:
        return True

os.environ["PATH"] = os.pathsep.join(
    d for d in os.environ.get("PATH", "").split(os.pathsep) if d and d.rstrip("/") != str(PYBIN))

def _probe_python(py):
    code_ = ("import json, sys, torch, pip; print(json.dumps({'executable': sys.executable, "
             "'torch': torch.__version__, 'cuda': torch.version.cuda, 'cuda_devices': torch.cuda.device_count()}))")
    try:
        p = subprocess.run([py, "-c", code_], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": type(e).__name__}
    if p.returncode != 0:
        return {"ok": False, "error": (p.stderr.strip().splitlines() or ["?"])[-1][:200]}
    try:
        info = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "error": "unparseable probe output"}
    return {"ok": info["cuda_devices"] >= 2 and bool(info["cuda"]), **info}

def resolve_python() -> str:
    rec = load_state().get("python")
    if rec and os.path.isfile(rec["path"]) and not _in_pybin(rec["path"]):
        return rec["path"]
    candidates = [os.environ.get("SOUP_PYTHON"), "/usr/local/bin/python", "/usr/local/bin/python3",
                  shutil.which("python"), shutil.which("python3"), sys.executable]
    tried, seen = {}, set()
    for c in candidates:
        if not c or not os.path.isfile(c) or _in_pybin(c):
            continue
        c = os.path.abspath(c)
        if os.path.realpath(c) in seen:
            continue
        seen.add(os.path.realpath(c))
        tried[c] = _probe_python(c)
        if tried[c]["ok"]:
            save_stage("python", {"path": c, "realpath": os.path.realpath(c), "kernel": sys.executable,
                                  **tried[c], "tried": tried})
            return c
    raise RuntimeError("no interpreter imports torch with CUDA, sees 2 GPUs and has pip "
                       f"(is the accelerator 'GPU T4 x2'?): {tried}")

def install_python_shim(py: str) -> None:
    assert os.path.isabs(py) and not _in_pybin(py), py
    PYBIN.mkdir(exist_ok=True)
    scripts = {"python": f'#!/bin/sh\nexec "{py}" "$@"\n', "python3": f'#!/bin/sh\nexec "{py}" "$@"\n',
               "pip": f'#!/bin/sh\nexec "{py}" -m pip "$@"\n'}
    for name, body in scripts.items():
        f = PYBIN / name
        if f.is_symlink() or f.exists():
            f.unlink()
        tmp = PYBIN / f".{name}.tmp"
        tmp.write_text(body); tmp.chmod(0o755); os.replace(tmp, f)
    os.environ["PATH"] = str(PYBIN) + os.pathsep + os.environ["PATH"]
    os.environ["PYTHON"] = py  # run.sh's interpreter
    got = subprocess.run(["python", "-c", "import sys; print(sys.executable)"], capture_output=True, text=True,
                         timeout=120).stdout.strip()
    want = subprocess.run([py, "-c", "import sys; print(sys.executable)"], capture_output=True, text=True,
                          timeout=120).stdout.strip()
    assert got and got == want, f"`python` on PATH runs {got!r}, expected {want!r}"

PY = resolve_python()
install_python_shim(PY)
log("python for every subprocess:", PY, "(kernel:", sys.executable + ")")
'''

PARSE_PYTEST_BLOCK = r'''
_PYTEST_SUMMARY = re.compile(
    r"^=*\s*((?:\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)(?:, )?)+"
    r"|no tests ran)\b.*\bin [\d.]+s")

def parse_pytest(stdout: str):
    # Only pytest's own final summary line counts ("N passed, M deselected in 12.3s"), never a
    # test name or a printed measurement that happens to contain "failed" or "error".
    summary = next((l for l in reversed(stdout.splitlines()) if _PYTEST_SUMMARY.search(l.strip())), "")
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed)", summary)}
    ok = bool(summary) and counts.get("passed", 0) > 0 and not counts.get("failed") and not counts.get("error") \
        and not counts.get("errors")
    return summary.strip("= "), counts, ok
'''

COMMIT_BLOCK = r'''
def normalize_commit(c: str) -> str:
    c = (c or "").strip().lower()
    assert re.fullmatch(r"[0-9a-f]{7,40}", c), f"COMMIT must be a hex commit SHA, got {c!r}"
    return c

def commit_matches(head_: str, want: str) -> bool:
    head_ = (head_ or "").strip().lower()
    return head_ == want if len(want) == 40 else head_.startswith(want)
'''
