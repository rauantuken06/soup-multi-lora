"""Code shared by the notebook generators (pasted into the generated cells as source text).

Kept here so every Kaggle notebook uses the same fixed versions of:

* ``PY_BLOCK``: choose one verified interpreter (imports torch, sees 2 CUDA devices, has pip),
  pass it explicitly to every subprocess and to run.sh (``PYTHON``). There is no shim: wrappers in
  ``/tmp/soup-pybin`` re-entered ``python`` through PATH and hung on Kaggle (a symlink loop in the
  first version, a 120 s timeout in the second). The old shim directory is removed from PATH and
  deleted. ``verify_path_python`` checks that the unmodified PATH's ``python`` (what the kit's
  ``run_stand.sh`` calls) is a CUDA interpreter in the same environment as ``PY``.
* ``PARSE_PYTEST_BLOCK``: read only pytest's final summary line (``N passed ... in Xs``), not
  any line that happens to contain "failed" or "error" (test names and measurements do).
* ``normalize_commit`` (in ``COMMIT_BLOCK``): commit hashes are stripped of whitespace and
  compared in full when 40 hex characters are given.

The blocks need ``os``, ``pathlib``, ``re``, ``shutil``, ``subprocess``, ``sys``, ``log``,
``load_state`` and ``save_stage`` from the cell they are pasted into.
"""

PY_BLOCK = r'''
# ---- one verified Python interpreter; no shim, no wrapper ----
# Kaggle kernels have run as /usr/bin/python3 while the GPU stack is reached through /usr/local/bin/python.
# Every pip/pytest/config subprocess passes PY explicitly, and run.sh gets it as PYTHON. PATH is never
# modified, except that the old /tmp/soup-pybin shim (whose wrappers re-entered `python` through PATH and
# hung) is taken off PATH and deleted. The kit's run_stand.sh calls plain `python`: verify_path_python()
# checks that it resolves to a CUDA interpreter in the same environment as PY (same sys.prefix), so the
# packages installed with PY are the ones the unmodified harness uses.
OLD_PYBIN = "/tmp/soup-pybin"
os.environ["PATH"] = os.pathsep.join(
    d for d in os.environ.get("PATH", "").split(os.pathsep) if d and d.rstrip("/") != OLD_PYBIN)
shutil.rmtree(OLD_PYBIN, ignore_errors=True)

_PROBE = ("import json, sys, torch; print(json.dumps({'executable': sys.executable, 'prefix': sys.prefix, "
          "'torch': torch.__version__, 'torch_file': torch.__file__, 'cuda': torch.version.cuda, "
          "'cuda_devices': torch.cuda.device_count()}))")

def _probe_python(py, timeout=300):
    try:
        p = subprocess.run([py, "-c", _PROBE], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": type(e).__name__}
    if p.returncode != 0:
        return {"ok": False, "error": (p.stderr.strip().splitlines() or ["?"])[-1][:200]}
    try:
        info = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"ok": False, "error": "unparseable probe output"}
    return {"ok": info["cuda_devices"] >= 2 and bool(info["cuda"]), **info}

def _has_pip(py) -> bool:
    try:
        return subprocess.run([py] + ["-m", "pip", "--version"], capture_output=True, text=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False

def resolve_python() -> str:
    rec = load_state().get("python")
    if rec and os.path.isfile(rec["path"]) and not rec["path"].startswith(OLD_PYBIN):
        return rec["path"]
    candidates = [os.environ.get("SOUP_PYTHON"), "/usr/local/bin/python", "/usr/local/bin/python3",
                  shutil.which("python"), shutil.which("python3"), sys.executable]
    tried, seen = {}, set()
    for c in candidates:
        if not c or not os.path.isfile(c) or c.startswith(OLD_PYBIN):
            continue
        c = os.path.abspath(c)
        if c in seen:
            continue
        seen.add(c)
        tried[c] = _probe_python(c)
        if tried[c]["ok"] and _has_pip(c):
            save_stage("python", {"path": c, "kernel": sys.executable, **tried[c], "tried": tried})
            return c
        tried[c].setdefault("pip", False)
    raise RuntimeError("no interpreter imports torch with CUDA, sees 2 GPUs and has pip "
                       f"(is the accelerator 'GPU T4 x2'?): {tried}")

def verify_path_python(required: bool) -> dict:
    # What the unmodified PATH gives the official harness for `python` / `python3`.
    want = _probe_python(PY)
    report = {}
    for name in ("python", "python3"):
        exe = shutil.which(name)
        info = _probe_python(exe, timeout=180) if exe else {"ok": False, "error": "not on PATH"}
        same_env = bool(info.get("ok")) and info.get("prefix") == want.get("prefix") \
            and info.get("torch_file") == want.get("torch_file")
        report[name] = {"which": exe, "same_env_as_PY": same_env, **info}
    save_stage("path_python", report)
    log("PATH python:", {k: (v["which"], v.get("executable"), v.get("cuda_devices"), v["same_env_as_PY"])
                         for k, v in report.items()})
    if required:
        assert report["python"]["same_env_as_PY"], (
            "`python` on PATH (used by the kit's run_stand.sh) is not the CUDA interpreter PY's packages are "
            f"installed in: {report['python']}; PY={PY} {want}")
    return report

PY = resolve_python()
os.environ["PYTHON"] = PY  # run.sh's interpreter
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
