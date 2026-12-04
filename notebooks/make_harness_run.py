"""Generates notebooks/harness_run.ipynb: the first official harness run on Kaggle 2 x T4.

    python notebooks/make_harness_run.py

Edit the cells here, not in the .ipynb. Every harness command comes from the
official kit (README.md and run_stand.sh): this notebook only prepares the
environment, runs ``bash run_stand.sh <solution> <results>`` unmodified once per
selected profile, watches it with bounded timeouts, cleans up, and collects the
kit's own outputs. It never edits, copies over or re-implements any harness file.
"""

import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(r"""
# Official harness runs (Kaggle T4 x2): baseline and Phase 5 candidate profiles

**Setup**
1. Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**. The harness itself needs the network
   (Dolly and model downloads). The service goes offline after readiness (`run.sh` sets `HF_HUB_OFFLINE=1`).
2. *Add input*: the official **harness kit** dataset, unmodified (`run_stand.sh`, `stand_*.py`, `soup_ref.py`,
   `contest.json`, `reference.json`). Cell 5 checks every file against the SHA-256 recorded from the kit.
3. In cell 1 set `REPO_URL`, `COMMIT` (pinned) and `PROFILES_TO_RUN`. For a private repo add the Kaggle secret
   `GITHUB_TOKEN`. It reaches git only through environment variables and is redacted from all output.

**What runs.** The command is exactly the kit's own, `bash run_stand.sh <solution dir> <results dir>`, once per profile.
The profile reaches the service only as `SOUP_PROFILE` in the environment `run.sh` inherits. The service never sees
harness files.

**Restartable.** State is kept in `/kaggle/working/harness/state.json`. Each profile's run is a detached process that
keeps running if the kernel restarts. Cell 7b re-attaches to it, and cell 7c aborts it and cleans up the GPUs.
A finished profile is not rerun unless you delete its entry or set `FORCE_RERUN`.

**Storage (Phase 5).** The kit writes everything it downloads (isolation adapters, drive outputs) into the
results directory. In the first official runs that directory was on `/kaggle/working`, which filled to 100 %
and coincided with truncated `.safetensors` reads in the isolation evaluation. Now:
- raw kit outputs go to `RAW_OUT` (default `/tmp/harness-raw`, a different filesystem from `/kaggle/working`);
- every run starts only if `RAW_OUT`, `/kaggle/working` and the HF cache each have at least `MIN_FREE_GB` free;
- after a run, only compact evidence (JSON, `score.md`, `ready.txt`, log tails; no adapters, tars or weights) is
  copied to `/kaggle/working/harness/evidence/<profile>/`, together with the commit, effective config and package
  versions, and zipped to `/kaggle/working/harness/evidence.zip`;
- a previous raw directory is never copied: it is deleted only after its evidence is recorded, by a path-checked
  delete that refuses anything outside `RAW_OUT`;
- a run is marked `complete` only if the kit exited 0 and wrote `drive/score.json`; anything else is recorded as
  incomplete with the reason.

**Duration.** The kit's README says about 40 minutes per run on 2 x T4. Hard upper bounds come from `contest.json`
and `reference.json` (cell 5).

**The notebook kernel never imports torch.** A CUDA context in the kernel would hold GPU memory during the run.

Nothing here is a pre-filled result. Scores, gates and metrics are copied from the kit's own output files.
""")

code(r"""
# Cell 1: configuration and helpers (safe to rerun at any time)
import base64, glob, hashlib, json, math, os, pathlib, re, shutil, signal, subprocess, sys, threading, time
import urllib.error, urllib.request

REPO_URL = "https://github.com/OWNER/soup-multi-lora.git"   # <- set
COMMIT = "SET_THE_COMMIT_SHA"                              # <- set (pinned commit)
LOCAL_SRC = None                                           # or "/kaggle/input/<dataset>/soup-multi-lora"
# Each is one full official run (~40+ min). Suggested order: the lowest-risk candidate first.
PROFILES_TO_RUN = ["optimized-single", "adaptive-hybrid"]
RAW_OUT = pathlib.Path("/tmp/harness-raw")   # kit results dir root (large outputs); NOT /kaggle/working
MIN_FREE_GB = 8.0                            # per filesystem, checked before every run
EVIDENCE_MAX_BYTES = 20 * 2**20              # per copied file; larger files are summarized, not copied
FORCE_RERUN = False
ISO_SEED = None        # None: the kit's default (4242). Set only to reproduce a specific isolation seed.
PREWARM_MODEL_CACHE = True   # True: readiness is measured with a warm HF cache (record it; scoring may differ)

# The effective configuration each profile must report in /v1/stats["config"] (checked live during the run).
EXPECTED = {
    "stable": {"profile": "stable", "engine_mode": "single"},
    "conservative-shared": {"profile": "conservative-shared", "engine_mode": "shared", "max_active_adapters": 2,
                            "fast_extra_slots": 1, "shared_token_budget": 2048, "shared_preemption": False},
    "experimental": {"profile": "experimental", "engine_mode": "shared", "max_active_adapters": 4,
                     "fast_extra_slots": 1, "shared_token_budget": 2048, "balance_margin_s": 2.0,
                     "shared_preemption": False},
    # Phase 5 candidates (not validated by the official harness before these runs).
    "optimized-single": {"profile": "optimized-single", "engine_mode": "single", "answer_only_logits": True,
                         "batch_order": "deadline_count", "async_export": True, "startup_mode": "sequential"},
    "optimized-shared": {"profile": "optimized-shared", "engine_mode": "shared", "max_active_adapters": 4,
                         "share_policy": "greedy", "single_segment_fast_path": True, "answer_only_logits": True,
                         "batch_order": "deadline_count", "async_export": True, "startup_mode": "sequential"},
    "adaptive-hybrid": {"profile": "adaptive-hybrid", "engine_mode": "shared", "max_active_adapters": 4,
                        "share_policy": "adaptive", "single_segment_fast_path": True, "answer_only_logits": True,
                        "batch_order": "deadline_count", "async_export": True, "startup_mode": "sequential"},
}
assert set(PROFILES_TO_RUN) <= set(EXPECTED), PROFILES_TO_RUN

# SHA-256 of the official kit files (recorded from the kit dated 2026-11-29). Any mismatch stops the notebook.
KIT_SHA256 = {
    "contest.json": "710df40ba3f207e30381bc28b8a428cfd089634b4cddec039c2a0227e0fe39e2",
    "fake_ref.py": "9af5e51b8d529e1189cb718426022120d6791710b293c781f9ee52bcf9c13a2f",
    "README.md": "0bf64bb7ef232583b7acfcb3d509509e3f35f7dc86384256704588f362f0fb63",
    "reference.json": "2950407beb5257864949feb8faea2fad1d83594c970d95ee91b1f9434b055466",
    "run_stand.sh": "d0d8854a3c89070665a422f2db07da71a7bb89025bfc2146591f7a216e2cdbae",
    "soup_ref.py": "a3aa3a50531faa209d05f0513b04063c85ef5b8b1e23152f0a0692b0101c0a9b",
    "stand_drive.py": "382d374130e222d4acdede64798e8bf78e1d28ea70da366d60e77309808d81e7",
    "stand_isolation.py": "bf23f5e4c7886d3fe608211213b4756d34f63762a90882112277d73e909869bd",
    "stand_quality.py": "2b8d431f7b4b59d9a5d34b9995d333f97f59e4a777f3c3503890c72b82128f62",
    "stand_score.py": "e24a59c072dc1bff1a732532bd339ae2f3cb4a0a6a8baca61dc2b872b043d736",
}

SOL = pathlib.Path("/kaggle/working/solution")
OUT = pathlib.Path("/kaggle/working/harness"); OUT.mkdir(parents=True, exist_ok=True)
EVIDENCE = OUT / "evidence"; EVIDENCE.mkdir(exist_ok=True)
RAW_OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT / "state.json"
PRIVATE = pathlib.Path("/tmp/harness-private"); PRIVATE.mkdir(exist_ok=True)
os.environ["HF_HOME"] = "/tmp/hf-home"          # one cache for the service, the harness and the eval
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
URL = "http://127.0.0.1:8000"
_SECRETS: list[str] = []

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def redact(text: str) -> str:
    for s in _SECRETS:
        if s:
            text = text.replace(s, "***")
    text = re.sub(r"(?i)(authorization:\s*\w+\s+)\S+", r"\1***", text)
    return re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._-]+", r"\1***", text)

def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}

def save_stage(name: str, data: dict) -> None:
    st = load_state(); st[name] = {"saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), **data}
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1, default=str)); os.replace(tmp, STATE)
    log(f"stage '{name}' saved")

def sh(cmd, timeout, cwd=None, env=None, check=True):
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{cmd[0]} timed out after {timeout}s") from None
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd[:3]))} ... failed (exit {p.returncode}):\n"
                           + redact((p.stdout + p.stderr)[-3000:])) from None
    return p

def http_get(path, timeout=5):
    try:
        with urllib.request.urlopen(URL + path, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, None
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 0, type(e).__name__

def service_up() -> bool:
    return http_get("/v1/stats", timeout=3)[0] in (200, 503)

def gpu_apps() -> list:
    p = sh(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
           timeout=60, check=False)
    return [l.strip() for l in p.stdout.splitlines() if l.strip()]

def kit_dir() -> pathlib.Path:
    return pathlib.Path(load_state()["kit"]["dir"])

# ---- one verified Python interpreter for everything (pip, pytest, run.sh, the kit's `python`) ----
# Kaggle kernels have run as /usr/bin/python3 while the GPU stack lives in /usr/local/bin/python.
# The interpreter is chosen once (it must import torch and see 2 CUDA devices), recorded in the
# state file, and exposed as `python`, `python3` and `pip` through a shim directory first on PATH.
PY_CANDIDATES = [os.environ.get("SOUP_PYTHON"), "/usr/local/bin/python", shutil.which("python"),
                 shutil.which("python3"), sys.executable]
PYBIN = pathlib.Path("/tmp/soup-pybin")

def _probe_python(py):
    try:
        p = subprocess.run([py, "-c", "import sys, torch; print(sys.executable, torch.__version__, "
                                      "torch.version.cuda, torch.cuda.device_count())"],
                           capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": type(e).__name__}
    if p.returncode != 0:
        return {"ok": False, "error": (p.stderr.strip().splitlines() or ["?"])[-1][:200]}
    exe, tv, cv, n = p.stdout.split()[-4:]
    return {"ok": int(n) >= 2, "executable": exe, "torch": tv, "cuda": cv, "cuda_devices": int(n)}

def resolve_python() -> str:
    rec = load_state().get("python")
    if rec and os.path.exists(rec["path"]):
        return rec["path"]
    tried, seen = {}, set()
    for c in PY_CANDIDATES:
        if not c or not os.path.exists(c) or os.path.realpath(c) in seen:
            continue
        seen.add(os.path.realpath(c))
        tried[c] = _probe_python(c)
        if tried[c]["ok"]:
            save_stage("python", {"path": c, "realpath": os.path.realpath(c), "kernel": sys.executable,
                                  **tried[c], "tried": tried})
            return c
    raise RuntimeError(f"no interpreter imports torch with 2 CUDA devices: {tried}")

PY = resolve_python()
PYBIN.mkdir(exist_ok=True)
for name in ("python", "python3"):
    link = PYBIN / name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(PY)
(PYBIN / "pip").write_text(f'#!/bin/sh\nexec "{PY}" -m pip "$@"\n'); (PYBIN / "pip").chmod(0o755)
if not os.environ["PATH"].startswith(str(PYBIN) + os.pathsep):
    os.environ["PATH"] = str(PYBIN) + os.pathsep + os.environ["PATH"]
os.environ["PYTHON"] = PY  # run.sh's interpreter
assert os.path.realpath(shutil.which("python")) == os.path.realpath(PY), (shutil.which("python"), PY)
log("python for every subprocess:", PY, "(kernel:", sys.executable + ")")

def free_gb(path) -> float:
    return shutil.disk_usage(path).free / 2**30

def space_report() -> dict:
    paths = {"raw_out": RAW_OUT, "working": pathlib.Path("/kaggle/working"),
             "hf_cache": pathlib.Path(os.environ["HF_HOME"]).parent, "tmp": pathlib.Path("/tmp")}
    return {k: {"path": str(p), "free_gb": round(free_gb(p), 2), "dev": os.stat(p).st_dev} for k, p in paths.items()}

def check_space() -> dict:
    rep_ = space_report()
    low = {k: v["free_gb"] for k, v in rep_.items() if v["free_gb"] < MIN_FREE_GB}
    assert not low, f"not enough free space (< {MIN_FREE_GB} GB): {low}; clean up (cell 7d) before running"
    return rep_

def safe_rmtree(path) -> bool:
    # Delete a raw run directory only if it really is a direct child of RAW_OUT (never a symlink).
    p = pathlib.Path(path)
    root = RAW_OUT.resolve()
    if p.is_symlink() or not p.exists():
        return False
    rp = p.resolve()
    if rp.parent != root or rp == root:
        raise RuntimeError(f"refusing to delete {p}: not a run directory under {RAW_OUT}")
    shutil.rmtree(rp)
    return True

SKIP_SUFFIXES = (".tar", ".safetensors", ".bin", ".pt", ".pth", ".gguf", ".zip")

def compact_evidence(prof, run_dir) -> dict:
    # Copy only small text/JSON outputs of one run; adapters, tars and weights are listed, never copied.
    dest = EVIDENCE / prof
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    copied, skipped, total = [], [], 0
    for f in sorted(pathlib.Path(run_dir).rglob("*")):
        if not f.is_file() or f.is_symlink():
            continue
        rel = f.relative_to(run_dir)
        size = f.stat().st_size
        if f.suffix in SKIP_SUFFIXES:
            skipped.append([rel.as_posix(), size])
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if size > EVIDENCE_MAX_BYTES:  # e.g. a long log: keep its tail only
            with open(f, "rb") as src:
                src.seek(size - EVIDENCE_MAX_BYTES)
                target.with_name(target.name + ".tail").write_bytes(src.read())
            skipped.append([rel.as_posix(), size, "tail kept"])
        else:
            shutil.copyfile(f, target)
        copied.append(rel.as_posix())
        total += min(size, EVIDENCE_MAX_BYTES)
    (dest / "MANIFEST.json").write_text(json.dumps({"copied": copied, "not_copied": skipped}, indent=1))
    return {"dir": str(dest), "files": len(copied), "bytes": total, "not_copied": len(skipped)}

def zip_evidence() -> str:
    base = OUT / "evidence"
    tmp = shutil.make_archive(str(OUT / ".evidence-tmp"), "zip", root_dir=base)
    final = OUT / "evidence.zip"
    os.replace(tmp, final)
    return str(final)

log("config ready; stages so far:", list(load_state()))
""")

code(r"""
# Cell 2: environment (no torch import in this kernel)
smi = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"],
         timeout=60).stdout
print(smi)
rows = [l for l in smi.splitlines()[1:] if l.strip()]
assert len(rows) == 2 and all("T4" in l for l in rows), "need 2 x Tesla T4"
assert not service_up(), "something already answers on :8000; stop it first (cell 7c)"
assert not gpu_apps(), f"GPU processes already running: {gpu_apps()}"
for tool in ("bash", "curl", "setsid", "git"):
    assert shutil.which(tool), f"{tool} missing (run_stand.sh needs it)"
py = shutil.which("python")
assert py and os.path.realpath(py) == os.path.realpath(PY), (py, PY)
space = check_space()
log("free space:", {k: v["free_gb"] for k, v in space.items()})
if space["raw_out"]["dev"] == space["working"]["dev"]:
    log("WARNING: RAW_OUT is on the same filesystem as /kaggle/working; large outputs will share its quota")
save_stage("env", {"nvidia_smi": smi, "python": sys.version.split()[0], "python_path": py, "space": space})
""")

code(r"""
# Cell 3: solution checkout at the pinned commit (skipped if already there)
def head():
    p = sh(["git", "-C", str(SOL), "rev-parse", "HEAD"], timeout=30, check=False)
    return p.stdout.strip() if p.returncode == 0 else None

if LOCAL_SRC:
    if SOL.exists():
        shutil.rmtree(SOL)
    shutil.copytree(LOCAL_SRC, SOL)
elif SOL.exists() and head() and head().startswith(COMMIT):
    log("solution already at", head())
else:
    if SOL.exists():
        shutil.rmtree(SOL)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        token = None  # public repository
    if token:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        _SECRETS.extend([token, basic])
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                   GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {basic}")
    try:
        sh(["git", "clone", "--quiet", REPO_URL, str(SOL)], timeout=300, env=env)
        sh(["git", "-C", str(SOL), "checkout", "--quiet", COMMIT], timeout=60, env=env)
    finally:
        del env
        token = basic = None
assert LOCAL_SRC or (head() or "").startswith(COMMIT), f"checked out {head()}, expected {COMMIT}"
assert (SOL / "run.sh").exists(), "run.sh missing: wrong commit?"
dirty = sh(["git", "-C", str(SOL), "status", "--porcelain"], timeout=30, check=False).stdout.strip() if not LOCAL_SRC else "n/a"
assert not dirty or LOCAL_SRC, f"solution checkout is not clean: {dirty[:500]}"
save_stage("repo", {"commit": head(), "local_src": bool(LOCAL_SRC)})
""")

code(r"""
# Cell 4: dependencies as the kit README prescribes, plus the solution pins, and the model cache
t0 = time.time()
log("pip: harness dependency (kit README)"); sh([PY, "-m", "pip", "install", "-q", "soup-cli[train]==0.78.0"], timeout=900)
log("pip: solution pins (run.sh installs them again; this only makes that step fast)")
sh([PY, "-m", "pip", "install", "-q", "-r", "requirements.txt", "-r", "requirements-gpu.txt"], timeout=900, cwd=SOL)
sh([PY, "-m", "pip", "uninstall", "-y", "-q", "torchao"], timeout=300, check=False)  # kit README
model_path = None
if PREWARM_MODEL_CACHE:
    log("model download into", os.environ["HF_HOME"])
    model_path = sh([PY, "-c", "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-0.6B'))"],
                    timeout=900).stdout.strip().splitlines()[-1]
keep = ("torch", "transformers", "peft", "trl", "accelerate", "safetensors", "tokenizers", "huggingface", "soup-cli",
        "fastapi", "uvicorn", "pydantic", "datasets")
freeze = [l for l in sh([PY, "-m", "pip", "freeze"], timeout=120).stdout.splitlines() if l.lower().startswith(keep)]
ver = sh([PY, "-c", "import torch; print(torch.__version__, torch.version.cuda)"], timeout=120).stdout.strip()
save_stage("deps", {"packages": freeze, "torch_cuda": ver, "model_path": model_path, "prewarmed_cache": PREWARM_MODEL_CACHE,
                    "seconds": round(time.time() - t0, 1)})
print("\n".join(freeze), "\n", ver)
""")

code(r"""
# Cell 5: locate and verify the official kit (read-only input; never modified) and derive the time bounds
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_kit(d):
    got = {n: sha256(d / n) for n in KIT_SHA256 if (d / n).exists()}
    missing = sorted(set(KIT_SHA256) - set(got))
    bad = sorted(n for n in got if got[n] != KIT_SHA256[n])
    return got, missing, bad

found = sorted(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True))
assert found, "attach the official harness kit dataset (run_stand.sh not found under /kaggle/input)"
KIT = pathlib.Path(found[0]).parent
got, missing, bad = verify_kit(KIT)
assert not missing and not bad, f"kit differs from the official one: missing={missing} modified={bad}"
contest = json.loads((KIT / "contest.json").read_text())
ref = json.loads((KIT / "reference.json").read_text())
TO = contest["timeouts"]
scen = sum(TO["scenario_x_reference_makespan"] * m["makespan_s"] + TO["scenario_extra_s"] for m in ref["metrics"].values())
# ready (kit: 300 s) + every scenario's own timeout + two isolation rounds + generous room for quality/isolation eval
HARNESS_TIMEOUT_S = int(contest["service"]["ready_timeout_s"] + scen + 2 * TO["isolation_round_s"] + 3600)
log(f"kit OK at {KIT}; reference seed {ref['seed']}; per-run upper bound {HARNESS_TIMEOUT_S} s "
    f"(README estimate ~40 min)")
save_stage("kit", {"dir": str(KIT), "sha256": got, "contest_version": contest.get("version"),
                   "reference_seed": ref["seed"], "timeout_s": HARNESS_TIMEOUT_S,
                   "reference_metrics": ref["metrics"]})
""")

code(r"""
# Cell 6: offline check of each profile's effective configuration (CPU-only import of the solution's config)
checked = {}
for prof in PROFILES_TO_RUN:
    env = dict(os.environ, SOUP_PROFILE=prof)
    lines = sh([PY, "-c", "import json; from src.core.config import Settings; s = Settings.from_env().validate(); "
                          "print(s.data_dir); print(json.dumps(s.public_config()))"],
               timeout=120, cwd=SOL, env=env).stdout.strip().splitlines()
    data_dir, cfg = pathlib.Path(lines[-2]), json.loads(lines[-1])
    # The service's artifacts (one tar per job) must not land on /kaggle/working.
    assert not str(data_dir.resolve()).startswith("/kaggle/working"), f"{prof}: data dir {data_dir} is on /kaggle/working"
    probe = data_dir if data_dir.exists() else data_dir.parent
    assert free_gb(probe) >= MIN_FREE_GB, f"{prof}: only {free_gb(probe):.1f} GB free for artifacts at {probe}"
    cfg["_data_dir"] = str(data_dir)
    diff = {k: (cfg.get(k), v) for k, v in EXPECTED[prof].items() if cfg.get(k) != v}
    assert not diff, f"{prof}: effective config differs from EXPECTED: {diff}"
    checked[prof] = cfg
    log(prof, "->", {k: cfg.get(k) for k in ("engine_mode", "max_active_adapters", "fast_extra_slots",
                                             "shared_token_budget", "balance_margin_s", "shared_preemption",
                                             "answer_only_logits", "batch_order", "share_policy", "async_export",
                                             "single_segment_fast_path", "startup_mode")})
save_stage("profiles_offline", {"configs": checked})
""")

md(r"""
## Cell 7: official runs (one per profile)
Cell 7a defines the helpers. For each profile, cell 7 launches the kit's `run_stand.sh` detached, with `SOUP_PROFILE` in its environment.
- A light watcher polls `GET /v1/stats` every 30 s. It checks the live `config` against `EXPECTED` once, aborting at once on a mismatch, and keeps the last aggregate snapshot.
- The run is bounded by the cell 5 limit. After it ends, the cell checks that the service is gone and the GPUs are free.
- The kit's own outputs (`drive/`, `iso/`, `score.md`, logs) are written to `RAW_OUT/<profile>/` (not `/kaggle/working`).
  Compact evidence is copied to `/kaggle/working/harness/evidence/<profile>/` and zipped after every run.
""")

code(r"""
# Cell 7a: run helpers (definitions only; rerun after a kernel restart before 7 or 7b)
def kill_tree(pgid):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        time.sleep(5)

def stop_stray_service():
    # The kit starts the service in its own session (setsid); on abort, stop only our uvicorn app.
    p = sh(["pgrep", "-f", "uvicorn src.main:app"], timeout=30, check=False)
    for pid in [int(x) for x in p.stdout.split()]:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(30):
        if not service_up():
            break
        time.sleep(1)

def wait_gpus_free(timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        if not gpu_apps() and not service_up():
            return True
        time.sleep(3)
    return False

class StatsWatcher(threading.Thread):
    def __init__(self, profile, abort):
        super().__init__(daemon=True)
        self.profile, self.abort, self.stop_ev = profile, abort, threading.Event()
        self.config, self.config_ok, self.last, self.polls = None, None, None, 0
    def run(self):
        while not self.stop_ev.wait(30):
            code_, body = http_get("/v1/stats", timeout=5)
            if code_ != 200 or not isinstance(body, dict):
                continue
            self.polls += 1
            self.last = {k: body.get(k) for k in ("profile", "engine_mode", "jobs_total", "jobs_by_status",
                                                  "optimizer_steps_done", "scheduler", "workers_stats", "estimator")}
            self.last["engine_shared"] = body.get("engine_stats", {}).get("shared")
            self.last["devices"] = body.get("engine_stats", {}).get("devices")
            if self.config is None:
                self.config = body.get("config") or {}
                diff = {k: (self.config.get(k), v) for k, v in EXPECTED[self.profile].items() if self.config.get(k) != v}
                self.config_ok = not diff
                if diff:
                    log(f"[watcher] LIVE CONFIG MISMATCH for {self.profile}: {diff}; aborting the run")
                    self.abort()

def collect(run_dir):
    res = {}
    for rel in ("ready.txt", "score.md"):
        p = run_dir / rel
        res[rel] = p.read_text()[-4000:] if p.exists() else None
    for rel in ("drive/drive.json", "drive/quality.json", "drive/score.json", "iso/isolation.json"):
        p = run_dir / rel
        res[rel] = json.loads(p.read_text()) if p.exists() else None
    return res

def finalize(prof, t0, rc, aborted, watcher):
    # Stop leftovers, verify GPUs and kit, and record the kit's own outputs for one profile.
    run_dir = RAW_OUT / prof
    stop_stray_service()
    freed = wait_gpus_free(120)
    res = collect(run_dir)
    kit_after = verify_kit(kit_dir())
    score = res.get("drive/score.json") or {}
    drive = res.get("drive/drive.json") or {}
    complete = rc == 0 and not aborted and res.get("drive/score.json") is not None
    why = None if complete else (aborted or (f"exit {rc}" if rc not in (0, None) else None)
                                 or ("no drive/score.json" if res.get("drive/score.json") is None else "unknown"))
    evidence = compact_evidence(prof, run_dir) if run_dir.exists() else None
    st0 = load_state()
    save_stage(f"run:{prof}", {
        "complete": complete, "incomplete_reason": why,
        "commit": st0.get("repo", {}).get("commit"), "packages": st0.get("deps", {}).get("packages"),
        "offline_config": st0.get("profiles_offline", {}).get("configs", {}).get(prof),
        "space_after": space_report(), "evidence": evidence,
        "returncode": rc, "aborted": aborted, "seconds": round(time.time() - t0, 1),
        "ready_txt": res["ready.txt"],
        "live_config": watcher.config if watcher else None, "live_config_ok": watcher.config_ok if watcher else None,
        "stats_polls": watcher.polls if watcher else 0, "last_stats_snapshot": watcher.last if watcher else None,
        "score": score.get("score"), "gates": score.get("gates"), "ratios": score.get("ratios"),
        "passed": score.get("passed"), "tiebreak_fast_p95": score.get("tiebreak_fast_p95"),
        "scenario_metrics": {n: s_.get("metrics") for n, s_ in (drive.get("scenarios") or {}).items()},
        "api_checks": drive.get("api_checks"),
        "quality": {k: (res.get("drive/quality.json") or {}).get(k) for k in ("pass", "by_scenario", "failures", "missing")},
        "isolation": {k: (res.get("iso/isolation.json") or {}).get(k)
                      for k in ("pass", "canary", "canary_A", "garbage", "suspect_reuse")},
        "gpus_freed": freed, "kit_unchanged": not kit_after[1] and not kit_after[2],
        "run_dir": str(run_dir)})
    (PRIVATE / "harness.json").unlink(missing_ok=True)
    log("evidence:", zip_evidence(), "| complete:", complete, "" if complete else f"({why})")
    print(res["score.md"] or "(no score.md: see run_stand.console.log and solution.log)")
    assert freed, f"GPU processes still present after the run: {gpu_apps()}"
    assert not kit_after[1] and not kit_after[2], "the harness kit changed during the run"

def run_profile(prof):
    run_dir = RAW_OUT / prof
    if run_dir.exists():
        # Never copy a previous run. Its evidence is recorded by finalize(); if it is not, keep it
        # aside by a rename on the same filesystem (no copy) and record that.
        if f"run:{prof}" in load_state():
            safe_rmtree(run_dir)
        else:
            aside = RAW_OUT / f"{prof}.unrecorded-{int(time.time())}"
            os.rename(run_dir, aside)
            save_stage(f"unrecorded:{prof}", {"moved_to": str(aside), "evidence": compact_evidence(f"{prof}.unrecorded", aside)})
    space = check_space()
    save_stage(f"space_before:{prof}", space)
    run_dir.mkdir(parents=True)
    env = dict(os.environ, SOUP_PROFILE=prof)
    if ISO_SEED is not None:
        env["ISO_SEED"] = str(ISO_SEED)
    env["PYTHON"] = PY  # run.sh uses the verified interpreter (also first on PATH as `python`)
    for k in ("SOUP_SKIP_INSTALL", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env.pop(k, None)  # run.sh decides installation and offline mode itself
    assert not service_up() and wait_gpus_free(10), "GPUs or :8000 busy before the run"
    t0 = time.time()
    console = open(run_dir / "run_stand.console.log", "w")
    proc = subprocess.Popen(["bash", str(kit_dir() / "run_stand.sh"), str(SOL), str(run_dir)], stdout=console,
                            stderr=subprocess.STDOUT, env=env, start_new_session=True)
    (PRIVATE / "harness.json").write_text(json.dumps({"pid": proc.pid, "profile": prof, "t0": t0}))
    aborted = {"why": None}
    def abort(why="config mismatch"):
        aborted["why"] = why
        kill_tree(proc.pid); stop_stray_service()
    watcher = StatsWatcher(prof, abort); watcher.start()
    last_print = 0
    while proc.poll() is None:
        if time.time() - t0 > load_state()["kit"]["timeout_s"]:
            abort("timeout"); break
        if time.time() - last_print > 120:
            tail = (run_dir / "run_stand.console.log").read_text()[-600:]
            log(f"[{prof}] running {time.time() - t0:.0f}s; console tail:\n" + redact(tail))
            last_print = time.time()
        time.sleep(5)
    watcher.stop_ev.set()
    finalize(prof, t0, proc.poll(), aborted["why"], watcher)
""")

code(r"""
# Cell 7: run the official harness for each selected profile (needs cell 7a)
for prof in PROFILES_TO_RUN:
    if f"run:{prof}" in load_state() and not FORCE_RERUN:
        log(f"{prof}: already recorded; skipping (set FORCE_RERUN = True to repeat)")
        continue
    log(f"=== official run: SOUP_PROFILE={prof} ===")
    run_profile(prof)
""")

code(r"""
# Cell 7b: re-attach after a kernel restart (needs cells 1, 5 and 7a; waits for the detached run, then records it)
info = json.loads((PRIVATE / "harness.json").read_text()) if (PRIVATE / "harness.json").exists() else None
if not info:
    log("no detached harness run recorded")
else:
    prof, pid = info["profile"], info["pid"]
    def alive(p):
        try:
            os.kill(p, 0); return True
        except ProcessLookupError:
            return False
    while alive(pid) and time.time() - info["t0"] < load_state()["kit"]["timeout_s"]:
        log(f"[{prof}] still running ({time.time() - info['t0']:.0f}s)"); time.sleep(60)
    if alive(pid):
        log("timeout reached: run cell 7c to abort")
    else:
        # Live config could not be watched across the restart: live_config_ok stays None (not verified).
        finalize(prof, info["t0"], None, "kernel restarted; re-attached", None)
""")

code(r"""
# Cell 7c: abort a running harness and clean up the service and GPUs (safe to run any time)
info = json.loads((PRIVATE / "harness.json").read_text()) if (PRIVATE / "harness.json").exists() else None
if info:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(info["pid"], sig)
        except ProcessLookupError:
            break
        time.sleep(5)
    (PRIVATE / "harness.json").unlink(missing_ok=True)
p = sh(["pgrep", "-f", "uvicorn src.main:app"], timeout=30, check=False)
for pid in [int(x) for x in p.stdout.split()]:
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
time.sleep(5)
log("service up:", service_up(), "| GPU processes:", gpu_apps() or "none")
""")

code(r"""
# Cell 7d: free space: delete raw run directories whose evidence is already recorded (path-checked; safe any time)
st_ = load_state()
for d in sorted(RAW_OUT.iterdir()) if RAW_OUT.exists() else []:
    prof = d.name.split(".")[0]
    recorded = f"run:{prof}" in st_ and (st_[f"run:{prof}"].get("evidence") or {}).get("dir")
    if d.is_dir() and (recorded or ".unrecorded-" in d.name):
        log("deleting", d, "(evidence recorded)" if recorded else "(unrecorded copy; evidence saved)")
        safe_rmtree(d)
    else:
        log("keeping", d, "(no recorded evidence)")
log("free space:", {k: v["free_gb"] for k, v in space_report().items()})
""")

code(r"""
# Cell 8: summary of every recorded run (copied from the kit's own outputs; nothing computed here)
st_ = load_state()
(OUT.parent / "harness_results.json").write_text(json.dumps(st_, indent=1, default=str))
rows = []
for prof in EXPECTED:
    r = st_.get(f"run:{prof}")
    if not r:
        continue
    print(f"== {prof}: complete={r.get('complete')} ({r.get('incomplete_reason')}) commit={(r.get('commit') or '')[:12]}")
    print(f"== {prof}: score={r['score']} passed={r['passed']} gates={r['gates']} aborted={r['aborted']} "
          f"live_config_ok={r['live_config_ok']} kit_unchanged={r['kit_unchanged']} ({r['seconds']} s)")
    print("   ratios:", r["ratios"])
    print("   ready:", (r["ready_txt"] or "").strip())
    for n, m in (r["scenario_metrics"] or {}).items():
        if m:
            print(f"   {n}: in_sla {m.get('in_sla')}/{m.get('n_jobs')} makespan {m.get('makespan_s')} s "
                  f"ratio {m.get('ratio_vs_reference')} fast p95 {m.get('fast_slowdown_p95')}")
    q = r["quality"] or {}
    print("   quality pass:", q.get("pass"), {n: (v.get("mean_delta"), v.get("max_delta")) for n, v in (q.get("by_scenario") or {}).items()})
    print("   isolation:", r["isolation"])
log("results:", OUT.parent / "harness_results.json", "| evidence:", OUT / "evidence.zip", "| raw outputs:", RAW_OUT)
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).resolve().parent / "harness_run.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, len(cells), "cells")
