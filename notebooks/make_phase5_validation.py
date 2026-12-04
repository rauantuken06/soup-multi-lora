"""Generates notebooks/phase5_validation.ipynb.

    python notebooks/make_phase5_validation.py

Edit the cells here, not in the .ipynb, so the notebook stays reviewable.
Same architecture as make_phase3_phase4_validation.py: restartable stages persisted
to JSON, secrets only through Kaggle Secrets and environment variables, bounded
timeouts, no torch import in the notebook kernel (GPU work runs in subprocesses).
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
# Phase 5 validation: performance optimizations and reliability (Kaggle T4 x2)

**Setup**
1. Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**.
2. In cell 1 set `REPO_URL` and `COMMIT` (branch `feat/phase5-optimization`, a pinned SHA).
   For a private repo add a Kaggle secret `GITHUB_TOKEN`. It reaches git only through environment
   variables and is redacted from all output.
3. The harness kit is **not** needed here and is never read. Official scores come only from `harness_run.ipynb`.

**Stages** (each persisted to `/kaggle/working/phase5/state.json` as soon as it finishes)

| # | Stage | What it checks |
|---|-------|----------------|
| 1 | env | 2 x T4, driver, free disk space (no torch in this kernel) |
| 2 | repo | pinned checkout, clean tree |
| 3 | deps | solution pins, model cache, package versions |
| 4 | cpu_suite | the full CPU test suite on Kaggle |
| 5 | regression | every Phase 2-4 GPU test (single engine, shared engine, isolation, scheduler) |
| 6 | answer_only | H3: answer-only vs full logits (FP32 control, Qwen FP16 step, multi-step run) |
| 7 | shared_fast_path | shared pass with answer-only logits, single-segment fast path, phase timing |
| 7b | isolation | HTTP isolation regression on `adaptive-hybrid` and `optimized-shared`: canary, garbage neighbour, staggered arrivals (dynamic admission), many simultaneous jobs, concurrent async exports, every served archive validated |
| 8 | export | deferred export equals synchronous export; PEFT load of exports |
| 9 | startup | sequential two-GPU startup with health check, report, clean stop |
| 10 | runsh_startup | `run.sh` readiness for each candidate profile (budget 300 s), effective config |
| 11 | http_smoke | mixed HTTP workload on `adaptive-hybrid`: done jobs, tars, 404 probes, storage stats |
| 12 | profiles_ab | stable vs optimized-single vs optimized-shared vs adaptive-hybrid on identical workloads |
| 13 | summary | stage table and compact evidence zip |

**Restartable.** After a kernel restart run cell 1, then continue with any later stage. Cells 1-3 are
prerequisites. GPU stages (5-9, 12) are independent `pytest` subprocesses with timeouts; they refuse to run while
the service holds the GPUs (stop it with cell 11c). If a stage fails, read `/kaggle/working/phase5/<stage>.log`,
fix, and rerun just that cell: its entry in the state file is overwritten.

**Honesty rules**
- Nothing here is a pre-filled result. Every number comes from this run.
- A stage passes only if its pytest return code is 0 and at least one test passed. Skipped or deselected tests never count.
- Stage 12 is a controlled measurement on synthetic workloads. It is not a competition score and does not replace
  the official harness.
""")

code(r"""
# Cell 1: configuration and helpers (safe to rerun at any time)
import base64, json, math, os, pathlib, re, shutil, signal, subprocess, sys, time, urllib.error, urllib.request

REPO_URL = "https://github.com/OWNER/soup-multi-lora.git"   # <- set
COMMIT = "SET_THE_COMMIT_SHA"                              # <- set (pinned commit of feat/phase5-optimization)
LOCAL_SRC = None                                           # or "/kaggle/input/<dataset>/soup-multi-lora"
CANDIDATES = ["optimized-single", "optimized-shared", "adaptive-hybrid"]
SMOKE_PROFILE = "adaptive-hybrid"
MIN_FREE_GB = 5.0

SOL = pathlib.Path("/kaggle/working/solution")
OUT = pathlib.Path("/kaggle/working/phase5"); OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT / "state.json"
SCRATCH = pathlib.Path("/tmp/phase5-scratch"); SCRATCH.mkdir(exist_ok=True)   # large outputs: not /kaggle/working
PRIVATE = pathlib.Path("/tmp/phase5-private"); PRIVATE.mkdir(exist_ok=True)   # tokens and pids
os.environ["HF_HOME"] = "/tmp/hf-home"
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

def http(method, path, body=None, token=None, raw=False, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return r.status, (b if raw else json.loads(b or b"{}"))
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (urllib.error.URLError, OSError) as e:
        return 0, type(e).__name__

def service_up() -> bool:
    return http("GET", "/v1/stats", timeout=3)[0] in (200, 503)

def free_space() -> dict:
    return {str(p): round(shutil.disk_usage(p).free / 2**30, 2) for p in (pathlib.Path("/kaggle/working"), SCRATCH)}

def model_path() -> str:
    return load_state()["deps"]["model_path"]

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

def parse_pytest(stdout: str):
    summary = next((l for l in reversed(stdout.splitlines()) if re.search(r"(passed|failed|error|no tests ran)", l)), "")
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed)", summary)}
    ok = counts.get("passed", 0) > 0 and not counts.get("failed") and not counts.get("error") and not counts.get("errors")
    return summary.strip("= "), counts, ok

def run_tests(stage: str, args: list, timeout: int, gpu: bool = True, extra_env: dict | None = None) -> dict:
    if gpu and service_up():
        raise RuntimeError("service still running on :8000; stop it first (cell 11c) so the tests get the GPUs")
    env = dict(os.environ, **(extra_env or {}))
    if gpu:
        env.update(SOUP_MODEL_PATH=model_path(), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    cmd = [PY, "-m", "pytest", *args, "-p", "no:cacheprovider"] + (["--run-gpu", "-v", "-s"] if gpu else ["-q"])
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=SOL, env=env, capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        out_ = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        rc, stdout, stderr = -9, out_, f"TIMEOUT after {timeout}s"
    text = redact(stdout + "\n" + stderr)
    (OUT / f"{stage}.log").write_text(text)
    summary, counts, ok = parse_pytest(stdout)
    res = {"args": args, "returncode": rc, "passed_stage": rc == 0 and ok, "summary": summary, "counts": counts,
           "seconds": round(time.time() - t0, 1),
           "measurements": [redact(l) for l in stdout.splitlines() if l.startswith("[")]}
    save_stage(stage, res)
    print(text[-6000:])
    log(stage, "->", summary, f"rc={rc}", f"{res['seconds']}s")
    return res

log("config ready; stages so far:", list(load_state()))
""")

code(r"""
# Cell 2 (stage 1, env): GPUs, driver, Python, disk (no torch import in this kernel)
smi = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"],
         timeout=60).stdout
print(smi)
rows = [l for l in smi.splitlines()[1:] if l.strip()]
assert len(rows) == 2 and all("T4" in l for l in rows), "need 2 x Tesla T4"
space = free_space()
log("free GB:", space)
assert all(v >= MIN_FREE_GB for v in space.values()), f"less than {MIN_FREE_GB} GB free: {space}"
save_stage("s01_env", {"nvidia_smi": smi, "python": sys.version.split()[0], "free_gb": space})
""")

code(r"""
# Cell 3 (stage 2, repo): checkout at the pinned commit (skipped if already there)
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
for needed in ("src/engine/loss.py", "src/scheduler/ordering.py", "tests/gpu/test_phase5.py"):
    assert (SOL / needed).exists(), f"{needed} missing: wrong commit?"
dirty = "n/a" if LOCAL_SRC else sh(["git", "-C", str(SOL), "status", "--porcelain"], timeout=30).stdout.strip()
save_stage("s02_repo", {"commit": head(), "local_src": bool(LOCAL_SRC), "dirty": dirty})
""")

code(r"""
# Cell 4 (stage 3, deps): solution pins (as run.sh) plus dev tools, and the Qwen weights
t0 = time.time()
sh([PY, "-m", "pip", "install", "-q", "-r", "requirements.txt", "-r", "requirements-gpu.txt",
    "-r", "requirements-dev.txt"], timeout=900, cwd=SOL)
sh([PY, "-m", "pip", "uninstall", "-y", "-q", "torchao"], timeout=300, check=False)
mp = sh([PY, "-c", "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-0.6B'))"],
        timeout=600).stdout.strip().splitlines()[-1]
keep = ("torch", "transformers", "peft", "accelerate", "safetensors", "tokenizers", "huggingface", "soup-cli",
        "fastapi", "uvicorn", "pydantic", "pytest")
freeze = [l for l in sh([PY, "-m", "pip", "freeze"], timeout=120).stdout.splitlines() if l.lower().startswith(keep)]
ver = sh([PY, "-c", "import torch; print(torch.__version__, torch.version.cuda)"], timeout=120).stdout.strip()
data_dir = pathlib.Path(sh([PY, "-c", "from src.core.config import Settings; print(Settings.from_env().data_dir)"],
                          timeout=120, cwd=SOL).stdout.strip().splitlines()[-1])
assert not str(data_dir.resolve()).startswith("/kaggle/working"), f"service data dir {data_dir} is on /kaggle/working"
save_stage("deps", {"model_path": mp, "packages": freeze, "torch_cuda": ver, "python": PY, "data_dir": str(data_dir),
                    "seconds": round(time.time() - t0, 1)})
print("\n".join(freeze), "\n", ver)
""")

code(r"""
# Cell 5 (stage 4): full CPU suite on this machine (no GPU needed; GPU tests are deselected by default)
run_tests("s04_cpu_suite", [], timeout=1800, gpu=False)
""")

md(r"""
## GPU stages (each independent; the service must be stopped)
Timeouts are upper bounds, not expectations. Every stage loads the model on both GPUs in its own process.
""")

code(r"""
# Cell 6 (stage 5): Phase 2-4 GPU regression (everything except the Phase 5 file and the long comparison)
run_tests("s05_regression", ["tests/gpu", "--ignore=tests/gpu/test_phase5.py",
                             "--ignore=tests/gpu/test_engine_comparison.py"], timeout=5400)
""")

code(r"""
# Cell 7 (stage 6): H3 answer-only logits: FP32 control, Qwen FP16 one-step comparison, multi-step run
run_tests("s06_answer_only", ["tests/gpu/test_phase5.py", "-k", "answer_only and not shared_pass"], timeout=2400)
""")

code(r"""
# Cell 8 (stage 7): shared pass with answer-only logits, single-segment fast path, phase timing
run_tests("s07_shared_fast_path", ["tests/gpu/test_phase5.py", "-k", "shared_pass or phase_timer"], timeout=1800)
""")

code(r"""
# Cell 8b (stage 7b): isolation regression under dynamic admission and concurrent async exports
# (same tolerance as the official isolation check: 0.03; canary learned by its own job by > 1.0)
run_tests("s07b_isolation", ["tests/gpu/test_phase5.py", "-k", "isolation_under_dynamic"], timeout=3600)
""")

code(r"""
# Cell 9 (stage 8): deferred export == synchronous export; exported adapters load in PEFT
run_tests("s08_export", ["tests/gpu/test_phase5.py::test_deferred_export_matches_synchronous_export",
                         "tests/gpu/test_cuda_engine.py::test_export_matches_peft_layout_and_logits"], timeout=1800)
""")

code(r"""
# Cell 10 (stage 9): sequential two-GPU startup with health check, startup report, clean stop
run_tests("s09_startup", ["tests/gpu/test_phase5.py", "-k", "sequential_startup"], timeout=1800)
""")

md(r"""
## Stages 10-11: the real `run.sh`
10 starts `run.sh` once per candidate profile, measures readiness (budget 300 s), checks the effective
configuration and the startup report, and stops it. 11a-11c run an HTTP smoke on `SMOKE_PROFILE`.
Status polls and downloads always use the server-generated `job_id`. Tokens stay in `/tmp`.
""")

code(r"""
# Cell 11 helpers: start/stop the service (definitions only)
def start_service(profile: str, budget_s: int = 300) -> dict:
    assert not service_up(), "a service is already running on :8000; stop it first (cell 11c)"
    svc_log = open(SCRATCH / f"service-{profile}.log", "w")
    t0 = time.time()
    env = dict(os.environ, SOUP_PROFILE=profile, SOUP_SKIP_INSTALL="1", PYTHON=PY)
    svc = subprocess.Popen(["bash", "run.sh"], cwd=SOL, stdout=svc_log, stderr=subprocess.STDOUT,
                           start_new_session=True, env=env)
    (PRIVATE / "service.pid").write_text(str(svc.pid))
    code_ = 0
    while time.time() - t0 < budget_s:
        code_ = http("GET", "/v1/stats", timeout=5)[0]
        if code_ == 200 or svc.poll() is not None:
            break
        time.sleep(1)
    ready_s = round(time.time() - t0, 1)
    tail = redact(open(SCRATCH / f"service-{profile}.log").read()[-3000:])
    stats = http("GET", "/v1/stats")[1] if code_ == 200 else None
    return {"profile": profile, "ready": code_ == 200, "ready_s": ready_s, "exit": svc.poll(), "log_tail": tail,
            "config": (stats or {}).get("config"),
            "startup": ((stats or {}).get("engine_stats") or {}).get("startup")}

def stop_service() -> None:
    pid_file = PRIVATE / "service.pid"
    if pid_file.exists():
        pid = int(pid_file.read_text())
        try:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(30):
                if not service_up():
                    break
                time.sleep(1)
            else:
                os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        pid_file.unlink()
    log("service running:", service_up())
""")

code(r"""
# Cell 12 (stage 10): run.sh readiness for every candidate profile
startup = {}
for prof in CANDIDATES:
    r = start_service(prof)
    stop_service()
    time.sleep(5)
    startup[prof] = r
    log(prof, "ready" if r["ready"] else "NOT READY", f"{r['ready_s']} s", r["startup"])
    if not r["ready"]:
        print(r["log_tail"])
ok = all(r["ready"] and r["ready_s"] < 300 and (r["config"] or {}).get("profile") == p for p, r in startup.items())
save_stage("s10_runsh_startup", {"passed_stage": ok, "profiles": startup})
assert ok, "a candidate profile did not become ready within 300 s with its own configuration"
""")

code(r"""
# Cell 13a (stage 11): start the smoke service
r = start_service(SMOKE_PROFILE)
print(r["log_tail"])
assert r["ready"], f"service not ready after {r['ready_s']} s"
save_stage("s11_ready", r)
""")

code(r"""
# Cell 13b-1: HTTP job driver (pure function; the CPU suite exercises it against the real app)
def drive_jobs_http(http, plan, timeout_s, poll_s=0.25, log=print, now=time.time, sleep=time.sleep):
    # plan: [(offset_s, body)]. The client job_id is only a local key: the service generates its own
    # job_id, and every poll and download must use the server id from the POST response.
    keys = [b["job_id"] for _, b in plan]
    assert len(set(keys)) == len(keys), "client job_ids must be unique (local correlation keys)"
    pending = sorted(plan, key=lambda p: p[0])
    sub, status, last = {}, {}, {}
    t0 = now(); last_report = t0
    while len(status) < len(plan):
        if now() - t0 > timeout_s:
            raise AssertionError(f"timeout after {timeout_s}s; pending={sorted(set(keys) - set(status))} last={last}")
        while pending and now() - t0 >= pending[0][0]:
            _, body = pending.pop(0)
            c, r = http("POST", "/v1/jobs", body, timeout=60)
            if c != 200:
                raise AssertionError(f"POST {body['job_id']}: HTTP {c}: {str(r)[:300]}")
            if not isinstance(r, dict) or not r.get("job_id") or not r.get("token"):
                raise AssertionError(f"POST {body['job_id']}: response lacks job_id/token")
            sub[body["job_id"]] = {"job_id": r["job_id"], "token": r["token"], "t": now()}
            log(f"submitted {body['job_id']} -> server id {r['job_id'][:8]}... ({len(sub)}/{len(plan)})")
        for key, s in sub.items():
            if key in status:
                continue
            c, st = http("GET", f"/v1/jobs/{s['job_id']}", token=s["token"])
            if c != 200 or not isinstance(st, dict) or "status" not in st:
                raise AssertionError(f"status of {key} (server id {s['job_id'][:8]}...): HTTP {c}")
            last[key] = st["status"]
            if st["status"] in ("done", "failed"):
                status[key] = {**st, "service_s": round(now() - s["t"], 2)}
                log(f"{key}: {st['status']} {st['done_steps']}/{st['total_steps']} loss={st['loss']} "
                    f"({len(status)}/{len(plan)} finished)")
        if now() - last_report >= 10:
            log(f"progress: {len(sub)}/{len(plan)} submitted, {len(status)} finished, states={last}")
            last_report = now()
        if len(status) < len(plan):
            sleep(poll_s)
    return sub, status
""")

code(r"""
# Cell 13b-2: mixed workload (a batch burst, fast arrivals, a large late job; bounded: 1500 s)
import io, tarfile
assert service_up(), "start the service first (cell 13a)"
ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def smoke_job(i, tier, n, bs, r, targets, max_len, epochs=1):
    ex = [{"instruction": f"Smoke {i}: add {k} and {3 * i}.", "input": "", "output": f"{k} + {3 * i} = {k + 3 * i}."}
          for k in range(n)]
    return {"job_id": f"smoke{i}", "tier": tier, "lora": {"r": r, "alpha": 2 * r, "targets": targets},
            "train": {"lr": 2e-4, "epochs": epochs, "batch_size": bs, "max_len": max_len, "seed": 7 + i},
            "examples": ex}

plan = [(0.0, smoke_job(i, "batch", 8 + 4 * i, 1 + i % 4, 8, ["q_proj", "v_proj"], 256)) for i in range(1, 7)]
plan += [(3.0, smoke_job(10, "fast", 16, 4, 8, ["q_proj", "v_proj"], 256)),
         (4.0, smoke_job(11, "fast", 33, 16, 4, ["q_proj", "v_proj"], 128)),
         (6.0, smoke_job(12, "batch", 48, 8, 64, ALL, 1024)), (6.0, smoke_job(13, "batch", 20, 1, 32, ALL[:4], 512))]
STATS_BEFORE = http("GET", "/v1/stats")[1]
t0 = time.time()
sub, status = drive_jobs_http(http, plan, timeout_s=1500, log=log)
wall = time.time() - t0
for at, body in plan:
    key, s = body["job_id"], sub[body["job_id"]]
    st = status[key]
    n, bs, ep = len(body["examples"]), body["train"]["batch_size"], body["train"]["epochs"]
    assert st["status"] == "done", (key, st)
    assert st["done_steps"] == st["total_steps"] == math.ceil(n / bs) * ep, (key, st)
    c, data = http("GET", f"/v1/jobs/{s['job_id']}/adapter", token=s["token"], raw=True, timeout=120)
    assert c == 200, (key, c)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        ms = tf.getmembers()
        assert sorted(m.name for m in ms) == ["adapter_config.json", "adapter_model.safetensors"] and all(m.isreg() for m in ms)
        st_bytes = tf.extractfile("adapter_model.safetensors").read()
        hlen = int.from_bytes(st_bytes[:8], "little")
        header = json.loads(st_bytes[8:8 + hlen])
        end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        assert len(st_bytes) == 8 + hlen + end, (key, "truncated safetensors")
first = sub["smoke1"]
assert http("GET", f"/v1/jobs/{first['job_id']}", token="0" * 32)[0] == 404
assert http("GET", "/v1/jobs/smoke1", token=first["token"])[0] == 404
STATS = http("GET", "/v1/stats")[1]
text = json.dumps(STATS)
assert all(s["token"] not in text for s in sub.values()), "stats leaked a token"
save_stage("s11_http_smoke", {"passed_stage": True, "wall_s": round(wall, 1), "status": status,
                              "artifacts": STATS.get("artifacts"), "scheduler": STATS.get("scheduler"),
                              "workers": STATS.get("workers_stats"),
                              "shared": STATS["engine_stats"].get("shared"),
                              "devices": STATS["engine_stats"].get("devices"),
                              "note": "counters are cumulative since service start"})
print(json.dumps({"artifacts": STATS.get("artifacts"), "scheduler": STATS.get("scheduler")}, indent=1)[:4000])
""")

code(r"""
# Cell 13c: stop the service (also works after a kernel restart)
stop_service()
""")

md(r"""
## Stage 12: profile A/B on identical synthetic workloads
Stable vs optimized-single vs optimized-shared vs adaptive-hybrid. Every mode uses the same loaded runtimes.
Correctness is asserted (every job done, exact steps, valid tars, base unchanged, validation loss within 0.1 of
stable). Wall time, tokens/s, peak memory, pass and timing counters are recorded in `phase5_ab.json`, never asserted.
""")

code(r"""
# Cell 14 (stage 12): A/B (results persisted per workload)
ab_file = OUT / "phase5_ab.json"
run_tests("s12_profiles_ab", ["tests/gpu/test_phase5.py", "-k", "profiles_ab"], timeout=7200,
          extra_env={"SOUP_PHASE5_OUT": str(ab_file)})
if ab_file.exists():
    AB = json.loads(ab_file.read_text())
    table = {w: {m: {k: v.get(k) for k in ("wall_s", "wall_ratio_vs_stable", "supervised_tokens_per_s", "steps",
                                           "peak_reserved_gib")}
                 | {"max_abs_val_delta": max(abs(x) for x in v["val_loss_delta_vs_stable"].values())}
                 for m, v in by.items()} for w, by in AB.items()}
    save_stage("s12_ab_table", {"table": table})
    print(json.dumps(table, indent=1))
""")

code(r"""
# Cell 15 (stage 13): summary and compact evidence (logs and JSON only; no adapters or weights)
st_ = load_state()
summary = {k: {"passed_stage": v.get("passed_stage"), "summary": v.get("summary"), "rc": v.get("returncode")}
           for k, v in st_.items() if k.startswith("s") and k[1:3].isdigit()}
print(json.dumps(summary, indent=1))
expected = ["s01_env", "s02_repo", "s04_cpu_suite", "s05_regression", "s06_answer_only", "s07_shared_fast_path",
            "s07b_isolation", "s08_export", "s09_startup", "s10_runsh_startup", "s11_http_smoke", "s12_profiles_ab"]
missing = [s for s in expected if s not in st_]
failed = [k for k in expected if k in st_ and st_[k].get("passed_stage") is False]
(OUT / "phase5_validation.json").write_text(json.dumps(st_, indent=1, default=str))
zip_path = shutil.make_archive(str(OUT.parent / "phase5_evidence"), "zip", root_dir=OUT)
log("stages missing:", missing or "none", "| stages failed:", failed or "none")
log("commit:", st_.get("s02_repo", {}).get("commit"), "| evidence:", zip_path, "| free GB:", free_space())
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).resolve().parent / "phase5_validation.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, len(cells), "cells")
