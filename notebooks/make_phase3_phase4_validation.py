"""Generates notebooks/phase3_phase4_validation.ipynb.

    python notebooks/make_phase3_phase4_validation.py

Edit the cells here, not in the .ipynb, so the notebook stays reviewable.
Same architecture as make_phase2_smoke.py: restartable stages persisted to JSON,
secrets only through Kaggle Secrets and environment variables, bounded timeouts.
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
# Phase 3 & 4 validation: shared multi-LoRA engine and dynamic scheduling (Kaggle T4 x2)

**Setup**
1. Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**.
2. In cell 1 set `REPO_URL` and `COMMIT` (branch `feat/multi-lora-engine`, a pinned SHA).
   For a private repo add a Kaggle secret `GITHUB_TOKEN`. The token reaches git only through
   environment variables (never argv, never the remote URL) and is redacted from all error text.
3. The harness kit dataset is **not** needed here. The notebook never reads harness or reference data.

**Restartable by design**
- Each stage writes its result to `/kaggle/working/phase34/state.json` as soon as it finishes.
  After a kernel restart, run cell 1 and continue with any later stage.
- Cells 1–4 (config, environment, repository, dependencies + model cache) are prerequisites.
- Every GPU stage (5–10, 12, 13) is an independent `pytest` subprocess with a timeout. Stages can run in any order.
- Stage 11 (HTTP smoke) starts `run.sh` with `SOUP_PROFILE=conservative-shared`, and stops it at the end.
  GPU test stages refuse to run while the service holds the GPUs.

**Honesty rules**
- Nothing here is a pre-filled result. Every number comes from this run.
- A stage passes only if its pytest return code is 0. Deselected or skipped tests never count as passed.
- The comparison (stage 12) is a controlled measurement on synthetic workloads. It is not a competition score.
""")

code(r"""
# Cell 1: configuration and helpers (safe to rerun at any time)
import base64, json, math, os, pathlib, re, shutil, signal, subprocess, sys, time, urllib.error, urllib.request

REPO_URL = "https://github.com/OWNER/soup-multi-lora.git"   # <- set
COMMIT = "SET_THE_COMMIT_SHA"                              # <- set (pinned commit of feat/multi-lora-engine)
LOCAL_SRC = None                                           # or "/kaggle/input/<dataset>/soup-multi-lora"

SOL = pathlib.Path("/kaggle/working/solution")
OUT = pathlib.Path("/kaggle/working/phase34"); OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT / "state.json"
PRIVATE = pathlib.Path("/tmp/phase34-private"); PRIVATE.mkdir(exist_ok=True)  # tokens: never in /kaggle/working
os.environ["HF_HOME"] = "/tmp/hf-home"          # one model cache for every process (set before any HF import)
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
    # Run without a shell; on failure raise with redacted output only (never the env).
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

def model_path() -> str:
    return load_state()["deps"]["model_path"]

def run_gpu_tests(stage: str, args: list, timeout: int = 1800, extra_env: dict | None = None) -> dict:
    # One pytest subprocess per stage; the service must be stopped (GPU memory).
    if service_up():
        raise RuntimeError("service still running on :8000; stop it first (cell 11c) so the tests get the GPUs")
    env = dict(os.environ, SOUP_MODEL_PATH=model_path(), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               **(extra_env or {}))
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", *args, "--run-gpu", "-v", "-s", "-p", "no:cacheprovider"],
                           cwd=SOL, env=env, capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, stdout, stderr = -9, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), f"TIMEOUT after {timeout}s"
    text = redact(stdout + "\n" + stderr)
    (OUT / f"{stage}.log").write_text(text)
    summary = next((l for l in reversed(stdout.splitlines()) if re.search(r"(passed|failed|error|no tests ran)", l)), "")
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed)", summary)}
    diag = [redact(l) for l in stdout.splitlines() if l.startswith("[")]
    res = {"args": args, "returncode": rc, "passed_stage": rc == 0 and counts.get("passed", 0) > 0
           and not counts.get("failed") and not counts.get("error") and not counts.get("errors"),
           "summary": summary.strip("= "), "counts": counts, "seconds": round(time.time() - t0, 1),
           "measurements": diag}
    save_stage(stage, res)
    print(text[-6000:])
    log(stage, "->", res["summary"], f"rc={rc}", f"{res['seconds']}s")
    return res

log("config ready; stages so far:", list(load_state()))
""")

code(r"""
# Cell 2 (stage 1, env): GPUs, drivers, Python
import torch
smi = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"], timeout=60).stdout
print(smi)
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
log("torch", torch.__version__, "cuda", torch.version.cuda, "devices", names)
assert len(names) == 2 and all("T4" in n for n in names), f"need 2 x Tesla T4, got {names}"
save_stage("env", {"names": names, "torch": torch.__version__, "cuda": torch.version.cuda,
                   "python": sys.version.split()[0], "nvidia_smi": smi})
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
        # git reads extra config from the environment: nothing secret appears in argv or the remote URL.
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                   GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {basic}")
    try:
        sh(["git", "clone", "--quiet", REPO_URL, str(SOL)], timeout=300, env=env)
        sh(["git", "-C", str(SOL), "checkout", "--quiet", COMMIT], timeout=60, env=env)
    finally:
        del env
        token = basic = None
assert head() is None or head().startswith(COMMIT) or LOCAL_SRC, f"checked out {head()}, expected {COMMIT}"
files = sorted(os.listdir(SOL))
log("solution:", head() or "(no git)", files)
for needed in ("src/engine/shared_engine.py", "tests/gpu/test_shared_engine.py", "tests/gpu/test_engine_comparison.py"):
    assert (SOL / needed).exists(), f"{needed} missing: wrong commit?"
save_stage("repo", {"commit": head(), "files": files})
""")

code(r"""
# Cell 4 (stages 3-4, deps + model cache): solution pins, as run.sh, and the Qwen weights
t0 = time.time()
log("pip: solution pins"); sh([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt",
                              "-r", "requirements-gpu.txt", "-r", "requirements-dev.txt"], timeout=900, cwd=SOL)
sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], timeout=300, check=False)
log("model download into", os.environ["HF_HOME"])
mp = sh([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-0.6B'))"],
        timeout=600).stdout.strip().splitlines()[-1]
keep = ("torch", "transformers", "peft", "accelerate", "safetensors", "tokenizers", "huggingface", "soup-cli",
        "fastapi", "uvicorn", "pydantic", "pytest")
freeze = [l for l in sh([sys.executable, "-m", "pip", "freeze"], timeout=120).stdout.splitlines() if l.lower().startswith(keep)]
save_stage("deps", {"model_path": mp, "packages": freeze, "seconds": round(time.time() - t0, 1)})
print("\n".join(freeze))
""")

md(r"""
## GPU test stages (each is independent; the service must be stopped)
Every stage loads the model on both GPUs in its own process. Timeouts are generous upper bounds, not expectations.
""")

code(r"""
# Cell 5 (stage 5): single-LoRA regression: the Phase 2 engine must be unchanged
run_gpu_tests("s05_single_lora_regression",
              ["tests/gpu/test_cuda_engine.py", "tests/gpu/test_microbatch_diagnostics.py"], timeout=2400)
""")

code(r"""
# Cell 6 (stage 6): multi-LoRA engine tests (shared math on a synthetic model + real-Qwen engine behaviour)
run_gpu_tests("s06_multi_lora",
              ["tests/gpu/test_shared_math.py", "tests/gpu/test_shared_engine.py",
               "-k", "not garbage and not canary and not overflow and not worst_case and not oom"], timeout=2400)
""")

code(r"""
# Cell 7 (stage 7): same-GPU isolation (garbage neighbour, canary, neighbour gradients)
run_gpu_tests("s07_isolation",
              ["tests/gpu/test_shared_engine.py", "tests/gpu/test_shared_math.py",
               "-k", "garbage or canary or neighbour or non_finite"], timeout=2400)
""")

code(r"""
# Cell 8 (stage 8): loss / gradient diagnostics (shared pass vs per-job reference, Phase 2 equivalence)
run_gpu_tests("s08_loss_grad_diagnostics",
              ["tests/gpu/test_shared_math.py", "tests/gpu/test_shared_engine.py",
               "-k", "gradient or matches or normalization or reference"], timeout=2400)
""")

code(r"""
# Cell 9 (stage 9): overflow isolation, memory estimate vs measured peak, OOM recovery
run_gpu_tests("s09_overflow_memory",
              ["tests/gpu/test_shared_engine.py", "-k", "overflow or worst_case or oom"], timeout=2400)
""")

code(r"""
# Cell 10 (stage 10): dynamic scheduling with the real shared engine (HTTP, both GPUs, memory admission)
run_gpu_tests("s10_scheduler_gpu", ["tests/gpu/test_shared_scheduler_gpu.py"], timeout=2400)
""")

md(r"""
## Stage 11: HTTP smoke through `run.sh` with the conservative-shared profile
11a starts the service, 11b-1 defines the HTTP driver, 11b-2 runs a mixed workload, and 11c stops it.
Status polls and downloads always use the server-generated `job_id` from `POST /v1/jobs`. The client `job_id` is only a local key. Tokens stay in `/tmp`, never in `/kaggle/working`.
""")

code(r"""
# Cell 11a: start the service with run.sh (bounded: 300 s readiness budget)
SMOKE_PROFILE = "conservative-shared"
if service_up():
    log("a service is already running on :8000; reusing it")
else:
    svc_log = open(OUT / "service.log", "w")
    t_launch = time.time()
    env = dict(os.environ, SOUP_PROFILE=SMOKE_PROFILE, SOUP_SKIP_INSTALL="1")
    svc = subprocess.Popen(["bash", "run.sh"], cwd=SOL, stdout=svc_log, stderr=subprocess.STDOUT,
                           start_new_session=True, env=env)
    (PRIVATE / "service.pid").write_text(str(svc.pid))
    code_ = 0
    while time.time() - t_launch < 300:
        code_ = http("GET", "/v1/stats", timeout=5)[0]
        if code_ == 200 or svc.poll() is not None:
            break
        time.sleep(2)
    ready_s = time.time() - t_launch
    print(redact(open(OUT / "service.log").read()[-3000:]))
    assert code_ == 200, f"service not ready after {ready_s:.0f}s (exit={svc.poll()})"
    stats = http("GET", "/v1/stats")[1]
    assert stats.get("engine_mode") == "shared" and stats.get("profile") == SMOKE_PROFILE, stats
    log(f"READY after {ready_s:.1f}s (budget 300 s)")
    save_stage("s11_ready", {"ready_s": round(ready_s, 1), "profile": SMOKE_PROFILE, "stats": stats})
""")

code(r"""
# Cell 11b-1: HTTP job driver (pure function; also exercised by the CPU suite against the real app)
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
# Cell 11b-2: mixed workload over HTTP (batch first, fast arrivals, heterogeneous late arrivals; bounded: 1500 s)
import io, tarfile
assert service_up(), "start the service first (cell 11a)"
ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def smoke_job(i, tier, n, bs, r, targets, max_len, epochs=1):
    ex = [{"instruction": f"Smoke {i}: add {k} and {3 * i}.", "input": "", "output": f"{k} + {3 * i} = {k + 3 * i}."}
          for k in range(n)]
    return {"job_id": f"smoke{i}", "tier": tier, "lora": {"r": r, "alpha": 2 * r, "targets": targets},
            "train": {"lr": 2e-4, "epochs": epochs, "batch_size": bs, "max_len": max_len, "seed": 7 + i},
            "examples": ex}

plan = [(0.0, smoke_job(1, "batch", 64, 4, 16, ALL, 512, 2)), (0.0, smoke_job(2, "batch", 64, 8, 16, ALL, 512)),
        (0.0, smoke_job(3, "batch", 48, 2, 8, ["q_proj", "v_proj"], 256)),
        (3.0, smoke_job(4, "fast", 16, 4, 8, ["q_proj", "v_proj"], 256)),
        (4.0, smoke_job(5, "fast", 33, 16, 4, ["q_proj", "v_proj"], 128)),       # remainder step
        (6.0, smoke_job(6, "batch", 24, 8, 64, ALL, 1024)), (6.0, smoke_job(7, "batch", 20, 1, 32, ALL[:4], 512))]
STATS_BEFORE = http("GET", "/v1/stats")[1]   # counters are cumulative since service start: keep a baseline
t0 = time.time()
sub, status = drive_jobs_http(http, plan, timeout_s=1500, log=log)
wall = time.time() - t0
members = {}
for at, body in plan:
    key, s = body["job_id"], sub[body["job_id"]]
    st = status[key]
    n, bs, ep = len(body["examples"]), body["train"]["batch_size"], body["train"]["epochs"]
    assert st["status"] == "done", (key, st)
    assert st["done_steps"] == st["total_steps"] == math.ceil(n / bs) * ep, (key, st)
    assert st["loss"] is not None and math.isfinite(st["loss"]), (key, st)
    c, data = http("GET", f"/v1/jobs/{s['job_id']}/adapter", token=s["token"], raw=True, timeout=120)
    assert c == 200, (key, c)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        ms = tf.getmembers()
        members[key] = sorted(m.name for m in ms)
        assert members[key] == ["adapter_config.json", "adapter_model.safetensors"] and all(m.isreg() for m in ms)
# API contract probes: wrong token and unknown id give the same 404; the client id is not a server id.
first = sub["smoke1"]
assert http("GET", f"/v1/jobs/{first['job_id']}", token="0" * 32)[0] == 404
assert http("GET", "/v1/jobs/smoke1", token=first["token"])[0] == 404
STATS = http("GET", "/v1/stats")[1]
text = json.dumps(STATS)
assert all(s["token"] not in text for s in sub.values()), "stats leaked a token"
shared = STATS["engine_stats"].get("shared", {})
def delta(after, before, key):
    return {d: (s.get(key, 0) or 0) - ((before.get("engine_stats", {}).get("shared", {}).get(d, {}) or {}).get(key, 0) or 0)
            for d, s in after.items()}
save_stage("s11_http_smoke", {"wall_s": round(wall, 1), "status": status, "members": members,
                              "steps_total": sum(st["done_steps"] for st in status.values()),
                              "this_run": {k: delta(shared, STATS_BEFORE, k)
                                           for k in ("backward_passes", "multi_job_passes", "logical_steps", "exports")},
                              "cumulative_note": "shared/workers/scheduler below are cumulative since service start",
                              "shared": shared, "workers": STATS.get("workers_stats"), "scheduler": STATS.get("scheduler"),
                              "devices": STATS["engine_stats"].get("devices")})
assert sum(delta(shared, STATS_BEFORE, "multi_job_passes").values()) > 0, "no shared passes happened in this run"
print(json.dumps({"this_run": load_state()["s11_http_smoke"]["this_run"]}, indent=1))
""")

code(r"""
# Cell 11c: stop the service (also works after a kernel restart)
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

md(r"""
## Stage 12: controlled single-vs-shared comparison
The workloads are identical in every mode: two adapters, four adapters, heterogeneous, and dynamic admission.
Each mode runs over the same loaded and warmed runtimes, with an untimed shared warm-up first.
Wall time, passes, steps, supervised tokens/s, peak memory, OOM/overflow events, scheduler stats and per-job
validation loss (with the difference from single mode) are written to `comparison.json`.
""")

code(r"""
# Cell 12 (stage 12): comparison (results also persisted per workload in comparison.json)
cmp_file = OUT / "comparison.json"
res = run_gpu_tests("s12_comparison", ["tests/gpu/test_engine_comparison.py"], timeout=5400,
                    extra_env={"SOUP_COMPARE_OUT": str(cmp_file)})
if cmp_file.exists():
    CMP = json.loads(cmp_file.read_text())
    table = {w: {m: {k: v[k] for k in ("wall_s", "wall_ratio_vs_single", "supervised_tokens_per_s", "steps",
                                       "peak_reserved_gib")}
                 | {"max_abs_val_delta": max(abs(x) for x in v["val_loss_delta_vs_single"].values())}
                 for m, v in by.items()} for w, by in CMP.items()}
    save_stage("s12_comparison_table", {"table": table})
    print(json.dumps(table, indent=1))
""")

code(r"""
# Cell 13 (stage 13): full GPU regression (every test under tests/gpu)
run_gpu_tests("s13_full_gpu", ["tests/gpu"], timeout=7200,
              extra_env={"SOUP_COMPARE_OUT": str(OUT / "comparison_full_run.json")})
""")

code(r"""
# Cell 14 (stage 14): summary of every saved stage
st_ = load_state()
(OUT.parent / "phase3_phase4_validation.json").write_text(json.dumps(st_, indent=1, default=str))
gpu = {k: {"passed_stage": v.get("passed_stage"), "summary": v.get("summary"), "rc": v.get("returncode")}
       for k, v in st_.items() if k.startswith("s") and "returncode" in v}
print(json.dumps(gpu, indent=1))
for k in ("s11_http_smoke", "s12_comparison_table"):
    if k in st_:
        print(f"== {k} ==")
        print(json.dumps(st_[k], indent=1, default=str)[:3000])
missing = [s for s in ("s05_single_lora_regression", "s06_multi_lora", "s07_isolation", "s08_loss_grad_diagnostics",
                       "s09_overflow_memory", "s10_scheduler_gpu", "s11_http_smoke", "s12_comparison", "s13_full_gpu")
           if s not in st_]
failed = [k for k, v in gpu.items() if not v["passed_stage"]]
log("stages missing:", missing or "none", "| stages failed:", failed or "none")
log("commit:", st_.get("repo", {}).get("commit"))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).resolve().parent / "phase3_phase4_validation.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, len(cells), "cells")
