"""Generates notebooks/phase2_smoke.ipynb.

    python notebooks/make_phase2_smoke.py

Edit the cells here, not in the .ipynb, so the notebook stays reviewable.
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
# Phase 2 validation: single-LoRA engine on Kaggle T4 x2

**Setup**
1. Kaggle settings: **Accelerator: GPU T4 x2**, **Internet: on**.
2. *Add input*: the competition **harness kit** dataset (`soup_ref.py`, `contest.json`).
3. In cell 1 set `REPO_URL` and `COMMIT`. For a private repo add a Kaggle secret `GITHUB_TOKEN`.
   The token is passed to git only through environment variables, never on a command line, and is redacted from any error text.

**Restartable by design**
- Every stage writes its results to `/kaggle/working/phase2/state.json` as soon as it finishes.
  After a kernel restart, run cell 1 and continue with the next stage.
- Cells 1–4 (config, GPUs, solution, dependencies + model cache) are prerequisites for everything else.
- **Rerun one GPU test only**: cells 1 → 3 → 4 → 5 (set `GPU_TEST_SELECT`). No service or smoke run is needed.
- Full smoke test: cells 6–12. Cell 13 summarizes whatever stages exist.
- The model cache is `HF_HOME=/tmp/hf-home` for the notebook, `run.sh`, the GPU tests and the harness evaluation alike.

Nothing in this notebook is a pre-filled result. Every number is measured by the run.
""")

code(r"""
# Cell 1: configuration and helpers (safe to rerun at any time)
import base64, glob, json, math, os, pathlib, re, shutil, signal, subprocess, sys, time, urllib.error, urllib.request

REPO_URL = "https://github.com/OWNER/soup-multi-lora.git"   # <- set
COMMIT = "SET_THE_COMMIT_SHA"                              # <- set (pinned commit)
LOCAL_SRC = None                                           # or "/kaggle/input/<dataset>/soup-multi-lora"

SOL = pathlib.Path("/kaggle/working/solution")
OUT = pathlib.Path("/kaggle/working/phase2"); OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT / "state.json"
PRIVATE = pathlib.Path("/tmp/phase2-private"); PRIVATE.mkdir(exist_ok=True)  # tokens: never in /kaggle/working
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
    return re.sub(r"(?i)(authorization:\s*\w+\s+)\S+", r"\1***", text)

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

def load_jobs() -> list:
    f = OUT / "jobs.json"
    assert f.exists(), "prepare the jobs first (cell 7)"
    return json.loads(f.read_text())

def run_gpu_tests(select: str, timeout: int = 1800) -> dict:
    # Run CUDA tests in a subprocess; the service must be stopped (GPU memory).
    if service_up():
        raise RuntimeError("service still running on :8000; stop it first (cell 10) so the tests get the GPUs")
    env = dict(os.environ, SOUP_MODEL_PATH=model_path(), HF_HUB_OFFLINE="1")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", select).strip("_")
    t0 = time.time()
    p = sh([sys.executable, "-m", "pytest", *select.split(), "--run-gpu", "-v", "-s", "-p", "no:cacheprovider"],
           timeout=timeout, cwd=SOL, env=env, check=False)
    text = p.stdout + "\n" + p.stderr
    (OUT / f"gpu_tests_{slug}.log").write_text(text)
    summary = next((l for l in reversed(p.stdout.splitlines()) if re.search(r"(passed|failed|error)", l)), "")
    diag = [l for l in p.stdout.splitlines() if l.startswith("[")]
    res = {"select": select, "returncode": p.returncode, "summary": summary.strip("= "),
           "seconds": round(time.time() - t0, 1), "measurements": diag}
    save_stage(f"gpu_tests:{select}", res)
    print(p.stdout[-6000:])
    return res

log("config ready; stages so far:", list(load_state()))
""")

code(r"""
# Cell 2: GPU check
import torch
smi = sh(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], timeout=60).stdout
print(smi)
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
log("torch", torch.__version__, "cuda", torch.version.cuda, "devices", names)
assert len(names) == 2 and all("T4" in n for n in names), f"need 2 x Tesla T4, got {names}"
save_stage("gpu", {"names": names, "torch": torch.__version__, "cuda": torch.version.cuda})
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
        # git reads extra config from the environment: nothing secret appears in argv or the remote URL.
        env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                   GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {basic}")
    sh(["git", "clone", "--quiet", REPO_URL, str(SOL)], timeout=300, env=env)
    sh(["git", "-C", str(SOL), "checkout", "--quiet", COMMIT], timeout=60, env=env)
    del env
log("solution:", head() or "(no git)", sorted(os.listdir(SOL)))
kit = sorted(glob.glob("/kaggle/input/**/soup_ref.py", recursive=True))
assert kit, "attach the harness kit dataset (soup_ref.py not found under /kaggle/input)"
save_stage("solution", {"commit": head(), "harness": str(pathlib.Path(kit[0]).parent)})
""")

code(r"""
# Cell 4: dependencies (harness + solution pins, as run.sh) and the model cache
t0 = time.time()
log("pip: harness dependencies"); sh([sys.executable, "-m", "pip", "install", "-q", "soup-cli[train]==0.78.0"], timeout=900)
log("pip: solution pins");        sh([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt",
                                      "-r", "requirements-gpu.txt", "-r", "requirements-dev.txt"], timeout=900, cwd=SOL)
sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], timeout=300, check=False)
log("model download into", os.environ["HF_HOME"])
mp = sh([sys.executable, "-c", "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-0.6B'))"],
        timeout=600).stdout.strip().splitlines()[-1]
keep = ("torch", "transformers", "peft", "trl", "accelerate", "safetensors", "tokenizers", "huggingface", "soup-cli",
        "fastapi", "uvicorn", "pydantic", "pytest")
freeze = [l for l in sh([sys.executable, "-m", "pip", "freeze"], timeout=120).stdout.splitlines() if l.lower().startswith(keep)]
save_stage("deps", {"model_path": mp, "packages": freeze, "seconds": round(time.time() - t0, 1)})
print("\n".join(freeze))
""")

md(r"""
## Rerun selected GPU tests (independent of the smoke test)
Prerequisites: cells 1, 3 and 4. The default selection is the microbatch diagnostic that replaced the failed test.
Use `"tests/gpu"` for the whole GPU suite.
""")

code(r"""
# Cell 5: targeted GPU test rerun
GPU_TEST_SELECT = "tests/gpu/test_microbatch_diagnostics.py"
res = run_gpu_tests(GPU_TEST_SELECT, timeout=1800)
log(res["summary"], f"rc={res['returncode']}", f"{res['seconds']}s")
""")

md("## Full smoke test")

code(r"""
# Cell 6: start the service with run.sh (bounded: 300 s readiness budget)
if service_up():
    log("a service is already running on :8000; reusing it")
else:
    svc_log = open(OUT / "solution.log", "w")
    t_launch = time.time()
    svc = subprocess.Popen(["bash", "run.sh"], cwd=SOL, stdout=svc_log, stderr=subprocess.STDOUT,
                           start_new_session=True, env=dict(os.environ))
    (PRIVATE / "service.pid").write_text(str(svc.pid))
    code_ = 0
    while time.time() - t_launch < 300:
        code_ = http("GET", "/v1/stats", timeout=5)[0]
        if code_ == 200 or svc.poll() is not None:
            break
        time.sleep(2)
    ready_s = time.time() - t_launch
    print(redact(open(OUT / "solution.log").read()[-3000:]))
    assert code_ == 200, f"service not ready after {ready_s:.0f}s (exit={svc.poll()})"
    log(f"READY after {ready_s:.1f}s (budget 300 s)")
    save_stage("ready", {"ready_s": round(ready_s, 1), "stats": http("GET", "/v1/stats")[1]})
""")

code(r"""
# Cell 7: jobs from Dolly via the harness generator helpers (cached in jobs.json)
JOBS_FILE = OUT / "jobs.json"
if JOBS_FILE.exists():
    JOBS = json.loads(JOBS_FILE.read_text()); log(f"loaded {len(JOBS)} jobs from {JOBS_FILE}")
else:
    HARNESS = load_state()["solution"]["harness"]
    sys.path.insert(0, HARNESS)
    import random
    import soup_ref as S
    log("tokenizer + Soup label fitter"); fit = S.Fitter(model_path())
    log("loading databricks-dolly-15k (cached under HF_HOME)"); t0 = time.time(); by_cat = S.load_dolly()
    log(f"dolly loaded in {time.time() - t0:.1f}s: {sum(map(len, by_cat.values()))} rows, {len(by_cat)} categories")
    rng = random.Random(2026); cats = sorted(by_cat)

    def build(jid, tier, n, r, targets, bs, max_len, epochs, lr, seed):
        for attempt in range(20):
            cat = rng.choice(cats)
            rows = [x for x in rng.sample(by_cat[cat], min(len(by_cat[cat]), 3 * (n + 32))) if fit.ok(x, max_len)]
            if len(rows) >= n + 32:
                break
        log(f"  {jid}: category={cat} usable={len(rows)} (attempt {attempt + 1})")
        return {"job_id": jid, "tier": tier, "lora": {"r": r, "alpha": 2 * r, "targets": targets},
                "train": {"lr": lr, "epochs": epochs, "batch_size": bs, "max_len": max_len, "seed": seed},
                "examples": rows[:n], "val": rows[n:n + 32], "category": cat}

    JOBS = [build("p2-a", "fast", 64, 16, S.ALL, 8, 256, 1, 2e-4, 11),
            build("p2-b", "batch", 40, 8, ["q_proj", "v_proj"], 2, 256, 1, 1e-4, 22),
            build("p2-c", "batch", 48, 32, S.ATTN, 4, 512, 2, 2e-4, 33),
            build("p2-d", "fast", 33, 4, ["q_proj", "v_proj"], 16, 128, 1, 1e-4, 44)]  # remainder step
    JOBS_FILE.write_text(json.dumps(JOBS))
for j in JOBS:
    print(j["job_id"], j["tier"], len(j["examples"]), j["lora"]["r"], j["train"])
save_stage("jobs_prepared", {"jobs": {j["job_id"]: {"n": len(j["examples"]), "category": j["category"],
                                                    "lora": j["lora"], "train": j["train"]} for j in JOBS}})
""")

code(r"""
# Cell 8: submit all jobs at once and poll (bounded: 1200 s)
JOBS = load_jobs()
assert service_up(), "start the service first (cell 6)"
SUB_FILE = PRIVATE / "submissions.json"  # holds tokens: kept outside /kaggle/working
sub = json.loads(SUB_FILE.read_text()) if SUB_FILE.exists() else {}
for j in JOBS:
    if j["job_id"] in sub:
        continue
    body = {k: j[k] for k in ("job_id", "tier", "lora", "train", "examples")}
    c, r = http("POST", "/v1/jobs", body, timeout=60)
    assert c == 200, (c, r)
    sub[j["job_id"]] = {**r, "t_submit": time.time()}
    assert http("GET", f"/v1/jobs/{r['job_id']}/adapter", token=r["token"], raw=True)[0] in (409, 200)
SUB_FILE.write_text(json.dumps(sub))
assert http("GET", f"/v1/jobs/{sub['p2-a']['job_id']}", token="0" * 32)[0] == 404

status, t_poll, last_print = {}, time.time(), 0.0
while time.time() - t_poll < 1200 and len(status) < len(sub):
    for k, s in sub.items():
        if k in status:
            continue
        c, st = http("GET", f"/v1/jobs/{s['job_id']}", token=s["token"])
        if c == 200 and st["status"] in ("done", "failed"):
            status[k] = {**st, "t_service_s": time.time() - s["t_submit"]}
            log(f"{k}: {st['status']} {st['done_steps']}/{st['total_steps']} loss={st['loss']}")
    if time.time() - last_print > 10:
        log(f"{len(status)}/{len(sub)} finished"); last_print = time.time()
    time.sleep(0.25)
STATS = http("GET", "/v1/stats")[1]
save_stage("jobs_done", {"status": status, "engine_devices": STATS["engine_stats"]["devices"]})
for j in JOBS:
    st = status[j["job_id"]]
    n, bs, ep = len(j["examples"]), j["train"]["batch_size"], j["train"]["epochs"]
    assert st["status"] == "done", st
    assert st["total_steps"] == st["done_steps"] == math.ceil(n / bs) * ep
    assert st["loss"] is not None and math.isfinite(st["loss"])
assert all(d["jobs_trained"] > 0 for d in STATS["engine_stats"]["devices"].values()), "both GPUs must train"
print(json.dumps(STATS["engine_stats"]["devices"], indent=1))
""")

code(r"""
# Cell 9: download adapters and validate the exact tar members
JOBS = load_jobs()
import io, tarfile
ADIR = OUT / "adapters"
sub = json.loads((PRIVATE / "submissions.json").read_text())
members = {}
for j in JOBS:
    s = sub[j["job_id"]]
    c, data = http("GET", f"/v1/jobs/{s['job_id']}/adapter", token=s["token"], raw=True, timeout=120)
    assert c == 200, c
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        ms = tf.getmembers()
        names_ = sorted(m.name for m in ms)
        assert names_ == ["adapter_config.json", "adapter_model.safetensors"] and all(m.isreg() for m in ms), names_
        d = ADIR / j["job_id"]; d.mkdir(parents=True, exist_ok=True)
        for m in ms:
            (d / m.name).write_bytes(tf.extractfile(m).read())
    members[j["job_id"]] = names_
save_stage("adapters", {"members": members})
""")

code(r"""
# Cell 10: stop the service (also works after a kernel restart)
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
# Cell 11: reference `soup train` runs + harness PEFT evaluation (each part persisted)
JOBS = load_jobs()
import multiprocessing as mp_, threading
HARNESS = load_state()["solution"]["harness"]
sys.path.insert(0, HARNESS)
import soup_ref as S
assert not service_up(), "stop the service first (cell 10)"
ADIR = OUT / "adapters"
REF_IDS = ["p2-a", "p2-c"]
st_ = load_state()
ref_res = st_.get("reference_runs", {}).get("runs", {})
todo = [j for j in JOBS if j["job_id"] in REF_IDS and not ref_res.get(j["job_id"], {}).get("ok")]
if todo:
    soup_bin = os.path.join(os.path.dirname(sys.executable), "soup")
    soup_bin = soup_bin if os.path.exists(soup_bin) else "soup"
    def ref_worker(job, gpu):
        r = S.run_one(job, gpu, str(OUT / "ref-runs"), model_path(), soup_bin)
        ref_res[job["job_id"]] = {k: v for k, v in r.items() if k != "tail"} | ({"tail": redact(r["tail"][-800:])} if "tail" in r else {})
    ts = [threading.Thread(target=ref_worker, args=(j, g)) for g, j in enumerate(todo)]
    [t.start() for t in ts]; [t.join(timeout=1800) for t in ts]
    save_stage("reference_runs", {"runs": ref_res})
items = [{"key": f"ours:{j['job_id']}", "dir": str(ADIR / j["job_id"]), "val": j["val"],
          "max_len": j["train"]["max_len"], "with_base": True} for j in JOBS]
items += [{"key": f"ref:{k}", "dir": v["dir"], "val": next(j["val"] for j in JOBS if j["job_id"] == k),
           "max_len": next(j["train"]["max_len"] for j in JOBS if j["job_id"] == k)} for k, v in ref_res.items() if v.get("ok")]
ctx = mp_.get_context("spawn"); ps = []
for g in range(2):
    p = ctx.Process(target=S.eval_worker, args=(g, items[g::2], model_path(), str(OUT / f"eval{g}.json")))
    p.start(); ps.append(p)
for p in ps:
    p.join(timeout=1800)
EV = {}
for g in range(2):
    if (OUT / f"eval{g}.json").exists():
        EV.update(json.load(open(OUT / f"eval{g}.json")))
COMPARE = {k: {"ours": EV.get(f"ours:{k}", {}).get("loss"), "ref": EV.get(f"ref:{k}", {}).get("loss")} for k in REF_IDS}
for v in COMPARE.values():
    v["delta"] = None if None in (v["ours"], v["ref"]) else v["ours"] - v["ref"]
save_stage("evaluation", {"eval": EV, "reference_compare": COMPARE})
for j in JOBS:
    e = EV[f"ours:{j['job_id']}"]
    assert "loss" in e and math.isfinite(e["loss"]) and e["loss"] < e["base_loss"], e
print(json.dumps(COMPARE, indent=1))
""")

code(r"""
# Cell 12: full GPU integration suite (service must be stopped)
res = run_gpu_tests("tests/gpu", timeout=2400)
log(res["summary"], f"rc={res['returncode']}")
""")

code(r"""
# Cell 13: summary of every saved stage
st_ = load_state()
(OUT.parent / "phase2_smoke.json").write_text(json.dumps(st_, indent=1, default=str))
for k, v in st_.items():
    print(f"== {k} ==")
    print(json.dumps(v, indent=1, default=str)[:1500])
gpu_runs = {k: v["returncode"] for k, v in st_.items() if k.startswith("gpu_tests:")}
log("GPU test return codes:", gpu_runs)
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
out = Path(__file__).resolve().parent / "phase2_smoke.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out, len(cells), "cells")
