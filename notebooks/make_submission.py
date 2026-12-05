"""Generates the competition submission notebook (brief section 5.1).

    python notebooks/make_submission.py --commit <40-hex SHA> --profile <production profile>
        [--repo https://github.com/<owner>/soup-multi-lora.git] [--out notebooks/submission.ipynb]

Edit the cells here, not in the .ipynb. The notebook runs top to bottom with no manual step
("Save Version" -> "Save & Run All"), on Kaggle GPU T4 x2 with Internet on and the official
harness kit attached as input:

1. selects the interpreter whose torch has CUDA and sees both GPUs (fails with the reason if none);
2. checks both T4s and free space;
3. clones the solution into /kaggle/working/solution at the pinned commit (clean checkout);
4. installs the kit's dependency (README) and the solution's pins, removes torchao, warms the model cache;
5. verifies every kit file against its SHA-256 (the kit is never modified);
6. checks, offline, that the checkout's *production default* (no SOUP_* variable at all, exactly
   what the organizers' clean machine gets) is ``--profile``;
7. runs ``bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`` unchanged, detached,
   at most once: a live run is re-attached to, never restarted, renamed or deleted;
8. records score, gates, quality, isolation, versions and the commit next to the kit's own outputs.

The kit's results folder (/kaggle/working/stand-out) stays in the notebook output, as the brief
requires. Nothing in the notebook is a pre-filled result.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from nb_common import COMMIT_BLOCK, PY_BLOCK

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


def build(repo: str, commit: str, profile: str) -> dict:
    cells: list[dict] = []

    def md(s: str) -> None:
        cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})

    def code(s: str) -> None:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": s.strip("\n").splitlines(True)})

    md(rf"""
# Soup Backend: multi-LoRA training service, official harness run

**How to run:** Accelerator **GPU T4 x2**, Internet **on**, input: the official harness kit dataset
(`alymbekait/soup-harness-kit`). Then **Save Version -> Save & Run All**. No cell needs editing.

- Solution: `{repo}` at commit `{commit}`, built in `/kaggle/working/solution`.
- Production profile: `{profile}` is the code default of that commit. The notebook sets **no** `SOUP_*`
  variable, so the run uses exactly what `bash run.sh` does on a clean machine.
- Harness: `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`, the kit's own script, unchanged.
  The results folder stays in the notebook output (`stand-out/score.md`, `stand-out/drive/score.json`,
  `stand-out/drive/quality.json`, `stand-out/iso/isolation.json`, logs).
- Safe to rerun interactively: a run that is still alive is re-attached to (never started twice, renamed or deleted),
  and a finished run is not repeated.
""")

    code(r"""
# Cell 1: configuration and helpers
import fcntl, glob, hashlib, json, os, pathlib, re, shutil, signal, subprocess, sys, threading, time
import urllib.error, urllib.request

REPO_URL = "__REPO__"
COMMIT = "__COMMIT__"
EXPECTED_PROFILE = "__PROFILE__"
KIT_SHA256 = __KIT_SHA__
SOL = pathlib.Path("/kaggle/working/solution")
STAND_OUT = pathlib.Path("/kaggle/working/stand-out")          # brief 5.1: the results folder
OUT = pathlib.Path("/kaggle/working/submission"); OUT.mkdir(parents=True, exist_ok=True)
STATE = OUT / "state.json"
PRIVATE = pathlib.Path("/tmp/submission-private"); PRIVATE.mkdir(exist_ok=True)
LOCK = PRIVATE / "harness.lock.json"       # pid/pgid of the one detached run_stand.sh
MIN_FREE_GB_WORKING = 12.0                 # one run keeps ~8-10 GB of fp32 adapters in stand-out
os.environ["HF_HOME"] = "/tmp/hf-home"     # one model cache for the service and the kit's evaluation
URL = "http://127.0.0.1:8000"
_SECRETS: list = []
leaked = sorted(k for k in os.environ if k.startswith("SOUP_"))
assert not leaked, f"SOUP_* variables in the kernel environment would change the solution: {leaked}"

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def redact(text: str) -> str:
    for s_ in _SECRETS:
        if s_:
            text = text.replace(s_, "***")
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

def free_gb(path) -> float:
    return shutil.disk_usage(path).free / 2**30
""".replace("__REPO__", repo).replace("__COMMIT__", commit).replace("__PROFILE__", profile)
         .replace("__KIT_SHA__", json.dumps(KIT_SHA256, indent=1))
         + PY_BLOCK + COMMIT_BLOCK + r"""
COMMIT = normalize_commit(COMMIT)
log("config ready; stages so far:", list(load_state()))
""")

    code(r"""
# Cell 2: hardware, tools and space (this kernel never imports torch)
smi = sh(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"],
         timeout=60).stdout
print(smi)
rows = [l for l in smi.splitlines()[1:] if l.strip()]
assert len(rows) == 2 and all("T4" in l for l in rows), "need Accelerator 'GPU T4 x2'"
for tool in ("bash", "curl", "setsid", "git", "pgrep"):
    assert shutil.which(tool), f"{tool} missing (run_stand.sh needs it)"
space = {p: round(free_gb(p), 2) for p in ("/kaggle/working", "/tmp")}
log("free GB:", space)
save_stage("env", {"nvidia_smi": smi, "kernel_python": sys.version.split()[0], "python": PY, "free_gb": space})
""")

    code(r"""
# Cell 3: the solution at the pinned commit, in /kaggle/working/solution (clean checkout)
def head():
    p = sh(["git", "-C", str(SOL), "rev-parse", "HEAD"], timeout=30, check=False)
    return p.stdout.strip() if p.returncode == 0 else None

if SOL.exists() and commit_matches(head(), COMMIT):
    log("solution already at", head())
else:
    if SOL.exists():
        shutil.rmtree(SOL)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    sh(["git", "clone", "--quiet", REPO_URL, str(SOL)], timeout=600, env=env)
    sh(["git", "-C", str(SOL), "checkout", "--quiet", COMMIT], timeout=120, env=env)
assert commit_matches(head(), COMMIT), f"checked out {head()}, expected {COMMIT}"
assert (SOL / "run.sh").is_file(), "run.sh missing: wrong commit?"
dirty = sh(["git", "-C", str(SOL), "status", "--porcelain"], timeout=30).stdout.strip()
assert not dirty, f"solution checkout is not clean: {dirty[:500]}"
save_stage("repo", {"repo": REPO_URL, "commit": head()})
""")

    code(r"""
# Cell 4: dependencies (kit README + the solution's pins; run.sh installs the same pins again) and the model cache
t0 = time.time()
log("pip: harness dependency (kit README)")
sh([PY, "-m", "pip", "install", "-q", "soup-cli[train]==0.78.0"], timeout=1200)
log("pip: solution pins")
sh([PY, "-m", "pip", "install", "-q", "-r", "requirements.txt", "-r", "requirements-gpu.txt"], timeout=1200, cwd=SOL)
sh([PY, "-m", "pip", "uninstall", "-y", "-q", "torchao"], timeout=300, check=False)  # kit README
log("model download into", os.environ["HF_HOME"])
model_path = sh([PY, "-c", "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-0.6B'))"],
                timeout=1200).stdout.strip().splitlines()[-1]
keep = ("torch", "transformers", "peft", "trl", "accelerate", "safetensors", "tokenizers", "huggingface", "soup-cli",
        "fastapi", "uvicorn", "pydantic", "datasets")
freeze = [l for l in sh([PY, "-m", "pip", "freeze"], timeout=120).stdout.splitlines() if l.lower().startswith(keep)]
probe = sh([PY, "-c", "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"],
           timeout=300).stdout.strip()
assert probe.split()[-1] == "2", f"torch after install: {probe}"
verify_path_python(required=True)  # run_stand.sh calls plain `python`
save_stage("deps", {"packages": freeze, "torch_cuda_devices": probe, "model_path": model_path,
                    "seconds": round(time.time() - t0, 1)})
print("\n".join(freeze), "\n", probe)
""")

    code(r"""
# Cell 5: the official kit (read-only input, verified, never modified) and the run's time bound
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_kit(d):
    got = {n: sha256(d / n) for n in KIT_SHA256 if (d / n).exists()}
    return got, sorted(set(KIT_SHA256) - set(got)), sorted(n for n in got if got[n] != KIT_SHA256[n])

found = sorted(glob.glob("/kaggle/input/**/run_stand.sh", recursive=True))
assert found, "attach the official harness kit dataset as input (run_stand.sh not found under /kaggle/input)"
KIT = None
for f in found:
    got, missing, bad = verify_kit(pathlib.Path(f).parent)
    if not missing and not bad:
        KIT = pathlib.Path(f).parent
        break
assert KIT, f"no attached copy of the kit matches the official SHA-256 values: {found}"
contest = json.loads((KIT / "contest.json").read_text())
ref = json.loads((KIT / "reference.json").read_text())
TO = contest["timeouts"]
scen = sum(TO["scenario_x_reference_makespan"] * m["makespan_s"] + TO["scenario_extra_s"] for m in ref["metrics"].values())
HARNESS_TIMEOUT_S = int(contest["service"]["ready_timeout_s"] + scen + 2 * TO["isolation_round_s"] + 3600)
save_stage("kit", {"dir": str(KIT), "sha256": got, "contest_version": contest.get("version"),
                   "reference_seed": ref["seed"], "timeout_s": HARNESS_TIMEOUT_S})
log(f"kit OK at {KIT}; open seed {ref['seed']}; upper bound {HARNESS_TIMEOUT_S} s (README: ~40 min)")
""")

    code(r"""
# Cell 6: the production default of the checkout (no SOUP_* variable, as on the organizers' clean machine)
env = {k: v for k, v in os.environ.items() if not k.startswith("SOUP_")}
lines = sh([PY, "-c", "import json; from src.core.config import Settings; s = Settings.from_env(); "
                      "print(s.data_dir); print(json.dumps(s.public_config()))"],
           timeout=120, cwd=SOL, env=env).stdout.strip().splitlines()
data_dir, cfg = pathlib.Path(lines[-2]), json.loads(lines[-1])
assert cfg["profile"] == EXPECTED_PROFILE, f"production default is {cfg['profile']!r}, expected {EXPECTED_PROFILE!r}"
assert not str(data_dir.resolve()).startswith("/kaggle/working"), f"service data dir {data_dir} is on /kaggle/working"
assert "SOUP_PROFILE" not in (SOL / "run.sh").read_text(), "run.sh must not override the production profile"
save_stage("config", {"effective": cfg, "data_dir": str(data_dir)})
log("production config:", {k: cfg.get(k) for k in ("profile", "engine_mode", "share_policy", "max_active_adapters",
                                                   "answer_only_logits", "batch_order", "async_export")})
""")

    md(r"""
## Cell 7: the official harness run (once)
`bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`, detached in its own session, so an
interrupted cell or a kernel restart does not stop it. Rerunning this cell:
- re-attaches if the run is alive (the lock records its pid; any other live `run_stand.sh` is also detected);
- does nothing if `stand-out` already holds a finished run;
- starts a new run only if no run is alive. A dead, unfinished `stand-out` is first summarized into
  `submission/attempts/` and then removed, which frees its space.
""")

    code(r"""
# Cell 7: run (or re-attach to) the official harness
def _pid_alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True

def _cmdline(pid) -> str:
    try:
        return pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""

def live_runs() -> list:
    # Every alive run_stand.sh process (by command line), plus the locked pid if it is still that script.
    p = sh(["pgrep", "-f", "run_stand.sh"], timeout=30, check=False)
    pids = {int(x) for x in p.stdout.split()} - {os.getpid()}
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else None
    if lock and _pid_alive(lock["pid"]) and "run_stand.sh" in _cmdline(lock["pid"]):
        pids.add(lock["pid"])
    return sorted(pid for pid in pids if "run_stand.sh" in _cmdline(pid))

def finished() -> bool:
    return (STAND_OUT / "drive" / "score.json").is_file() and (STAND_OUT / "score.md").is_file() \
        and (STAND_OUT / "score.md").stat().st_size > 0

def archive_dead_attempt() -> None:
    # Only for a stand-out with no live run_stand.sh (checked twice): keep its small files, then remove it.
    assert not live_runs(), "refusing: a run is alive"
    dest = OUT / "attempts" / time.strftime("%Y%m%d-%H%M%S")
    for f in STAND_OUT.rglob("*"):
        if f.is_file() and not f.is_symlink() and f.suffix not in (".safetensors", ".tar", ".bin") \
                and f.stat().st_size <= 20 * 2**20:
            t = dest / f.relative_to(STAND_OUT); t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, t)
    time.sleep(2)
    assert not live_runs(), "refusing: a run appeared"
    shutil.rmtree(STAND_OUT)
    save_stage("dead_attempt", {"archived_to": str(dest)})

def stop_group(pgid) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        time.sleep(5)

class StatsWatcher(threading.Thread):
    # Reads GET /v1/stats once the service is up: the live profile must be the expected production default.
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev, self.config, self.last = threading.Event(), None, None
    def run(self):
        while not self.stop_ev.wait(30):
            code_, body = http_get("/v1/stats", timeout=5)
            if code_ == 200 and isinstance(body, dict):
                if self.config is None:
                    self.config = body.get("config") or {}
                    log("[watcher] live profile:", self.config.get("profile"))
                self.last = {k: body.get(k) for k in ("jobs_total", "jobs_by_status", "optimizer_steps_done")}

def monitor(pid, t0, own_proc=None) -> dict:
    watcher = StatsWatcher(); watcher.start()
    console = OUT / "run_stand.console.log"
    last_print, aborted = 0.0, None
    try:
        while (own_proc.poll() is None) if own_proc else _pid_alive(pid):
            if watcher.config and watcher.config.get("profile") != EXPECTED_PROFILE:
                aborted = f"live profile {watcher.config.get('profile')!r} != {EXPECTED_PROFILE!r}"
            elif time.time() - t0 > HARNESS_TIMEOUT_S:
                aborted = "timeout"
            if aborted:
                log("ABORTING:", aborted); stop_group(pid)
                for upid in sh(["pgrep", "-f", "uvicorn src.main:app"], timeout=30, check=False).stdout.split():
                    try:
                        os.killpg(os.getpgid(int(upid)), signal.SIGTERM)  # the kit starts it with setsid
                    except ProcessLookupError:
                        pass
                break
            if time.time() - last_print > 120:
                tail = console.read_text(errors="replace")[-800:] if console.exists() else ""
                log(f"running {time.time() - t0:.0f}s | free GB /kaggle/working {free_gb('/kaggle/working'):.1f} "
                    f"| jobs {watcher.last}\n" + redact(tail))
                last_print = time.time()
            time.sleep(10)
    except KeyboardInterrupt:
        log("interrupted: the harness keeps running detached; rerun this cell to re-attach")
        raise
    finally:
        watcher.stop_ev.set()
    rc = own_proc.wait() if own_proc else None
    return {"returncode": rc, "aborted": aborted, "seconds": round(time.time() - t0, 1),
            "live_config": watcher.config}

prev = load_state().get("harness")
alive = live_runs()
if alive:
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    pid = lock.get("pid") if lock.get("pid") in alive else alive[0]
    t0 = lock.get("t0", time.time())
    log(f"re-attaching to the running harness (pid {pid}); nothing is started, renamed or deleted")
    res = monitor(pid, t0)
elif finished() and prev and prev.get("complete"):
    log("stand-out already holds a finished run; not repeating it")
    res = None
else:
    if STAND_OUT.exists():
        if finished():
            log("stand-out holds a finished run that was not recorded; recording it without rerunning")
            res = {"returncode": None, "aborted": None, "seconds": None, "live_config": None, "reattached": True}
        else:
            log("stand-out holds a dead, unfinished attempt: archiving its logs and removing it")
            archive_dead_attempt()
    if not STAND_OUT.exists():
        assert free_gb("/kaggle/working") >= MIN_FREE_GB_WORKING, \
            f"only {free_gb('/kaggle/working'):.1f} GB free on /kaggle/working (need {MIN_FREE_GB_WORKING})"
        assert not service_up(), "something already answers on :8000"
        env = {k: v for k, v in os.environ.items() if not k.startswith("SOUP_")}  # production defaults only
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            env.pop(k, None)  # run.sh switches to offline mode itself after the download
        env["PYTHON"] = PY
        with open(PRIVATE / "launch.guard", "w") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one launcher at a time
            assert not live_runs(), "a run appeared; rerun this cell to re-attach"
            t0 = time.time()
            console = open(OUT / "run_stand.console.log", "w")
            proc = subprocess.Popen(["bash", str(KIT / "run_stand.sh"), str(SOL), str(STAND_OUT)],
                                    stdout=console, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            tmp = LOCK.with_suffix(".tmp"); tmp.write_text(json.dumps({"pid": proc.pid, "t0": t0, "commit": COMMIT}))
            os.replace(tmp, LOCK)
        log(f"harness started (pid {proc.pid}): bash run_stand.sh {SOL} {STAND_OUT}")
        res = monitor(proc.pid, t0, own_proc=proc)

if res is not None:
    for _ in range(60):  # run_stand.sh stops the service itself; wait for the GPUs to be released
        if not service_up() and not gpu_apps():
            break
        time.sleep(3)
    complete = finished() and not res.get("aborted") and res.get("returncode") in (0, None)
    save_stage("harness", {**res, "complete": complete, "commit": COMMIT, "profile": EXPECTED_PROFILE,
                           "kit_unchanged": not any(verify_kit(KIT)[1:]), "gpu_apps_after": gpu_apps()})
    LOCK.unlink(missing_ok=True)
print((STAND_OUT / "score.md").read_text() if (STAND_OUT / "score.md").exists() else "no score.md yet")
""")

    code(r"""
# Cell 8: summary (copied from the kit's own output files; nothing is computed or edited here)
import zipfile

def jload(rel):
    p = STAND_OUT / rel
    return json.loads(p.read_text()) if p.exists() else None

score, quality, iso, drive = (jload("drive/score.json"), jload("drive/quality.json"), jload("iso/isolation.json"),
                              jload("drive/drive.json"))
st = load_state()
summary = {
    "commit": st.get("repo", {}).get("commit"), "repo": REPO_URL, "production_profile": EXPECTED_PROFILE,
    "harness": st.get("harness"), "packages": st.get("deps", {}).get("packages"),
    "score": (score or {}).get("score"), "passed": (score or {}).get("passed"), "gates": (score or {}).get("gates"),
    "ratios": (score or {}).get("ratios"), "tiebreak_fast_p95": (score or {}).get("tiebreak_fast_p95"),
    "quality_pass": (quality or {}).get("pass"), "isolation_pass": (iso or {}).get("pass"),
    "api_checks": (drive or {}).get("api_checks"),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
# A small copy of the text results (no adapters) for download; stand-out itself stays complete.
with zipfile.ZipFile(OUT / "stand-out-text.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(STAND_OUT.rglob("*")) if STAND_OUT.exists() else []:
        if f.is_file() and f.suffix in (".json", ".md", ".txt", ".log") and f.stat().st_size <= 50 * 2**20:
            z.write(f, f.relative_to(STAND_OUT.parent))
    z.write(OUT / "summary.json", "submission/summary.json")
    z.write(STATE, "submission/state.json")
print(json.dumps({k: summary[k] for k in ("commit", "production_profile", "score", "passed", "gates", "ratios",
                                          "tiebreak_fast_p95", "quality_pass", "isolation_pass")}, indent=1, default=str))
du = sh(["du", "-sh", str(STAND_OUT)], timeout=300, check=False).stdout.strip()
log("results folder:", du, "| summary:", OUT / "summary.json")
""")

    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    return nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--repo", default="https://github.com/rauantuken06/soup-multi-lora.git")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    commit = a.commit.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit("--commit must be a full 40-character SHA")
    out = Path(a.out) if a.out else Path(__file__).resolve().parent / f"submission_{a.profile}.ipynb"
    out.write_text(json.dumps(build(a.repo, commit, a.profile), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
