"""Controlled single-vs-shared comparison (Kaggle 2 x T4 only; measurement, not a benchmark claim).

The same deterministic workloads run through the full HTTP service, once per
engine configuration, over the two already-loaded and warmed runtimes (model
loading and warmup are excluded from every timing; one untimed shared warm-up
workload runs first). Assertions cover correctness only (every job done, exact
step counts, finite losses, valid exports, base unchanged). Performance numbers
are recorded, never asserted:

- wall time, per-job service time, sum of steps, supervised tokens per second;
- physical passes, mean jobs per pass, padding ratio, OOM/overflow events;
- peak reserved memory per GPU; scheduler and worker statistics;
- validation loss per job, and its difference to the single-engine run.

Results: printed (lines starting with ``[compare]``) and written as JSON to
``$SOUP_COMPARE_OUT`` (default: a pytest temporary directory).

Run alone:  python -m pytest tests/gpu/test_engine_comparison.py --run-gpu -v -s
"""

from __future__ import annotations

import io
import json
import math
import os
import tarfile
import time
from pathlib import Path

import pytest

from src.core.jobs import Example
from src.engine.gpu_engine import GpuTrainingEngine
from src.engine.shared_engine import SharedGpuEngine
from tests.gpu.test_shared_engine import eval_loss
from tests.gpu.test_shared_scheduler_gpu import LoadedRuntime
from tests.helpers import auth, client_for

pytestmark = pytest.mark.gpu

ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]

# (label, overrides): the configurations compared on identical workloads.
MODES = [
    ("single", {"profile": "stable", "engine_mode": "single"}),
    ("shared-2", {"profile": "conservative-shared", "engine_mode": "shared", "max_active_adapters": 2,
                  "fast_extra_slots": 1}),
    ("shared-4", {"profile": "experimental", "engine_mode": "shared", "max_active_adapters": 4,
                  "fast_extra_slots": 1}),
]


def rows(job: int, n: int, words: int, offset: int = 0) -> list[dict]:
    """Deterministic arithmetic-style rows; ``words`` controls the answer length."""
    out = []
    for k in range(offset, offset + n):
        a, b = (37 * k + 11 * job) % 997, (53 * k + 7 * job) % 991
        answer = " ".join(f"{a + i * b}" for i in range(words))
        out.append({"instruction": f"Task {job}: continue the sequence from {a} with step {b}.",
                    "input": "", "output": f"The sequence is {answer}."})
    return out


def job(i, tier, n, bs, r, targets, max_len, epochs=1, words=12, lr=2e-4) -> dict:
    return {
        "job_id": f"cmp{i}", "tier": tier,
        "lora": {"r": r, "alpha": 2 * r, "targets": targets},
        "train": {"lr": lr, "epochs": epochs, "batch_size": bs, "max_len": max_len, "seed": 1000 + i},
        "examples": rows(i, n, words),
        "_val": rows(i, 16, words, offset=10_000),
        "_at": 0.0,
    }


def workloads() -> dict[str, list[dict]]:
    dyn = [job(40 + i, "batch", 48, 4, 16, ALL, 512) for i in range(4)]
    for i, j in enumerate([job(50, "fast", 16, 4, 8, ["q_proj", "v_proj"], 256),
                           job(51, "fast", 16, 2, 8, ["q_proj", "v_proj"], 256)]):
        j["_at"] = 2.0 + i
        dyn.append(j)
    for i, j in enumerate([job(52, "batch", 32, 8, 32, ATTN, 512), job(53, "batch", 24, 2, 4, MLP, 256)]):
        j["_at"] = 4.0 + i
        dyn.append(j)
    return {
        "two_adapters": [job(10 + i, "batch", 64, 8, 16, ALL, 512) for i in range(2)],
        "four_adapters": [job(20 + i, "batch", 48, 4, 16, ALL, 512) for i in range(4)],
        "heterogeneous": [
            job(30, "batch", 32, 2, 4, ["q_proj", "v_proj"], 128, words=4),
            job(31, "batch", 48, 16, 64, ALL, 1024, words=60),
            job(32, "batch", 40, 4, 32, ATTN, 512, epochs=2),
            job(33, "fast", 16, 1, 8, MLP, 256),
        ],
        "dynamic_admission": dyn,
    }


def engine_for(cls, runtimes):
    return cls(lambda dev: LoadedRuntime(runtimes[dev]), expected_devices=2, device_count=lambda: 2)


def run_workload(runtimes, settings, cls, jobs: list[dict], out: Path, timeout: float = 1800) -> dict:
    import torch

    for d in runtimes:
        torch.cuda.reset_peak_memory_stats(d)
    with client_for(settings, engine_for(cls, runtimes)) as c:
        assert c.get("/v1/stats").status_code == 200
        t0 = time.time()
        sub, pending = {}, sorted(jobs, key=lambda j: j["_at"])
        status: dict[str, dict] = {}
        while (pending or len(status) < len(jobs)) and time.time() - t0 < timeout:
            while pending and time.time() - t0 >= pending[0]["_at"]:
                j = pending.pop(0)
                r = c.post("/v1/jobs", json={k: v for k, v in j.items() if not k.startswith("_")})
                assert r.status_code == 200, r.text
                sub[j["job_id"]] = {**r.json(), "t": time.time()}
            for jid, s in sub.items():
                if jid in status:
                    continue
                st = c.get(f"/v1/jobs/{jid}", headers=auth(s["token"])).json()
                if st["status"] in ("done", "failed"):
                    status[jid] = {**st, "service_s": round(time.time() - s["t"], 3)}
            time.sleep(0.05)
        wall = time.time() - t0
        assert len(status) == len(jobs), f"timeout after {timeout}s"
        stats = c.get("/v1/stats").json()
        for j in jobs:
            st = status[j["job_id"]]
            n, bs, ep = len(j["examples"]), j["train"]["batch_size"], j["train"]["epochs"]
            assert st["status"] == "done", st
            assert st["done_steps"] == st["total_steps"] == math.ceil(n / bs) * ep
            assert st["loss"] is not None and math.isfinite(st["loss"])
            r = c.get(f"/v1/jobs/{j['job_id']}/adapter", headers=auth(sub[j["job_id"]]["token"]))
            assert r.status_code == 200
            d = out / j["job_id"]
            d.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:") as tf:
                ms = tf.getmembers()
                assert sorted(m.name for m in ms) == ["adapter_config.json", "adapter_model.safetensors"]
                for m in ms:
                    (d / m.name).write_bytes(tf.extractfile(m).read())
    peak = {d: int(torch.cuda.max_memory_reserved(d)) for d in runtimes}
    return {"wall_s": round(wall, 3), "status": status, "stats": stats, "peak_reserved_bytes": peak}


def supervised_tokens(rt, jobs: list[dict]) -> int:
    total = 0
    for j in jobs:
        ex = [Example(e["instruction"], e["input"], e["output"]) for e in j["examples"]]
        total += sum(e.n_targets for e in rt.encoder.encode_all(ex, j["train"]["max_len"])) * j["train"]["epochs"]
    return total


def summarize(label: str, res: dict, tokens: int) -> dict:
    st = res["stats"]
    shared = st.get("engine_stats", {}).get("shared", {})
    keys = ("backward_passes", "multi_job_passes", "mean_jobs_per_pass", "padding_ratio", "logical_steps",
            "oom_events", "overflow_events", "fallback_events", "commit_failures")
    return {
        "mode": label,
        "wall_s": res["wall_s"],
        "supervised_tokens": tokens,
        "supervised_tokens_per_s": round(tokens / res["wall_s"], 1) if res["wall_s"] else None,
        "steps": sum(s["done_steps"] for s in res["status"].values()),
        "service_s": {k: v["service_s"] for k, v in sorted(res["status"].items())},
        "peak_reserved_gib": {d: round(b / 2**30, 3) for d, b in res["peak_reserved_bytes"].items()},
        "shared": {d: {k: s.get(k) for k in keys} for d, s in shared.items()},
        "workers": st.get("workers_stats"),
        "scheduler": st.get("scheduler"),
    }


def test_single_vs_shared_on_identical_workloads(runtimes, gpu_settings, tmp_path):
    out_file = Path(os.environ.get("SOUP_COMPARE_OUT", str(tmp_path / "comparison.json")))
    fps = {d: rt.base_fingerprint() for d, rt in runtimes.items()}
    rt0 = runtimes["cuda:0"]
    base = dict(worker_poll_interval_s=0.02)

    # Untimed shared warm-up (allocator, kernels for routed hooks) so no measured run pays it.
    warm = [job(90 + i, "batch", 8, 4, 8, ["q_proj", "v_proj"], 256) for i in range(4)]
    run_workload(runtimes, gpu_settings.with_overrides(data_dir=tmp_path / "warm", **base, **MODES[1][1]),
                 SharedGpuEngine, warm, tmp_path / "warm-out")

    results: dict[str, dict] = {}
    for wname, jobs in workloads().items():
        tokens = supervised_tokens(rt0, jobs)
        results[wname] = {}
        for label, overrides in MODES:
            cls = SharedGpuEngine if overrides["engine_mode"] == "shared" else GpuTrainingEngine
            adir = tmp_path / f"{wname}-{label}"
            settings = gpu_settings.with_overrides(data_dir=tmp_path / f"data-{wname}-{label}", **base, **overrides)
            res = run_workload(runtimes, settings, cls, jobs, adir)
            summary = summarize(label, res, tokens)
            summary["val_loss"] = {j["job_id"]: eval_loss(rt0, [Example(**e) for e in j["_val"]], adir / j["job_id"],
                                                          max_len=j["train"]["max_len"]) for j in jobs}
            results[wname][label] = summary
            print(f"\n[compare] {wname} {label}: " + json.dumps(
                {k: summary[k] for k in ("wall_s", "supervised_tokens_per_s", "steps", "peak_reserved_gib", "shared")}))
        ref = results[wname]["single"]["val_loss"]
        for label, summary in results[wname].items():
            summary["val_loss_delta_vs_single"] = {k: round(v - ref[k], 6) for k, v in summary["val_loss"].items()}
            summary["wall_ratio_vs_single"] = round(summary["wall_s"] / results[wname]["single"]["wall_s"], 4)
        print(f"[compare] {wname} wall ratio vs single: "
              + json.dumps({k: v["wall_ratio_vs_single"] for k, v in results[wname].items()})
              + " max |val delta|: "
              + json.dumps({k: max(abs(x) for x in v["val_loss_delta_vs_single"].values())
                            for k, v in results[wname].items()}))
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(results, indent=1, default=str))  # persisted after every workload

    for d, rt in runtimes.items():
        assert rt.host.is_clean and rt.base_fingerprint() == fps[d]
    # Quality guard only (the harness tolerates 0.01 mean / 0.1 max vs its reference):
    for wname, by_mode in results.items():
        for label, summary in by_mode.items():
            deltas = list(summary["val_loss_delta_vs_single"].values())
            assert max(abs(x) for x in deltas) < 0.1, (wname, label, deltas)
