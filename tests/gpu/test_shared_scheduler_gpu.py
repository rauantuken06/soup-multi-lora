"""Dynamic scheduling with the real shared engine (Kaggle 2 x T4 only).

Full HTTP lifecycle through ``create_app`` with ``SharedGpuEngine`` over the two
already-loaded runtimes (no second model load): continuous admission, fast jobs
arriving during batch work, two-GPU balancing, memory-pressure admission,
independent completion and export, and proof that passes were really shared.

Run alone:  python -m pytest tests/gpu/test_shared_scheduler_gpu.py --run-gpu -v -s
"""

from __future__ import annotations

import io
import json
import tarfile
import time

import pytest

from src.engine.shared_engine import SharedGpuEngine
from tests.helpers import client_for
from tests.http_driver import Submitted, download_adapter, get_status

pytestmark = pytest.mark.gpu


class LoadedRuntime:
    """Wraps an already-loaded TorchDeviceRuntime; session settings may be overridden."""

    def __init__(self, rt, **overrides) -> None:
        self.rt = rt
        self.overrides = overrides

    def load(self) -> None:  # the session fixture loaded the model already
        pass

    def warmup(self) -> None:
        pass

    def close(self) -> None:  # engine.stop() closes runtimes (Phase 5); the session fixture owns these
        pass

    def train(self, job, ctx, resume):
        """Single-engine path with the overridden settings (answer-only logits, async export)."""
        if not self.overrides:
            return self.rt.train(job, ctx, resume)
        old_settings, old_answer_only = self.rt.settings, self.rt.trainer.answer_only
        self.rt.settings = old_settings.with_overrides(**self.overrides)
        self.rt.trainer.answer_only = self.rt.settings.answer_only_logits
        try:
            return self.rt.train(job, ctx, resume)
        finally:
            self.rt.settings, self.rt.trainer.answer_only = old_settings, old_answer_only

    def shared_session(self):
        old = self.rt.settings
        self.rt.settings = old.with_overrides(**self.overrides) if self.overrides else old
        try:
            return self.rt.shared_session()
        finally:
            self.rt.settings = old

    def __getattr__(self, name):
        return getattr(self.rt, name)


def engine_for(runtimes, **overrides) -> SharedGpuEngine:
    return SharedGpuEngine(lambda dev: LoadedRuntime(runtimes[dev], **overrides), expected_devices=2,
                           device_count=lambda: 2)


def job_body(i, tier, n, bs, r=8, targets=("q_proj", "v_proj"), epochs=1, max_len=256):
    return {
        "job_id": f"g{i}", "tier": tier,
        "lora": {"r": r, "alpha": 2 * r, "targets": list(targets)},
        "train": {"lr": 2e-4, "epochs": epochs, "batch_size": bs, "max_len": max_len, "seed": 100 + i},
        "examples": [{"instruction": f"Add {k} and {i}.", "input": "", "output": f"{k} + {i} = {k + i}."}
                     for k in range(n)],
    }


def submitted(name: str, response) -> Submitted:
    """POST response -> handle that polls with the server-generated job_id."""
    assert response.status_code == 200, f"POST {name}: {response.status_code} {response.text[:300]}"
    data = response.json()
    return Submitted(key=name, job_id=data["job_id"], token=data["token"], t_submit=time.time())


def wait_done(c, jobs: dict[str, Submitted], timeout=600):
    end, done = time.time() + timeout, {}
    while time.time() < end and len(done) < len(jobs):
        for name, j in jobs.items():
            if name in done:
                continue
            st = get_status(c, j)  # checks the HTTP status before reading fields
            if st["status"] in ("done", "failed"):
                done[name] = {**st, "t": time.time()}
        time.sleep(0.1)
    assert len(done) == len(jobs), f"timeout: {set(jobs) - set(done)}"
    return done


def check_tar(c, j: Submitted):
    with tarfile.open(fileobj=io.BytesIO(download_adapter(c, j)), mode="r:") as tf:
        ms = tf.getmembers()
        assert sorted(m.name for m in ms) == ["adapter_config.json", "adapter_model.safetensors"]
        assert all(m.isreg() for m in ms)


def test_dynamic_mixed_workload_on_two_gpus(runtimes, gpu_settings, tmp_path):
    fps = {d: rt.base_fingerprint() for d, rt in runtimes.items()}
    settings = gpu_settings.with_overrides(
        data_dir=tmp_path, engine_mode="shared", profile="conservative-shared", max_active_adapters=2,
        fast_extra_slots=1, worker_poll_interval_s=0.05)
    with client_for(settings, engine_for(runtimes)) as c:
        assert c.get("/v1/stats").status_code == 200
        jobs = {}
        t0 = time.time()
        for i in range(4):  # long batch work first
            jobs[f"b{i}"] = submitted(f"b{i}", c.post("/v1/jobs", json=job_body(i, "batch", n=48, bs=2, epochs=2)))
        time.sleep(3.0)  # batch work is running on both GPUs
        for i in range(4, 7):  # fast arrivals during batch training
            jobs[f"f{i}"] = submitted(f"f{i}", c.post("/v1/jobs", json=job_body(i, "fast", n=8, bs=4)))
            time.sleep(0.5)
        for i in range(7, 10):  # heterogeneous late arrivals (continuous admission)
            jobs[f"h{i}"] = submitted(f"h{i}", c.post("/v1/jobs", json=job_body(
                i, "batch", n=12, bs=8, r=32, targets=("q_proj", "k_proj", "v_proj", "o_proj"), max_len=512)))
        done = wait_done(c, jobs)
        for name, st in done.items():
            assert st["status"] == "done" and st["done_steps"] == st["total_steps"], name
            check_tar(c, jobs[name])
        stats = c.get("/v1/stats").json()
        shared = stats["engine_stats"]["shared"]
        workers = stats["workers_stats"]
        print("\n[dynamic] wall={:.1f}s finish(s)={} shared={} workers={} scheduler={}".format(
            time.time() - t0, {k: round(v["t"] - t0, 1) for k, v in sorted(done.items())},
            json.dumps({d: {k: s[k] for k in ("backward_passes", "multi_job_passes", "mean_jobs_per_pass",
                                              "logical_steps", "padding_ratio", "oom_events", "overflow_events")}
                        for d, s in shared.items()}),
            json.dumps(workers), json.dumps(stats["scheduler"])))
        assert all(w["jobs_completed"] > 0 for w in workers.values()), "both GPUs must train"
        assert sum(s["multi_job_passes"] for s in shared.values()) > 0, "passes were not shared"
        fast_last = max(done[k]["t"] for k in done if k.startswith("f"))
        batch_last = max(done[k]["t"] for k in done if k.startswith("b"))
        assert fast_last < batch_last, "fast jobs should finish before the long batch work"
    for d, rt in runtimes.items():
        assert rt.host.is_clean and rt.base_fingerprint() == fps[d]


def test_memory_pressure_admission_runs_jobs_alone(runtimes, gpu_settings, tmp_path):
    settings = gpu_settings.with_overrides(
        data_dir=tmp_path, engine_mode="shared", profile="experimental", max_active_adapters=4,
        worker_poll_interval_s=0.05)
    # An activation estimate so large that no second adapter ever fits: single-adapter path only.
    engine = engine_for(runtimes, activation_bytes_per_token=2**30)
    with client_for(settings, engine) as c:
        jobs = {f"m{i}": submitted(f"m{i}", c.post("/v1/jobs", json=job_body(i, "batch", n=8, bs=4))) for i in range(4)}
        done = wait_done(c, jobs, timeout=300)
        assert all(st["status"] == "done" for st in done.values())
        stats = c.get("/v1/stats").json()
        shared = stats["engine_stats"]["shared"]
        print(f"\n[memory-admission] deferrals={stats['scheduler']['deferrals']} "
              f"max_jobs_per_pass={[s['max_jobs_per_pass'] for s in shared.values()]}")
        assert stats["scheduler"]["deferrals"].get("memory", 0) > 0
        assert all(s["max_jobs_per_pass"] == 1 for s in shared.values())
