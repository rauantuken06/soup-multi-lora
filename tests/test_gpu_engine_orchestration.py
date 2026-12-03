"""GpuTrainingEngine orchestration on CPU: readiness, device routing,
adapter-state lifecycle and pause/resume bookkeeping (fake runtimes)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.core.config import Settings
from src.engine.factory import build_production_engine
from src.engine.gpu_engine import GpuTrainingEngine
from src.engine.interfaces import EngineUnavailable, TrainContext, UnavailableEngine
from src.scheduler.estimator import LinearWorkEstimator
from src.scheduler.scheduler import Scheduler
from src.workers.gpu_worker import GpuWorker, WorkerPool
from tests.fakes import FakeRuntime
from tests.helpers import auth, client_for, make_job, make_request, submit, wait_for_status

DEVICES = ["cuda:0", "cuda:1"]


def engine_with(runtimes: dict[str, FakeRuntime], expected: int = 2, visible: int = 2) -> GpuTrainingEngine:
    return GpuTrainingEngine(lambda dev: runtimes[dev], expected_devices=expected, device_count=lambda: visible)


def ctx_for(device: str, tmp_path: Path, job) -> TrainContext:
    out = tmp_path / f"{job.id}-{device.replace(':', '')}"
    out.mkdir(exist_ok=True)
    return TrainContext(0, device, out, job.report_step, lambda: False)


# Production readiness failures ---------------------------------------------------
def test_ready_only_after_all_devices_load_and_warm_up():
    rts = {d: FakeRuntime(d) for d in DEVICES}
    eng = engine_with(rts)
    assert not eng.is_ready()
    eng.start(DEVICES)
    assert eng.is_ready()
    assert all(r.loaded and r.warmed for r in rts.values())


def test_one_device_failing_blocks_readiness():
    rts = {"cuda:0": FakeRuntime("cuda:0"), "cuda:1": FakeRuntime("cuda:1", fail_load=True)}
    eng = engine_with(rts)
    eng.start(DEVICES)
    assert not eng.is_ready()
    assert "cuda:1" in eng.startup_errors


@pytest.mark.parametrize("visible", [0, 1])
def test_too_few_gpus_blocks_readiness(visible):
    eng = engine_with({d: FakeRuntime(d) for d in DEVICES}, visible=visible)
    eng.start(DEVICES)
    assert not eng.is_ready() and "cuda" in eng.startup_errors


def test_worker_count_mismatch_blocks_readiness():
    eng = engine_with({d: FakeRuntime(d) for d in DEVICES})
    eng.start(["cuda:0"])
    assert not eng.is_ready() and "config" in eng.startup_errors


def test_service_with_failed_device_is_not_ready(tmp_path):
    rts = {"cuda:0": FakeRuntime("cuda:0"), "cuda:1": FakeRuntime("cuda:1", fail_load=True)}
    with client_for(Settings(data_dir=tmp_path), engine_with(rts)) as c:
        assert c.get("/v1/stats").status_code == 503
        assert c.post("/v1/jobs", json=make_request()).status_code == 503
        assert c.app.state.services.pool.started is False


def test_service_survives_engine_start_exception(tmp_path):
    class Exploding(GpuTrainingEngine):
        def start(self, devices):
            raise RuntimeError("boom")

    eng = Exploding(lambda d: FakeRuntime(d), 2, lambda: 2)
    with client_for(Settings(data_dir=tmp_path), eng) as c:
        assert c.get("/v1/stats").status_code == 503


def test_factory_without_gpu_stack_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # force ImportError
    eng = build_production_engine(Settings())
    assert isinstance(eng, UnavailableEngine) and not eng.is_ready()


# GPU device assignment --------------------------------------------------------------
def test_worker_pool_binds_worker_i_to_cuda_i(tmp_path):
    s = Settings(data_dir=tmp_path, num_workers=2)
    pool = WorkerPool(engine_with({}), Scheduler(s, LinearWorkEstimator(s)), s)
    assert [(w.worker_id, w.device) for w in pool.workers] == [(0, "cuda:0"), (1, "cuda:1")]


def test_jobs_route_to_the_workers_device(tmp_path):
    rts = {d: FakeRuntime(d) for d in DEVICES}
    eng = engine_with(rts)
    eng.start(DEVICES)
    s = Settings(data_dir=tmp_path, num_workers=2)
    sched = Scheduler(s, LinearWorkEstimator(s))
    w1 = GpuWorker(1, "cuda:1", eng, sched, s)
    job = make_job(seq=1)
    sched.submit(job)
    w1.run_one(sched.next_job(1, timeout=0))
    assert job.status.value == "done"
    assert [c[0] for c in rts["cuda:1"].calls] == [job.id] and rts["cuda:0"].calls == []


def test_unknown_device_is_rejected(tmp_path):
    eng = engine_with({d: FakeRuntime(d) for d in DEVICES})
    eng.start(DEVICES)
    job = make_job()
    job.start(0)
    with pytest.raises(EngineUnavailable):
        eng.train(job, ctx_for("cuda:7", tmp_path, job))


def test_service_uses_both_gpus(tmp_path):
    rts = {d: FakeRuntime(d) for d in DEVICES}
    with client_for(Settings(data_dir=tmp_path, worker_poll_interval_s=0.01), engine_with(rts)) as c:
        jobs = [submit(c, tier="batch" if i % 2 else "fast") for i in range(12)]
        for j in jobs:
            assert wait_for_status(c, j, {"done", "failed"})["status"] == "done"
        stats = c.get("/v1/stats").json()["engine_stats"]
        assert stats["ready"] is True
        assert sum(d["jobs"] for d in stats["devices"].values()) == 12
        for j in jobs:
            assert c.get(f"/v1/jobs/{j['job_id']}/adapter", headers=auth(j["token"])).status_code == 200
    assert rts["cuda:0"].calls and rts["cuda:1"].calls  # both GPUs did work


# Independent adapter lifecycle --------------------------------------------------------
def test_every_job_starts_fresh_even_with_identical_spec(tmp_path):
    rts = {d: FakeRuntime(d) for d in DEVICES}
    eng = engine_with(rts)
    eng.start(DEVICES)
    a, b = make_job(seq=1), make_job(seq=2)  # same examples, seed, config
    for job in (a, b):
        job.start(0)
        eng.train(job, ctx_for("cuda:0", tmp_path, job))
    assert [resume for _, resume in rts["cuda:0"].calls] == [None, None]
    assert eng.suspended_jobs() == 0


def test_failed_job_state_is_discarded(tmp_path):
    rts = {"cuda:0": FakeRuntime("cuda:0", pause_every=2), "cuda:1": FakeRuntime("cuda:1", fail_train=True)}
    eng = engine_with(rts)
    eng.start(DEVICES)
    job = make_job(n=10, batch_size=2, epochs=1)
    job.start(0)
    assert eng.train(job, ctx_for("cuda:0", tmp_path, job)).paused
    assert eng.suspended_jobs() == 1
    job.pause()
    job.start(1)
    with pytest.raises(RuntimeError):
        eng.train(job, ctx_for("cuda:1", tmp_path, job))
    assert eng.suspended_jobs() == 0


# Resume-state bookkeeping ---------------------------------------------------------------
def test_paused_job_resumes_with_its_own_state_on_any_device(tmp_path):
    rts = {d: FakeRuntime(d, pause_every=2) for d in DEVICES}
    eng = engine_with(rts)
    eng.start(DEVICES)
    job = make_job(n=10, batch_size=2, epochs=1)  # 5 steps
    job.start(0)
    assert eng.train(job, ctx_for("cuda:0", tmp_path, job)).paused
    job.pause()
    job.start(1)
    assert eng.train(job, ctx_for("cuda:1", tmp_path, job)).paused
    job.pause()
    job.start(0)
    outcome = eng.train(job, ctx_for("cuda:0", tmp_path, job))
    assert not outcome.paused and job.done_steps == job.total_steps == 5
    resumed_states = [r for rt in rts.values() for _, r in rt.calls if r is not None]
    assert len(resumed_states) == 2 and all(s["job"] == job.id for s in resumed_states)
    assert resumed_states[0]["devices"] == ["cuda:0", "cuda:1", "cuda:0"]
    assert eng.suspended_jobs() == 0


def test_refuses_to_restart_job_with_progress_but_no_state(tmp_path):
    eng = engine_with({d: FakeRuntime(d) for d in DEVICES})
    eng.start(DEVICES)
    job = make_job(n=4, batch_size=1, epochs=1)
    job.start(0)
    job.report_step(1, 0.5)
    with pytest.raises(RuntimeError, match="no saved state"):
        eng.train(job, ctx_for("cuda:0", tmp_path, job))


def test_stats_have_no_job_identifiers(tmp_path):
    rts = {d: FakeRuntime(d, pause_every=1) for d in DEVICES}
    eng = engine_with(rts)
    eng.start(DEVICES)
    job = make_job(n=4, batch_size=1, epochs=1)
    job.start(0)
    eng.train(job, ctx_for("cuda:0", tmp_path, job))
    assert job.id not in repr(eng.stats())
