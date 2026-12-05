"""Shared engine through the real service: pool workers, scheduler, API and export.

The engine is ``tests.fakes_shared.FakeSharedEngine``: the *real* SharedSession and
SharedTrainerCore over an exact numeric backend, so these tests also check that
every job's committed math equals its solo reference under dynamic admission.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.core.config import Settings
from src.core.jobs import Example
from src.engine.memory import MemoryModel
from src.engine.shared_core import CoreConfig
from src.workers.pool_worker import PoolWorker
from tests.fakes_shared import FakeEncoder, FakeSharedEngine, reference_trajectory
from tests.helpers import auth, client_for, make_request, submit, wait_for_status


def shared_settings(tmp_path, **kw) -> Settings:
    base = dict(data_dir=tmp_path, num_workers=2, worker_poll_interval_s=0.01, engine_mode="shared",
                profile="conservative-shared", max_active_adapters=2, fast_extra_slots=1)
    base.update(kw)
    return Settings(**base)


def body(i: int, tier="batch", n=6, bs=2, epochs=1, seed=None, r=8, targets=("q_proj", "v_proj")):
    return make_request(
        job_id=f"c{i}", tier=tier,
        lora={"r": r, "alpha": 2 * r, "targets": list(targets)},
        train={"lr": 1e-4, "epochs": epochs, "batch_size": bs, "max_len": 256, "seed": seed if seed is not None else i},
        examples=[{"instruction": f"job {i} row {k}", "input": "", "output": f"answer {i}.{k}" * (1 + k % 3)}
                  for k in range(n)],
    )


def post(c, b) -> dict:
    r = c.post("/v1/jobs", json=b)
    assert r.status_code == 200, r.text
    return {**r.json(), "_body": b}


def assert_exact(engine: FakeSharedEngine, job: dict) -> None:
    b = job["_body"]
    ex = [Example(e["instruction"], e["input"], e["output"]) for e in b["examples"]]
    enc = FakeEncoder().encode_all(ex, b["train"]["max_len"])
    theta, losses, grads = reference_trajectory(enc, b["train"]["batch_size"], b["train"]["epochs"], b["train"]["seed"])
    assert engine.final_theta[job["job_id"]] == theta
    assert engine.commit_counts[job["job_id"]] == len(grads)


def test_shared_service_trains_many_jobs_exactly_on_both_gpus(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=256, min_retry_budget=32), pass_delay=0.002)
    with client_for(shared_settings(tmp_path), eng) as c:
        jobs = [post(c, body(i, tier="fast" if i % 3 == 0 else "batch", n=4 + i % 7, bs=1 + i % 4,
                             epochs=1 + i % 2)) for i in range(16)]
        for j in jobs:
            st = wait_for_status(c, j, {"done", "failed"}, timeout=20)
            assert st["status"] == "done" and st["done_steps"] == st["total_steps"]
            r = c.get(f"/v1/jobs/{j['job_id']}/adapter", headers=auth(j["token"]))
            assert r.status_code == 200
        for j in jobs:
            assert_exact(eng, j)
        stats = c.get("/v1/stats").json()
        assert stats["engine_mode"] == "shared" and stats["profile"] == "conservative-shared"
        shared = stats["engine_stats"]["shared"]
        assert set(shared) == {"cuda:0", "cuda:1"}, "both GPUs used"
        assert sum(d["multi_job_passes"] for d in shared.values()) > 0, "real shared passes happened"
        text = json.dumps(stats)
        for j in jobs:
            assert j["job_id"] not in text and j["token"] not in text


def test_continuous_admission_short_job_overtakes_a_long_one(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=4096, min_retry_budget=32), pass_delay=0.01)
    with client_for(shared_settings(tmp_path, num_workers=1), eng) as c:
        long = post(c, body(1, n=40, bs=1))  # 40 steps
        wait_for_status(c, long, {"running"})
        time.sleep(0.05)
        short = post(c, body(2, n=2, bs=1))  # admitted into the running pool
        wait_for_status(c, short, {"done"}, timeout=10)
        st_long = c.get(f"/v1/jobs/{long['job_id']}", headers=auth(long["token"])).json()
        assert st_long["status"] == "running" and 0 < st_long["done_steps"] < st_long["total_steps"]
        wait_for_status(c, long, {"done"}, timeout=20)
        assert_exact(eng, long)
        assert_exact(eng, short)
        multi = [keys for _, keys in eng.pass_log if len(keys) == 2]
        assert multi, "the short job shared passes with the long one"


def test_fast_job_admitted_into_extra_slot_while_pool_is_full(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=4096, min_retry_budget=32), pass_delay=0.01)
    settings = shared_settings(tmp_path, num_workers=1, max_active_adapters=2, fast_extra_slots=1)
    with client_for(settings, eng) as c:
        b1, b2 = post(c, body(1, n=30, bs=1)), post(c, body(2, n=30, bs=1))
        b3 = post(c, body(3, n=30, bs=1))  # queued: no normal slot
        wait_for_status(c, b1, {"running"})
        wait_for_status(c, b2, {"running"})
        f = post(c, body(4, tier="fast", n=3, bs=1))
        wait_for_status(c, f, {"done"}, timeout=10)
        assert c.get(f"/v1/jobs/{b3['job_id']}", headers=auth(b3["token"])).json()["status"] == "queued"
        for j in (b1, b2, b3):
            wait_for_status(c, j, {"done"}, timeout=30)
            assert_exact(eng, j)
        assert_exact(eng, f)
        assert max(len(k) for _, k in eng.pass_log) == 3  # 2 batch + 1 fast in one pass


def test_job_level_failures_do_not_affect_neighbours(tmp_path):
    def configure(device, backend):
        backend.overflow = lambda n, key, batch: key in poison  # overflows at every scale

    poison: set[str] = set()
    eng = FakeSharedEngine(core=CoreConfig(token_budget=1024, min_retry_budget=32), configure=configure)
    with client_for(shared_settings(tmp_path, num_workers=1, init_loss_scale=8.0), eng) as c:
        bad_fmt = make_request(job_id="x", tier="batch")
        bad_fmt["examples"][1]["output"] = "FAIL_ENCODE"
        bad = post(c, bad_fmt)
        good = post(c, body(1, n=8, bs=2))
        over = post(c, body(2, n=8, bs=2))
        poison.add(over["job_id"])
        assert wait_for_status(c, bad, {"done", "failed"})["status"] == "failed"
        assert wait_for_status(c, over, {"done", "failed"}, timeout=10)["status"] == "failed"
        assert wait_for_status(c, good, {"done", "failed"}, timeout=10)["status"] == "done"
        assert_exact(eng, good)
        for j in (bad, over):
            assert c.get(f"/v1/jobs/{j['job_id']}/adapter", headers=auth(j["token"])).status_code == 409


def test_worker_recovers_from_a_session_crash(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=1024, min_retry_budget=32), pass_delay=0.005)
    with client_for(shared_settings(tmp_path, num_workers=1), eng) as c:
        worker = c.app.state.services.pool.workers[0]
        assert isinstance(worker, PoolWorker)
        doomed = post(c, body(1, n=30, bs=1))
        wait_for_status(c, doomed, {"running"})
        session = worker.session
        real = session.run_pass
        calls = {"n": 0}

        def crash_once(order=()):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("engine bug")
            return real(order)

        session.run_pass = crash_once
        assert wait_for_status(c, doomed, {"done", "failed"}, timeout=10)["status"] == "failed"
        later = post(c, body(2, n=4, bs=2))
        assert wait_for_status(c, later, {"done", "failed"}, timeout=10)["status"] == "done"
        assert_exact(eng, later)
        assert worker.worker_errors == 1
        assert eng.closed_sessions == ["cuda:0"]  # recovery rebuilt the session
        assert not session.slots.backend.slots  # the crashed session released every slot


def test_failure_while_handling_a_finished_job_never_leaves_jobs_running(tmp_path):
    """Regression (review B5/C3): a job popped from the session but not yet handled is failed, not lost."""
    eng = FakeSharedEngine(core=CoreConfig(token_budget=1024, min_retry_budget=32), pass_delay=0.002)
    with client_for(shared_settings(tmp_path, num_workers=1), eng) as c:
        worker = c.app.state.services.pool.workers[0]
        real = worker._finish
        calls = {"n": 0}

        def finish_crash_once(job, *rest):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("disk full")
            return real(job, *rest)

        worker._finish = finish_crash_once
        first = post(c, body(1, n=4, bs=2))
        assert wait_for_status(c, first, {"done", "failed"}, timeout=10)["status"] == "failed"
        later = post(c, body(2, n=4, bs=2))
        assert wait_for_status(c, later, {"done", "failed"}, timeout=10)["status"] == "done"
        assert_exact(eng, later)
        assert worker.worker_errors == 1 and worker._in_flight == []


def test_job_the_scheduler_could_not_start_is_failed_by_the_worker(tmp_path):
    """Regression (review B4): a picked job that never reached RUNNING is failed, never stuck queued."""
    eng = FakeSharedEngine(core=CoreConfig(token_budget=1024, min_retry_budget=32))
    with client_for(shared_settings(tmp_path, num_workers=1), eng) as c:
        sched = c.app.state.services.scheduler
        real = sched._record_start_locked
        calls = {"n": 0}

        def start_fails_once(job, worker_id, now):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("estimator bug")
            return real(job, worker_id, now)

        sched._record_start_locked = start_fails_once
        doomed = post(c, body(1, n=4, bs=2))
        assert wait_for_status(c, doomed, {"done", "failed"}, timeout=10)["status"] == "failed"
        later = post(c, body(2, n=4, bs=2))
        assert wait_for_status(c, later, {"done", "failed"}, timeout=10)["status"] == "done"


def test_memory_heavy_jobs_run_one_at_a_time_and_still_finish(tmp_path):
    tight = MemoryModel(capacity_bytes=10**9, base_bytes=10**9, token_budget=1, activation_bytes_per_token=0,
                        safety_margin_bytes=0)  # nothing fits beside another job
    eng = FakeSharedEngine(core=CoreConfig(token_budget=1024, min_retry_budget=32), memory=tight)
    with client_for(shared_settings(tmp_path, max_active_adapters=4), eng) as c:
        jobs = [post(c, body(i, n=5, bs=2)) for i in range(5)]
        for j in jobs:
            assert wait_for_status(c, j, {"done", "failed"}, timeout=20)["status"] == "done"
            assert_exact(eng, j)
        assert max(len(k) for _, k in eng.pass_log) == 1  # single-adapter path only
        assert c.get("/v1/stats").json()["scheduler"]["deferrals"].get("memory", 0) > 0


def test_preemption_suspends_and_resumes_exactly(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=4096, min_retry_budget=32), pass_delay=0.01)
    settings = shared_settings(tmp_path, num_workers=1, max_active_adapters=1, fast_extra_slots=0,
                               shared_preemption=True, preempt_min_quantum_s=0.0, max_suspended_jobs=1)
    with client_for(settings, eng) as c:
        b = post(c, body(1, n=40, bs=1))
        wait_for_status(c, b, {"running"})
        time.sleep(0.05)
        f = post(c, body(2, tier="fast", n=3, bs=1))
        assert wait_for_status(c, f, {"done"}, timeout=10)["status"] == "done"
        assert wait_for_status(c, b, {"done"}, timeout=20)["status"] == "done"
        svc = c.app.state.services
        assert svc.registry.get(b["job_id"]).preemptions == 1
        assert_exact(eng, b)  # suspended at a committed boundary and resumed with identical math
        assert_exact(eng, f)
        st = c.get("/v1/stats").json()
        assert st["scheduler"]["shared_preemptions"] == 1 and st["scheduler"]["resumes"] == 1
        assert eng.suspended_jobs() == 0


def test_preemption_disabled_by_default_never_suspends(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=4096, min_retry_budget=32), pass_delay=0.005)
    settings = shared_settings(tmp_path, num_workers=1, max_active_adapters=1, fast_extra_slots=0)
    with client_for(settings, eng) as c:
        b = post(c, body(1, n=20, bs=1))
        wait_for_status(c, b, {"running"})
        f = post(c, body(2, tier="fast", n=2, bs=1))
        wait_for_status(c, b, {"done"}, timeout=20)
        wait_for_status(c, f, {"done"}, timeout=20)
        assert c.app.state.services.registry.get(b["job_id"]).preemptions == 0


def test_concurrent_submissions_and_status_reads(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=512, min_retry_budget=32))
    with client_for(shared_settings(tmp_path), eng) as c:
        with ThreadPoolExecutor(8) as ex:
            jobs = list(ex.map(lambda i: post(c, body(i, tier="fast" if i % 2 else "batch", n=3 + i % 5)), range(24)))
            seen_ids = {j["job_id"] for j in jobs}
            assert len(seen_ids) == 24

            def poll(j):
                last = -1
                end = time.time() + 20
                while time.time() < end:
                    st = c.get(f"/v1/jobs/{j['job_id']}", headers=auth(j["token"])).json()
                    assert st["done_steps"] >= last  # progress never goes backwards
                    last = st["done_steps"]
                    if st["status"] in ("done", "failed"):
                        return st
                    time.sleep(0.005)
                raise AssertionError("timeout")

            finals = list(ex.map(poll, jobs))
        assert all(s["status"] == "done" and s["done_steps"] == s["total_steps"] for s in finals)
        for j in jobs:
            assert_exact(eng, j)  # no duplicated or missing optimizer step


def test_shutdown_with_active_pools_stops_workers(tmp_path):
    gate = threading.Event()
    eng = FakeSharedEngine(gate=gate)
    with client_for(shared_settings(tmp_path), eng) as c:
        j = post(c, body(1, n=10, bs=1))
        wait_for_status(c, j, {"running"})
        workers = c.app.state.services.pool.workers
        gate.set()
    for w in workers:
        assert w._thread is not None and not w._thread.is_alive()


def test_single_mode_still_uses_one_job_workers(tmp_path):
    from src.workers.gpu_worker import GpuWorker
    from tests.fakes import FakeEngine

    with client_for(Settings(data_dir=tmp_path), FakeEngine()) as c:
        workers = c.app.state.services.pool.workers
        assert all(type(w) is GpuWorker for w in workers)
        j = submit(c)
        assert wait_for_status(c, j, {"done"})["status"] == "done"
