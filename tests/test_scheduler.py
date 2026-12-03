"""Scheduler policy: priority, EDF, anti-starvation, preemption hooks."""

from __future__ import annotations

import threading
import time

import pytest

from src.core.config import Settings
from src.core.jobs import Example, JobStatus, Tier, TrainConfig
from src.scheduler.estimator import LinearWorkEstimator, compute_deadline
from src.scheduler.scheduler import Scheduler, SchedulerClosed
from tests.fakes import FakeEngine
from tests.helpers import auth, client_for, make_job, submit, wait_for_status


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def make_scheduler(clock: FakeClock, **overrides) -> Scheduler:
    settings = Settings(**overrides)
    return Scheduler(settings, LinearWorkEstimator(settings), clock=clock)


def fast(seq: int, deadline: float, arrival: float = 1000.0):
    return make_job(tier=Tier.FAST, seq=seq, arrival=arrival, deadline=deadline, est_total_s=5.0)


def batch(seq: int, arrival: float = 1000.0, est: float = 5.0):
    return make_job(tier=Tier.BATCH, seq=seq, arrival=arrival, deadline=arrival + 360.0, est_total_s=est)


def drain(s: Scheduler) -> list[str]:
    order = []
    while (job := s.next_job(0, timeout=0)) is not None:
        order.append(job.id)
    return order


# 16. Priority behavior -------------------------------------------------------------
def test_fast_before_non_urgent_batch_and_edf_among_fast():
    clock = FakeClock()
    s = make_scheduler(clock)
    s.submit(batch(1))
    s.submit(fast(2, deadline=1100.0))
    s.submit(fast(3, deadline=1070.0))
    s.submit(batch(4, arrival=1001.0))
    s.submit(fast(5, deadline=1070.0))  # same deadline as 3: earlier seq wins
    assert drain(s) == ["job_3", "job_5", "job_2", "job_1", "job_4"]


def test_dispatch_marks_running_with_worker():
    s = make_scheduler(FakeClock())
    job = fast(1, deadline=1100.0)
    s.submit(job)
    assert s.next_job(7, timeout=0) is job
    assert job.status is JobStatus.RUNNING and job.worker_id == 7


def test_scheduling_is_deterministic():
    def run() -> list[str]:
        s = make_scheduler(FakeClock(), max_fast_streak=2)
        for i in range(1, 13):
            s.submit(batch(i, arrival=1000.0 + i) if i % 3 == 0 else fast(i, deadline=1060.0 + (i * 7) % 5))
        return drain(s)

    assert run() == run()


def test_fast_deadline_estimate():
    settings = Settings()
    est = LinearWorkEstimator(settings)
    small = est.estimate_total_seconds([Example("a", "", "b")], TrainConfig(1e-4, 1, 1, 128, 0))
    assert compute_deadline(Tier.FAST, 1000.0, small, settings) == 1000.0 + 60.0  # floor
    assert compute_deadline(Tier.FAST, 1000.0, 100.0, settings) == 1000.0 + 300.0
    assert compute_deadline(Tier.BATCH, 1000.0, 1e6, settings) == 1360.0


# 17. Batch starvation prevention -------------------------------------------------
def test_batch_not_starved_by_fast_stream():
    s = make_scheduler(FakeClock(), max_fast_streak=3)
    s.submit(batch(1))
    for i in range(2, 12):
        s.submit(fast(i, deadline=1060.0 + i))
    order = drain(s)
    assert order.index("job_1") == 3  # after exactly max_fast_streak fast jobs
    assert s.stats()["batch_starvation_promotions"] == 1


def test_urgent_batch_preempts_queue_order():
    clock = FakeClock()
    s = make_scheduler(clock, batch_urgency_margin_s=30.0)
    s.submit(batch(1, arrival=1000.0, est=50.0))
    s.submit(fast(2, deadline=2000.0))
    clock.t = 1000.0 + 360.0 - 30.0 - 50.0  # exactly at the urgency boundary
    assert s.next_job(0, timeout=0).id == "job_1"


def test_streak_only_counts_while_batch_waits():
    s = make_scheduler(FakeClock(), max_fast_streak=2)
    for i in range(1, 6):
        s.submit(fast(i, deadline=1060.0 + i))
    assert len(drain(s)) == 5
    s.submit(fast(10, deadline=1061.0))
    s.submit(batch(11))
    # Streak was not accumulated without waiting batch work: fast goes first.
    assert drain(s) == ["job_10", "job_11"]


def test_continuous_fast_arrivals_still_serve_batch():
    s = make_scheduler(FakeClock(), max_fast_streak=4)
    for b in range(3):
        s.submit(batch(100 + b, arrival=1000.0 + b))
    served_batch = 0
    seq = 1
    for _ in range(40):
        s.submit(fast(seq, deadline=1060.0))
        seq += 1
        job = s.next_job(0, timeout=0)
        if job.tier is Tier.BATCH:
            served_batch += 1
    assert served_batch == 3


# Pause / resume ---------------------------------------------------------------------
def test_requeue_keeps_original_position():
    s = make_scheduler(FakeClock())
    a, b = batch(1, arrival=1000.0), batch(2, arrival=1001.0)
    s.submit(a)
    s.submit(b)
    job = s.next_job(0, timeout=0)
    assert job is a
    job.report_step(1, 0.5)
    job.pause()
    s.requeue(job)
    assert drain(s) == ["job_1", "job_2"]
    assert a.done_steps == 1


def test_should_preempt_rules():
    clock = FakeClock()
    s = make_scheduler(clock, max_preemptions_per_job=1)
    b = batch(1)
    s.submit(b)
    assert s.next_job(0, timeout=0) is b
    assert not s.should_preempt(b)  # no fast job waiting
    s.submit(fast(2, deadline=1100.0))
    assert s.should_preempt(b)
    clock.t = 1000.0 + 360.0  # now urgent
    assert not s.should_preempt(b)
    clock.t = 1000.0
    b.pause()
    assert not s.should_preempt(b)  # preemption budget exhausted
    f = make_job(tier=Tier.FAST, seq=3, deadline=1200.0)
    assert not s.should_preempt(f)  # fast jobs are never preempted


def test_should_not_preempt_when_worker_idle():
    s = make_scheduler(FakeClock())
    b = batch(1)
    s.submit(b)
    s.next_job(0, timeout=0)
    waiting = threading.Thread(target=lambda: s.next_job(1, timeout=1.0))
    waiting.start()
    end = time.time() + 2
    while s.stats()["idle_workers"] == 0 and time.time() < end:
        time.sleep(0.005)
    # Simulate a fast job arriving while worker 1 is idle (it will grab it).
    with s._cv:  # inspect without waking the waiter
        s._fast.push(fast(2, deadline=1100.0))
        idle = s._idle_waiters
        assert idle == 1
    assert not s.should_preempt(b)
    with s._cv:
        s._cv.notify_all()
    waiting.join()


# Multi-job dispatch / lifecycle ---------------------------------------------------
def test_next_jobs_applies_policy_per_pick():
    s = make_scheduler(FakeClock())
    s.submit(batch(1))
    s.submit(fast(2, deadline=1100.0))
    s.submit(fast(3, deadline=1090.0))
    picked = s.next_jobs(0, max_jobs=2, timeout=0)
    assert [j.id for j in picked] == ["job_3", "job_2"]
    assert all(j.status is JobStatus.RUNNING for j in picked)


def test_close_unblocks_waiters_and_rejects_submissions():
    s = make_scheduler(FakeClock())
    result: list[object] = []
    t = threading.Thread(target=lambda: result.append(s.next_job(0, timeout=5.0)))
    t.start()
    time.sleep(0.05)
    s.close()
    t.join(2)
    assert not t.is_alive() and result == [None]
    with pytest.raises(SchedulerClosed):
        s.submit(fast(1, deadline=1100.0))


# Integration: worker honors a step-boundary preemption ----------------------------
def test_worker_preempts_batch_for_fast(tmp_path):
    settings = Settings(data_dir=tmp_path, num_workers=1, worker_poll_interval_s=0.02)
    gate = threading.Event()
    engine = FakeEngine(gate=gate, honor_yield=True)
    with client_for(settings, engine) as c:
        big = submit(c, tier="batch")
        wait_for_status(c, big, {"running"})
        quick = submit(c, tier="fast")
        gate.set()
        wait_for_status(c, big, {"done"})
        wait_for_status(c, quick, {"done"})
        svc = c.app.state.services
        assert svc.registry.get(big["job_id"]).preemptions == 1
        assert engine.trained == [quick["job_id"], big["job_id"]]
        r = c.get(f"/v1/jobs/{big['job_id']}/adapter", headers=auth(big["token"]))
        assert r.status_code == 200
