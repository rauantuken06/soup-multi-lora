"""Phase 4 scheduling: pool admission, fast priority, aging, balancing, memory, preemption.

Deterministic: an injectable clock and fake admission views, no wall-clock waits
except where a second thread must really block.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import pytest

from src.core.config import Settings
from src.core.jobs import JobStatus, Tier
from src.scheduler.estimator import AdaptiveWorkEstimator, LinearWorkEstimator
from src.scheduler.scheduler import Scheduler
from tests.helpers import make_job


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@dataclass
class View:
    """Fake AdmissionView: slot limits as in PoolAdmissionView, memory via a predicate."""

    active: int = 0
    load_s: float = 0.0
    max_active: int = 2
    fast_extra: int = 1
    fits_fn: Callable = field(default=lambda job, pending, active: True)

    @property
    def free_slots(self) -> int:
        return max(0, self.max_active - self.active)

    def has_slot(self, job, pending) -> bool:
        limit = self.max_active + (self.fast_extra if job.tier is Tier.FAST else 0)
        return self.active + len(pending) < limit

    def fits(self, job, pending) -> bool:
        if self.active + len(pending) == 0:
            return True  # empty pool: single-adapter path
        return self.fits_fn(job, pending, self.active)


def sched(clock=None, **overrides) -> Scheduler:
    s = Settings(**overrides)
    return Scheduler(s, LinearWorkEstimator(s), clock=clock or FakeClock())


def fast(seq, deadline=1100.0, arrival=1000.0, est=5.0):
    return make_job(tier=Tier.FAST, seq=seq, arrival=arrival, deadline=deadline, est_total_s=est)


def batch(seq, arrival=1000.0, est=5.0):
    return make_job(tier=Tier.BATCH, seq=seq, arrival=arrival, deadline=arrival + 360.0, est_total_s=est)


# 1, 3, 4. Admission basics -----------------------------------------------------------------
def test_idle_pool_admits_up_to_its_slots_in_policy_order():
    s = sched()
    for j in (batch(1), fast(2, 1090.0), fast(3, 1080.0), batch(4)):
        s.submit(j)
    got = s.admit(0, View(max_active=2, fast_extra=0), timeout=0)
    assert [j.id for j in got] == ["job_3", "job_2"]
    assert all(j.status is JobStatus.RUNNING and j.worker_id == 0 for j in got)
    got = s.admit(0, View(active=2, max_active=4, fast_extra=0), timeout=0)
    assert [j.id for j in got] == ["job_1", "job_4"]


def test_continuous_admission_into_a_running_pool():
    s = sched()
    s.submit(batch(1))
    assert len(s.admit(0, View(), timeout=0)) == 1
    s.submit(batch(2))
    assert [j.id for j in s.admit(0, View(active=1), timeout=0)] == ["job_2"]
    s.submit(batch(3))
    assert s.admit(0, View(active=2), timeout=0) == []  # full: waits for a slot, stays queued
    assert s.stats()["queued_batch"] == 1 and s.stats()["deferrals"]["slots"] == 1


# 5, 6. Fast-tier priority -------------------------------------------------------------------
def test_fast_job_uses_the_extra_slot_while_batch_work_fills_the_pool():
    s = sched()
    s.submit(batch(1))
    s.submit(fast(2))
    got = s.admit(0, View(active=2, max_active=2, fast_extra=1), timeout=0)
    assert [j.id for j in got] == ["job_2"]  # batch head has no slot; fast passes into the extra slot
    assert s.stats()["queued_batch"] == 1


def test_no_reserved_capacity_without_fast_jobs():
    s = sched()
    for i in range(1, 4):
        s.submit(batch(i))
    got = s.admit(0, View(max_active=3, fast_extra=1), timeout=0)
    assert len(got) == 3  # all normal slots used by batch work; the extra slot stays fast-only


# 7, 8, 9. Aging, slack, short jobs ------------------------------------------------------------
def test_waiting_batch_job_becomes_urgent_and_precedes_fast():
    clock = FakeClock()
    s = sched(clock, batch_urgency_margin_s=30.0)
    s.submit(batch(1, arrival=1000.0, est=50.0))
    s.submit(fast(2, deadline=5000.0))
    assert [j.id for j in s.admit(0, View(max_active=1, fast_extra=0), timeout=0)] == ["job_2"]
    s.submit(fast(3, deadline=5000.0))
    clock.t = 1000.0 + 360.0 - 30.0 - 50.0  # slack reached the margin
    assert [j.id for j in s.admit(1, View(max_active=1, fast_extra=0), timeout=0)] == ["job_1"]


def test_streak_limit_promotes_batch_under_continuous_fast_arrivals():
    s = sched(max_fast_streak=3)
    s.submit(batch(1))
    order = []
    for i in range(2, 12):
        s.submit(fast(i, deadline=1060.0 + i))
        got = s.admit(0, View(max_active=1, fast_extra=0), timeout=0)
        order += [j.id for j in got]
    assert order.index("job_1") == 3
    assert s.stats()["batch_starvation_promotions"] == 1


def test_pool_order_is_least_slack_first_with_deterministic_ties():
    clock = FakeClock()
    s = sched(clock)
    a = batch(1, arrival=700.0, est=10.0)  # deadline 1060, slack 50
    b = fast(2, deadline=1100.0, est=10.0)  # slack 90
    c = fast(3, deadline=1100.0, est=10.0)  # tie with b: lower seq first
    d = batch(4, arrival=900.0, est=10.0)  # deadline 1260, slack 250
    e = batch(5, arrival=840.0, est=10.0)  # deadline 1200, slack 190... equal-slack tie with fast below
    f = fast(6, deadline=1200.0, est=10.0)  # slack 190: fast wins the tie over batch e
    assert s.pool_order([d, e, f, c, b, a]) == ["job_1", "job_2", "job_3", "job_6", "job_5", "job_4"]


def test_adaptive_estimator_calibrates_remaining_work():
    settings = Settings(est_token_cost_s=1e-4, throughput_ema_alpha=0.5)
    est = AdaptiveWorkEstimator(settings)
    job = batch(1, est=100.0)
    assert est.estimate_remaining_seconds(job) == pytest.approx(100.0)
    est.observe(10_000, 0.5)  # 5e-5 s/token: twice as fast as the prior
    assert est.ratio == pytest.approx(0.5)
    assert est.estimate_remaining_seconds(job) == pytest.approx(50.0)
    est.observe(10_000, 2.0)  # 2e-4: EMA moves halfway towards 2.0
    assert est.ratio == pytest.approx(1.25)
    est.observe(0, 1.0)
    est.observe(10, 0.0)  # ignored
    assert est.observations == 2
    est.observe(1, 1e9)  # clamped
    assert est.ratio <= AdaptiveWorkEstimator.MAX_RATIO


# 10, 11. Balancing -----------------------------------------------------------------------------
def test_busy_gpu_defers_to_a_lower_loaded_gpu_with_a_free_slot():
    clock = FakeClock()
    s = sched(clock, balance_margin_s=5.0, balance_staleness_s=2.0)
    s.report_worker(1, View(active=1, load_s=10.0))
    s.submit(batch(1))
    assert s.admit(0, View(active=1, load_s=40.0), timeout=0) == []
    assert s.stats()["deferrals"]["balance"] == 1
    assert [j.id for j in s.admit(1, View(active=1, load_s=10.0), timeout=0)] == ["job_1"]


def test_stale_or_full_peer_does_not_block_admission():
    clock = FakeClock()
    s = sched(clock, balance_margin_s=5.0, balance_staleness_s=2.0)
    s.report_worker(1, View(active=1, load_s=0.0))
    clock.t += 3.0  # peer snapshot is stale: it is in a long pass
    s.submit(batch(1))
    assert len(s.admit(0, View(active=1, load_s=100.0), timeout=0)) == 1
    s.report_worker(1, View(active=2, load_s=0.0, max_active=2))  # fresh, but no free slot
    s.submit(batch(2))
    assert len(s.admit(0, View(active=1, load_s=100.0), timeout=0)) == 1


def test_equal_loads_never_defer_both_ways():
    clock = FakeClock()
    s = sched(clock, balance_margin_s=5.0)
    s.report_worker(0, View(active=1, load_s=20.0))
    s.report_worker(1, View(active=1, load_s=22.0))
    s.submit(batch(1))
    got0 = s.admit(0, View(active=1, load_s=20.0), timeout=0)
    got1 = s.admit(1, View(active=1, load_s=22.0), timeout=0)
    assert len(got0) + len(got1) == 1


def test_idle_waiting_gpu_gets_new_work_before_a_busy_one():
    s = Scheduler(Settings(), LinearWorkEstimator(Settings()))
    result = []
    t = threading.Thread(target=lambda: result.extend(s.admit(1, View(), timeout=2.0)))
    t.start()
    end = time.time() + 2
    while s.stats()["idle_workers"] == 0 and time.time() < end:
        time.sleep(0.002)
    with s._cv:  # enqueue without waking anybody yet
        job = batch(1)
        s._batch.push(job)
    assert s.admit(0, View(active=1, load_s=1.0), timeout=0) == []  # busy GPU defers
    with s._cv:
        s._cv.notify_all()
    t.join(3)
    assert [j.id for j in result] == ["job_1"]


# 12, 13. Memory-aware admission and oversized jobs ----------------------------------------------------
def test_memory_blocked_head_is_not_overtaken():
    s = sched()
    big = batch(1)
    small = batch(2)
    s.submit(big)
    s.submit(small)
    view = View(active=1, max_active=4, fits_fn=lambda job, pending, active: job is not big)
    assert s.admit(0, view, timeout=0) == []
    assert s.stats()["deferrals"]["memory"] == 1
    # An empty GPU always takes the large job (single-adapter path); the small one may join it.
    got = s.admit(1, View(active=0, max_active=4, fits_fn=view.fits_fn), timeout=0)
    assert [j.id for j in got] == ["job_1", "job_2"]


def test_pending_admissions_count_against_memory():
    s = sched()
    for i in range(1, 5):
        s.submit(batch(i))
    view = View(active=1, max_active=8, fits_fn=lambda job, pending, active: active + len(pending) < 3)
    assert len(s.admit(0, view, timeout=0)) == 2


# 18-21. Shared preemption decision ---------------------------------------------------------------------
def test_shared_preemption_is_off_by_default():
    s = sched()
    b = batch(1)
    s.submit(b)
    s.admit(0, View(max_active=1, fast_extra=0), timeout=0)
    s.submit(fast(2))
    assert not s.should_preempt_shared(b, View(active=1, max_active=1, fast_extra=0), suspended=0)


def test_shared_preemption_rules():
    clock = FakeClock()
    s = sched(clock, shared_preemption=True, preempt_min_quantum_s=5.0, max_suspended_jobs=1,
              max_preemptions_per_job=1)
    b = batch(1, est=5.0)
    s.submit(b)
    s.admit(0, View(max_active=1, fast_extra=0), timeout=0)
    full = View(active=1, max_active=1, fast_extra=0)
    assert not s.should_preempt_shared(b, full, 0)  # no fast job waiting
    s.submit(fast(2))
    assert not s.should_preempt_shared(b, full, 0)  # minimum quantum not reached
    clock.t += 6.0
    assert not s.should_preempt_shared(b, View(active=1, max_active=1, fast_extra=1), 0)  # fast fits anyway
    assert not s.should_preempt_shared(b, full, suspended=1)  # suspension limit
    assert s.should_preempt_shared(b, full, 0)
    assert not s.should_preempt_shared(fast(3), full, 0)  # fast jobs are never evicted
    b.pause()
    assert not s.should_preempt_shared(b, full, 0)  # per-job preemption budget
    assert s.stats()["shared_preemptions"] == 1
    c = batch(4, est=5.0)
    s.submit(c)
    with s._cv:  # start c directly; the fast job stays queued
        s._take_locked(c)
        s._record_start_locked(c, 0, clock.t)
    clock.t = c.deadline - 30.0  # urgent: slack below the margin
    assert not s.should_preempt_shared(c, full, 0)


def test_resume_keeps_queue_position_and_counts_as_resume():
    s = sched()
    a, b = batch(1, arrival=1000.0), batch(2, arrival=1001.0)
    s.submit(a)
    s.submit(b)
    (job,) = s.admit(0, View(max_active=1, fast_extra=0), timeout=0)
    job.report_step(1, 0.5)
    job.pause()
    s.requeue(job)
    assert [j.id for j in s.admit(0, View(max_active=1, fast_extra=0), timeout=0)] == ["job_1"]
    st = s.stats()
    assert st["resumes"] == 1 and st["admission_delay"]["batch"]["count"] == 1


# 27, 28. Determinism and shutdown --------------------------------------------------------------------------
def test_admission_is_deterministic():
    def run():
        s = sched(max_fast_streak=2)
        for i in range(1, 15):
            s.submit(batch(i, arrival=1000.0 + i) if i % 3 == 0 else fast(i, deadline=1060.0 + (i * 7) % 5))
        order = []
        for w in range(10):
            order += [j.id for j in s.admit(w % 2, View(max_active=2), timeout=0)]
        return order

    assert run() == run()


def test_close_unblocks_admission_waiters():
    s = Scheduler(Settings(), LinearWorkEstimator(Settings()))
    out = []
    t = threading.Thread(target=lambda: out.append(s.admit(0, View(), timeout=5.0)))
    t.start()
    time.sleep(0.05)
    s.close()
    t.join(2)
    assert not t.is_alive() and out == [[]]


# 24-26, 30. Discrete-event simulation of two pools under a sustained mixed workload -----------------
def simulate(seed: int, n_jobs: int = 120, max_active: int = 3):
    rng = random.Random(seed)
    clock = FakeClock(0.0)
    settings = Settings(max_fast_streak=4, batch_urgency_margin_s=30.0, balance_margin_s=2.0)
    s = Scheduler(settings, LinearWorkEstimator(settings), clock=clock)
    arrivals = []
    t = 0.0
    for i in range(1, n_jobs + 1):
        t += rng.expovariate(1 / 1.5)
        tier = Tier.FAST if rng.random() < 0.3 else Tier.BATCH
        work = rng.uniform(1.0, 12.0)
        dl = t + (max(60.0, 3 * work) if tier is Tier.FAST else 360.0)
        arrivals.append((t, make_job(tier=tier, seq=i, arrival=t, deadline=dl, est_total_s=work)))
    pools: dict[int, dict] = {0: {}, 1: {}}  # job id -> remaining work
    admitted_to: dict[str, int] = {}
    finished: dict[str, float] = {}
    dt = 0.25
    while len(finished) < n_jobs and clock.t < 5000:
        while arrivals and arrivals[0][0] <= clock.t:
            s.submit(arrivals.pop(0)[1])
        for w in (0, 1):
            pool = pools[w]
            view = View(active=len(pool), load_s=sum(r for r, _ in pool.values()), max_active=max_active)
            for job in s.admit(w, view, timeout=0):
                assert job.id not in admitted_to, "a job was admitted twice"
                admitted_to[job.id] = w
                pool[job.id] = (job.est_total_s, job)
            if pool:  # shared GPU: progress split across the pool, sharing speeds it up
                share = dt * (1.0 + 0.5 * (len(pool) - 1)) / len(pool)
                for jid in list(pool):
                    rem, job = pool[jid]
                    rem -= share
                    if rem <= 0:
                        job.report_step(job.total_steps, 0.1)
                        finished[jid] = clock.t
                        del pool[jid]
                    else:
                        pool[jid] = (rem, job)
            s.report_worker(w, View(active=len(pool), load_s=sum(r for r, _ in pool.values()), max_active=max_active))
        clock.t += dt
    return s, admitted_to, finished, n_jobs


@pytest.mark.parametrize("seed", range(5))
def test_sustained_mixed_workload_invariants(seed):
    s, admitted_to, finished, n = simulate(seed)
    assert len(finished) == n, "every job completes (no lost or stuck jobs)"
    assert set(admitted_to) == set(finished)
    assert set(admitted_to.values()) == {0, 1}, "both GPUs used"
    st = s.stats()
    assert st["queued_fast"] == st["queued_batch"] == 0
    assert st["admission_delay"]["batch"]["max_s"] < 360.0, "no batch starvation"


def test_idle_gpu_does_not_take_the_whole_queue_from_a_lighter_peer():
    """Regression (review B1): balance is re-checked before every further pick."""
    clock = FakeClock()
    s = sched(clock, balance_margin_s=1.0, balance_staleness_s=2.0)
    s.report_worker(1, View(active=1, load_s=0.5))  # fresh peer with a free slot and little work
    for j in (batch(1, est=20.0), batch(2, est=20.0), batch(3, est=20.0)):
        s.submit(j)
    got = s.admit(0, View(active=0, max_active=4), timeout=0)
    assert [j.id for j in got] == ["job_1"]  # idle GPU takes one; the lighter peer gets the next
    assert s.stats()["deferrals"]["balance"] == 1
    assert [j.id for j in s.admit(1, View(active=1, load_s=0.5, max_active=4), timeout=0)] == ["job_2", "job_3"]


def test_admission_error_returns_the_jobs_already_picked():
    """Regression (review B4): a failure after a pick never loses the picked jobs."""
    s = sched()
    for j in (batch(1), batch(2)):
        s.submit(j)
    real = s._record_start_locked
    calls = {"n": 0}

    def fail_second(job, worker_id, now):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("bug")
        return real(job, worker_id, now)

    s._record_start_locked = fail_second
    got = s.admit(0, View(max_active=4), timeout=0)
    assert [j.id for j in got] == ["job_1", "job_2"]
    assert got[0].status is JobStatus.RUNNING and got[1].status is JobStatus.QUEUED
