"""Phase 5: deadline-count batch ordering (Moore-Hodgson style) and its scheduler integration."""

from __future__ import annotations

import itertools
import random

import pytest

from src.core.config import Settings
from src.core.jobs import Tier
from src.scheduler.ordering import OrderItem, deadline_count_order
from src.scheduler.scheduler import Scheduler
from tests.helpers import make_job


def item(key, deadline, work, arrival=0.0, seq=None):
    return OrderItem(key, deadline, work, arrival, seq if seq is not None else int(key[1:]) if key[1:].isdigit() else 0)


def on_time_count(order, items, start, machines):
    """Greedy list schedule on ``machines`` in the given order; count jobs done by their deadline."""
    by = {i.key: i for i in items}
    free = [start] * machines
    ok = 0
    for k in order:
        m = min(range(machines), key=lambda x: free[x])
        free[m] += by[k].work_s
        ok += free[m] <= by[k].deadline
    return ok


def test_equal_deadlines_run_shortest_first():
    items = [item("j0", 100, 30), item("j1", 100, 5), item("j2", 100, 20), item("j3", 100, 10)]
    assert deadline_count_order(items, 0.0, 1) == ["j1", "j3", "j2", "j0"]


def test_distinct_feasible_deadlines_are_plain_edf():
    items = [item("j0", 50, 10), item("j1", 20, 10), item("j2", 80, 10)]
    assert deadline_count_order(items, 0.0, 1) == ["j1", "j0", "j2"]


def test_a_long_job_that_would_make_others_late_is_moved_behind_them():
    # EDF: j0 (40) then j1, j2 both late. Moore-Hodgson drops j0: j1 and j2 finish on time.
    items = [item("j0", 45, 40), item("j1", 46, 10), item("j2", 50, 10)]
    order = deadline_count_order(items, 0.0, 1)
    assert order == ["j1", "j2", "j0"]
    assert on_time_count(order, items, 0.0, 1) == 2
    assert on_time_count(["j0", "j1", "j2"], items, 0.0, 1) == 1


@pytest.mark.parametrize("seed", range(20))
def test_single_machine_matches_the_brute_force_optimum(seed):
    rng = random.Random(seed)
    items = [item(f"j{i}", rng.uniform(5, 60), rng.uniform(1, 20)) for i in range(6)]
    order = deadline_count_order(items, 0.0, 1)
    assert sorted(order) == sorted(i.key for i in items)  # every job exactly once
    best = max(on_time_count(p, items, 0.0, 1) for p in itertools.permutations([i.key for i in items]))
    assert on_time_count(order, items, 0.0, 1) == best


def test_starvation_guard_puts_long_waiting_jobs_first():
    items = [item("j0", 1000, 50, arrival=0.0), item("j1", 700, 1, arrival=500.0), item("j2", 700, 1, arrival=500.0)]
    assert deadline_count_order(items, 600.0, 1, now=600.0, max_wait_s=300.0)[0] == "j0"
    assert deadline_count_order(items, 600.0, 1, now=600.0, max_wait_s=900.0)[0] == "j1"


def test_validation():
    with pytest.raises(ValueError):
        deadline_count_order([], 0.0, 0)
    assert deadline_count_order([], 0.0, 2) == []


# ------------------------------------------------------------------ scheduler integration
class FixedEstimator:
    """Remaining work = est_total_s scaled by progress (no calibration)."""

    def estimate_total_seconds(self, examples, train):
        return 1.0

    def estimate_remaining_seconds(self, job):
        return job.est_total_s * (1 - job.done_steps / job.total_steps)

    def observe(self, real_tokens, seconds):
        pass

    def seconds_per_token(self):
        return 0.0


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def burst(n=48, seed=7):
    rng = random.Random(seed)
    return [make_job(tier=Tier.BATCH, seq=i + 1, arrival=0.0, deadline=360.0, est_total_s=rng.uniform(4, 36))
            for i in range(n)]


def simulate(order_policy: str, jobs, machines=2):
    """Discrete-event run of the real Scheduler: each GPU takes next_job when it frees up."""
    clock = Clock()
    s = Scheduler(Settings(num_workers=machines, batch_order=order_policy), FixedEstimator(), clock=clock)
    for j in jobs:
        s.submit(j)
    free = [0.0] * machines
    finish = {}
    while len(finish) < len(jobs):
        m = min(range(machines), key=lambda x: free[x])
        clock.t = free[m]
        job = s.next_job(m, timeout=0)
        if job is None:
            break
        free[m] += job.est_total_s
        finish[job.id] = free[m]
        job.report_step(job.total_steps, 1.0)
        s.forget(job)
    return finish


def test_deadline_count_completes_more_burst_jobs_on_time_than_fifo():
    """Synthetic burst (equal deadlines, mixed sizes, 2 GPUs): a projection, not an official result."""
    jobs_edf, jobs_dc = burst(), burst()
    edf = simulate("edf", jobs_edf)
    dc = simulate("deadline_count", jobs_dc)
    on_edf = sum(t <= 360.0 for t in edf.values())
    on_dc = sum(t <= 360.0 for t in dc.values())
    assert len(dc) == len(edf) == 48  # nothing dropped: late jobs still run
    assert on_dc > on_edf
    assert max(dc.values()) == pytest.approx(max(edf.values()), rel=0.2)  # same total work


def test_edf_policy_is_unchanged_fifo_for_equal_deadlines():
    jobs = burst(10)
    s = Scheduler(Settings(batch_order="edf"), FixedEstimator(), clock=Clock())
    for j in jobs:
        s.submit(j)
    order = [s.next_job(0, timeout=0).seq for _ in jobs]
    assert order == list(range(1, 11))


def test_fast_jobs_still_go_first_under_deadline_count():
    clock = Clock()
    s = Scheduler(Settings(batch_order="deadline_count"), FixedEstimator(), clock=clock)
    s.submit(make_job(tier=Tier.BATCH, seq=1, deadline=360.0, est_total_s=5.0))
    s.submit(make_job(tier=Tier.FAST, seq=2, deadline=60.0, est_total_s=5.0))
    assert s.next_job(0, timeout=0).tier is Tier.FAST


def test_running_work_delays_the_start_estimate():
    """Jobs already running count as committed capacity (so feasibility is not overestimated)."""
    clock = Clock()
    s = Scheduler(Settings(num_workers=1, batch_order="deadline_count", max_queue_wait_s=1e9), FixedEstimator(),
                  clock=clock)
    big = make_job(tier=Tier.BATCH, seq=1, deadline=100.0, est_total_s=90.0)
    s.submit(big)
    assert s.next_job(0, timeout=0) is big  # now running: 90 s of work ahead
    a = make_job(tier=Tier.BATCH, seq=2, deadline=100.0, est_total_s=20.0)  # cannot make it any more
    b = make_job(tier=Tier.BATCH, seq=3, deadline=200.0, est_total_s=50.0)  # can, if it goes first
    s.submit(a)
    s.submit(b)
    assert s.next_job(0, timeout=0) is b
    assert s.stats()["running"] == 2


def test_pool_order_under_deadline_count_is_shortest_first_for_equal_deadlines():
    s = Scheduler(Settings(batch_order="deadline_count"), FixedEstimator(), clock=Clock())
    jobs = [make_job(tier=Tier.BATCH, seq=i, deadline=360.0, est_total_s=w) for i, w in enumerate([30, 5, 12], 1)]
    assert s.pool_order(jobs) == ["job_2", "job_3", "job_1"]
    s2 = Scheduler(Settings(batch_order="edf"), FixedEstimator(), clock=Clock())
    assert s2.pool_order(jobs) == ["job_1", "job_3", "job_2"]  # Phase 4: least slack = most work first
