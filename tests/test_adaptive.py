"""Phase 5 adaptive single/shared execution (CPU, exact arithmetic where it matters).

The share policy only changes *which rows go into which physical pass*. The
exact fake backend proves that every job's committed gradients and parameters
still equal its solo reference exactly, whatever mix of shared and single
passes the policy chose, including switching mid-job.
"""

from __future__ import annotations

import random

import pytest

from src.core.config import Settings
from src.core.jobs import Tier
from src.engine.shared_plan import Candidate, PassCostModel, PendingRow, SharePolicy, plan_batch
from src.scheduler.estimator import LinearWorkEstimator
from src.scheduler.scheduler import Scheduler
from src.workers.pool_worker import PoolAdmissionView, shareable
from tests.fakes_shared import encoded_rows
from tests.helpers import make_job
from tests.test_shared_core import Harness


def cand(key, lengths):
    return Candidate(key, tuple(PendingRow(i, n) for i, n in enumerate(lengths)))


# ------------------------------------------------------------------ planner rule
def test_greedy_is_unchanged_without_a_policy():
    cands = [cand("a", [100, 90]), cand("b", [50] * 10)]
    plan = plan_batch(cands, 2048)
    assert [s.rows for s in plan.segments] == [2, 10] and plan.share_rejected_rows == 0


def test_small_overhead_dominated_passes_are_shared():
    # leader 2 x 100 padded = 200; overhead 1000; slowdown 0.5 -> limit 1.5 * 1200 - 1000 = 800
    pol = SharePolicy(overhead_tokens=1000, max_leader_slowdown=0.5)
    plan = plan_batch([cand("a", [100, 90]), cand("b", [50] * 10)], 2048, share=pol)
    assert plan.keys == ("a", "b")
    assert plan.padded_tokens <= 800
    assert [s.rows for s in plan.segments] == [2, 6]  # 8 rows x width 100 = 800
    assert plan.share_rejected_rows == 4


def test_large_passes_are_not_shared():
    pol = SharePolicy(overhead_tokens=100, max_leader_slowdown=0.5)
    # leader fills 1600 padded tokens; limit = 1.5 * 1700 - 100 = 2450 > budget, but
    # another job's row would need 4 x 400 + ... : rows of b only fit while total <= 2048
    plan = plan_batch([cand("a", [400] * 4), cand("b", [400] * 3)], 2048, share=pol)
    assert [s.rows for s in plan.segments] == [4, 1]
    pol0 = SharePolicy(overhead_tokens=100, max_leader_slowdown=0.0)  # never slow the leader down
    plan0 = plan_batch([cand("a", [400] * 4), cand("b", [400] * 3)], 2048, share=pol0)
    assert plan0.keys == ("a",) and plan0.share_rejected_rows == 3  # each of b's rows would have fit


def test_a_long_follower_row_that_widens_the_pass_is_rejected():
    pol = SharePolicy(overhead_tokens=500, max_leader_slowdown=0.5)
    # leader 4 x 64 = 256; limit = 1.5 * 756 - 500 = 634; a 600-token row would make 5 x 600 = 3000
    plan = plan_batch([cand("a", [64] * 4), cand("b", [600, 60])], 4096, share=pol)
    assert plan.segment("b").lengths == (60,)  # the short row joins, the long one waits
    assert plan.width == 64


def test_the_leader_always_progresses():
    pol = SharePolicy(overhead_tokens=0, max_leader_slowdown=0.0)
    plan = plan_batch([cand("a", [5000]), cand("b", [10])], 2048, share=pol)
    assert plan.keys == ("a",) and plan.rows == 1


# ------------------------------------------------------------------ cost model
def test_cost_model_recovers_the_overhead_from_pass_times():
    m = PassCostModel(prior_overhead_tokens=1024)
    rng = random.Random(0)
    for _ in range(64):
        x = rng.randint(100, 2048)
        m.observe(x, 0.040 + 2.0e-5 * x)  # 40 ms fixed + 20 us per padded token
    assert m.overhead_tokens() == pytest.approx(2000.0, rel=1e-6)


def test_cost_model_falls_back_to_the_prior():
    m = PassCostModel(prior_overhead_tokens=777)
    assert m.overhead_tokens() == 777  # no data
    for _ in range(50):
        m.observe(1024, 0.05)  # all passes the same size: intercept not identifiable
    assert m.overhead_tokens() == 777
    m2 = PassCostModel(prior_overhead_tokens=5)
    for i in range(50):
        m2.observe(100 + i, 1.0 - 0.001 * i)  # negative slope: nonsense, keep the prior
    assert m2.overhead_tokens() == 5
    m3 = PassCostModel(prior_overhead_tokens=5, max_overhead_tokens=3000)
    for i in range(50):
        m3.observe(100 + i, 10.0 + 1e-6 * i)
    assert m3.overhead_tokens() == 3000  # clamped
    with pytest.raises(ValueError):
        PassCostModel(1, decay=0)


# ------------------------------------------------------------------ exactness under adaptive passes
@pytest.mark.parametrize("seed", range(6))
def test_adaptive_sharing_keeps_every_job_exactly_equal_to_its_solo_reference(seed):
    rng = random.Random(seed)
    h = Harness(token_budget=256, share_policy="adaptive", max_leader_slowdown=rng.choice([0.0, 0.5, 2.0]),
                overhead_tokens=rng.choice([0, 64, 512]), cost_learning=False, starvation_passes=5)
    keys = []
    for j in range(4):
        n = rng.randint(3, 12)
        lengths = [rng.randint(4, 60) for _ in range(rng.randint(1, 4))]
        enc = encoded_rows(n, start_id=1000 * (j + 1), lengths=lengths)
        h.add(f"j{j}", enc, bs=rng.randint(1, 5), epochs=rng.randint(1, 2), seed=seed * 10 + j)
        keys.append(f"j{j}")
    reps = h.run(order=keys)
    for k in keys:
        h.assert_exact(k)
    shared = sum(1 for r in reps for p in r.plans if len(p.segments) > 1)
    single = sum(1 for r in reps for p in r.plans if len(p.segments) == 1)
    assert shared + single == h.core.stats.backward_passes


def test_a_job_switches_between_shared_and_single_passes_and_stays_exact():
    """Job b shares passes while a is small, runs alone after a ends: one job, both modes."""
    h = Harness(token_budget=400, share_policy="adaptive", max_leader_slowdown=1.0, overhead_tokens=200,
                cost_learning=False)
    h.add("a", encoded_rows(4, start_id=1, lengths=[20]), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(12, start_id=500, lengths=[20, 30]), bs=3, epochs=2, seed=2)
    reps = h.run(order=["a", "b"])
    modes = [len(p.segments) for r in reps for p in r.plans if "b" in p.keys]
    assert 2 in modes and 1 in modes
    h.assert_exact("a")
    h.assert_exact("b")


def test_starved_jobs_lead_after_the_configured_number_of_passes():
    # slowdown 0 and no overhead: followers are never added, so b idles while a runs.
    h = Harness(token_budget=64, share_policy="adaptive", max_leader_slowdown=0.0, overhead_tokens=0,
                cost_learning=False, starvation_passes=3)
    h.add("a", encoded_rows(40, start_id=1, lengths=[30]), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(4, start_id=900, lengths=[30]), bs=2, epochs=1, seed=2)
    reps = [h.step(order=["a", "b"]) for _ in range(5)]
    led = [r.plans[0].segments[0].key for r in reps]
    assert led[:3] == ["a", "a", "a"] and "b" in led[3:]
    assert h.core.stats.starvation_promotions >= 1
    h.run(order=["a", "b"])
    h.assert_exact("a")
    h.assert_exact("b")


def test_core_learns_the_overhead_from_measured_pass_times():
    clock = {"t": 0.0}
    h = Harness(token_budget=512, share_policy="adaptive", overhead_tokens=1, cost_learning=True)
    h.core._clock = lambda: clock["t"]
    real = h.backend.run_pass

    def timed(batch):
        clock["t"] += 0.05 + 1e-4 * sum(len(s.rows) for s in batch.segments) * batch.width
        return real(batch)

    h.backend.run_pass = timed
    for j in range(3):
        h.add(f"j{j}", encoded_rows(30, start_id=100 * (j + 1), lengths=[10, 40, 90]), bs=4, epochs=1, seed=j)
    h.run(order=["j0", "j1", "j2"])
    assert h.core.share_stats()["overhead_tokens_estimate"] == pytest.approx(500.0, rel=1e-3)


def test_invalid_core_config():
    from src.engine.shared_core import CoreConfig

    with pytest.raises(ValueError):
        CoreConfig(share_policy="sometimes")
    with pytest.raises(ValueError):
        CoreConfig(max_leader_slowdown=-1)


# ------------------------------------------------------------------ adaptive admission
class Session:
    def __init__(self, jobs):
        self.jobs = list(jobs)

    def __len__(self):
        return len(self.jobs)

    def remaining_tokens(self):
        return 0

    def active_jobs(self):
        return self.jobs

    def fits(self, job, pending):
        return True


def small(seq, tier=Tier.BATCH):
    j = make_job(seq=seq, tier=tier, deadline=360.0)
    j.est_step_tokens = 256
    return j


def large(seq, tier=Tier.BATCH):
    j = make_job(seq=seq, tier=tier, deadline=360.0)
    j.est_step_tokens = 8192
    return j


def view(jobs, **kw):
    s = Settings(share_policy="adaptive", share_max_step_tokens=1024, max_active_adapters=4, **kw)
    return PoolAdmissionView(Session(jobs), s, LinearWorkEstimator(s))


def test_shareable_threshold():
    s = Settings(share_max_step_tokens=1024)
    assert shareable(small(1), s) and not shareable(large(2), s)
    assert not shareable(make_job(), s)  # unknown size (0) never counts as small


def test_empty_pool_admits_anything():
    assert view([]).slot_reason(large(1), []) is None


def test_large_batch_jobs_do_not_join_busy_pools_and_small_ones_do():
    v = view([small(1)])
    assert v.slot_reason(large(2), []) == "not_shareable"
    assert v.slot_reason(small(3), []) is None
    assert view([large(1)]).slot_reason(small(2), []) == "not_shareable"


def test_fast_jobs_keep_the_fast_slot_under_adaptive():
    v = view([large(1), large(2), large(3), large(4)])
    assert v.slot_reason(large(5, Tier.FAST), []) is None
    assert v.slot_reason(large(6, Tier.BATCH), []) == "slots"


def test_greedy_policy_admission_is_unchanged():
    s = Settings(share_policy="greedy", max_active_adapters=2)
    v = PoolAdmissionView(Session([large(1)]), s, LinearWorkEstimator(s))
    assert v.has_slot(large(2), [])
    assert not v.has_slot(large(3), [large(2)])


def test_batch_jobs_never_overtake_a_waiting_large_job():
    """A large head blocks later batch admissions on a busy GPU, so that pool drains for it."""
    clock = {"t": 0.0}
    s = Settings(share_policy="adaptive", share_max_step_tokens=1024, max_active_adapters=4, num_workers=1,
                 batch_order="edf")
    sch = Scheduler(s, LinearWorkEstimator(s), clock=lambda: clock["t"])
    big, tiny = large(1), small(2)
    sch.submit(big)
    sch.submit(tiny)
    busy = PoolAdmissionView(Session([small(9)]), s, LinearWorkEstimator(s))
    assert sch.admit(0, busy, timeout=0) == []
    assert sch.stats()["deferrals"] == {"not_shareable": 1, "behind_large": 1}
    idle = PoolAdmissionView(Session([]), s, LinearWorkEstimator(s))
    assert sch.admit(0, idle, timeout=0)[0] is big
