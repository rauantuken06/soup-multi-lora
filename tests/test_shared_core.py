"""Shared multi-adapter orchestrator: exact math, isolation and transactional recovery.

The numeric fake backend (tests/fakes_shared.py) uses exact rational arithmetic,
so every assertion about committed gradients and parameters is *exact equality*
with an independent per-job reference: no tolerance can hide a wrong
denominator, a dropped or duplicated row, or a neighbour leaking in.
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest

from src.engine.batching import StepPlan, TrainCursor, split_microbatches
from src.engine.shared_core import CoreConfig, ProgressState, SharedTrainerCore
from tests.fakes_shared import (
    DIM,
    LR,
    FakeSharedBackend,
    encoded_rows,
    initial_theta,
    reference_trajectory,
    row_grad,
)


class Harness:
    """Drives a core with the fake backend and records everything per job."""

    def __init__(self, **cfg) -> None:
        cfg.setdefault("min_retry_budget", min(8, cfg.get("token_budget", 2048)))
        self.backend = FakeSharedBackend()
        self.core = SharedTrainerCore(self.backend, CoreConfig(**cfg))
        self.specs: dict[str, tuple] = {}
        self.reports: dict[str, list] = {}
        self.final: dict[str, list[Fraction]] = {}
        self.commits: dict[str, list] = {}
        self.committed_rows: dict[str, list] = {}
        self.failed: dict[str, str] = {}

    def add(self, key, encoded, bs, epochs, seed, scale=2.0**16):
        self.specs[key] = (encoded, bs, epochs, seed)
        self.backend.create(key, seed)
        plan = StepPlan(len(encoded), bs, epochs, seed)
        self.reports[key] = []
        self.core.add_job(key, encoded, ProgressState(plan, TrainCursor(), scale),
                          lambda d, loss, k=key: self.reports[k].append((d, loss)))

    def step(self, order=()):
        rep = self.core.run_pass(order)
        for k in rep.finished:
            slot = self.backend.slots[k]
            self.final[k] = slot.theta
            self.commits[k] = slot.commits
            self.committed_rows[k] = slot.committed_rows
            self.core.remove(k)
        for k, reason in rep.failed:
            self.failed[k] = reason
        return rep

    def run(self, order=(), max_passes=5000):
        reps = []
        while len(self.core):
            reps.append(self.step(order))
            assert len(reps) < max_passes, "no forward progress"
        return reps

    def assert_exact(self, key):
        encoded, bs, epochs, seed = self.specs[key]
        theta, losses, grads = reference_trajectory(encoded, bs, epochs, seed)
        assert self.commits[key] == grads, f"{key}: committed step gradients differ from the reference"
        assert self.final[key] == theta
        assert [d for d, _ in self.reports[key]] == list(range(1, len(grads) + 1))
        assert [l for _, l in self.reports[key]] == pytest.approx(losses, rel=1e-12)
        # Every row of every step exactly once, and only rows of that step.
        plan = StepPlan(len(encoded), bs, epochs, seed)
        expected = [sorted(encoded[i].input_ids for i in idx) for _, idx in plan.remaining(TrainCursor())]
        assert self.committed_rows[key] == expected


# Exact single-job semantics ----------------------------------------------------------------
@pytest.mark.parametrize("budget", [32, 100, 2048])
def test_single_job_exact_with_partial_accumulation(budget):
    h = Harness(token_budget=budget, min_retry_budget=min(16, budget))
    enc = encoded_rows(10)
    h.add("a", enc, bs=4, epochs=2, seed=3)
    reps = h.run()
    h.assert_exact("a")
    # One physical pass per Phase 2 microbatch.
    plan = StepPlan(10, 4, 2, 3)
    expected = sum(len(split_microbatches([enc[i].length for i in idx], budget))
                   for _, idx in plan.remaining(TrainCursor()))
    assert h.backend.pass_no == expected == len(reps)
    assert h.core.stats.logical_steps == math.ceil(10 / 4) * 2


def test_remainder_step_and_total_steps():
    h = Harness()
    h.add("a", encoded_rows(33), bs=16, epochs=1, seed=1)  # steps of 16, 16, 1
    h.run()
    h.assert_exact("a")
    assert [len(r) for r in h.committed_rows["a"]] == [16, 16, 1]


# Shared passes: isolation and per-job normalization ------------------------------------------
def heterogeneous(h: Harness):
    h.add("a", encoded_rows(10, start_id=100, lengths=[12, 40, 7]), bs=4, epochs=2, seed=11)
    h.add("b", encoded_rows(7, start_id=200, lengths=[30, 5]), bs=2, epochs=1, seed=22)
    h.add("c", encoded_rows(17, start_id=300, lengths=[64, 9, 18, 3]), bs=16, epochs=2, seed=33)
    h.add("d", encoded_rows(3, start_id=400, lengths=[8]), bs=1, epochs=2, seed=44)


@pytest.mark.parametrize("budget", [64, 256, 2048])
def test_shared_training_is_exactly_independent_per_job(budget):
    h = Harness(token_budget=budget, min_retry_budget=16)
    heterogeneous(h)
    h.run()
    for k in "abcd":
        h.assert_exact(k)
    s = h.core.stats
    assert s.multi_job_passes > 0 and s.max_jobs_per_pass >= 2
    assert s.backward_passes == s.forward_passes  # no failures injected


def test_sharing_reduces_physical_passes():
    solo = 0
    for key, args in {"a": (encoded_rows(8, start_id=1, lengths=[20]), 1, 2, 1),
                      "b": (encoded_rows(8, start_id=50, lengths=[25]), 2, 1, 2),
                      "c": (encoded_rows(8, start_id=90, lengths=[15]), 1, 1, 3)}.items():
        h = Harness(token_budget=512)
        h.add(key, *args)
        h.run()
        solo += h.backend.pass_no
    h = Harness(token_budget=512)
    h.add("a", encoded_rows(8, start_id=1, lengths=[20]), 1, 2, 1)
    h.add("b", encoded_rows(8, start_id=50, lengths=[25]), 2, 1, 2)
    h.add("c", encoded_rows(8, start_id=90, lengths=[15]), 1, 1, 3)
    h.run()
    for k in "abc":
        h.assert_exact(k)
    assert h.backend.pass_no < solo
    assert h.backend.pass_no == 16  # bounded by the longest job (16 steps), not the sum (36)


def test_each_job_normalized_by_its_own_step_tokens():
    """The denominator of every segment is that job's whole-step token count."""
    h = Harness(token_budget=64)
    heterogeneous(h)
    seen = []
    orig = h.backend.run_pass

    def spy(batch):
        for seg in batch.segments:
            job = h.core.job(seg.key)
            assert seg.step_targets == job.step_targets
            assert seg.step_targets == sum(job.encoded[i].n_targets for i in job.step_idx)
            seen.append(seg.step_targets)
        return orig(batch)

    h.backend.run_pass = spy
    h.run()
    assert len(set(seen)) > 3


class GlobalDenominatorBackend(FakeSharedBackend):
    """Deliberately wrong: divides every job by the pass's combined token count."""

    def run_pass(self, batch):
        total = sum(seg.step_targets for seg in batch.segments)
        from dataclasses import replace

        return super().run_pass(replace(batch, segments=tuple(replace(s, step_targets=total) for s in batch.segments)))


class MeanOfMicrobatchMeansBackend(FakeSharedBackend):
    """Deliberately wrong: normalizes each pass by its own token count (mean of means)."""

    def run_pass(self, batch):
        from dataclasses import replace

        segs = tuple(replace(s, step_targets=sum(r.n_targets for r in s.rows)) for s in batch.segments)
        return super().run_pass(replace(batch, segments=segs))


@pytest.mark.parametrize("broken", [GlobalDenominatorBackend, MeanOfMicrobatchMeansBackend])
def test_reference_check_detects_wrong_normalization(broken):
    h = Harness(token_budget=64)
    h.backend = broken()
    h.core = SharedTrainerCore(h.backend, CoreConfig(token_budget=64, min_retry_budget=16))
    heterogeneous(h)
    h.run()
    mismatched = [k for k in "abcd" if h.commits[k] != reference_trajectory(*h.specs[k])[2]]
    assert mismatched, "the exactness check must catch a wrong normalization"


def test_wrong_target_count_from_backend_is_never_committed():
    h = Harness()
    h.add("a", encoded_rows(4), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(4, start_id=50), bs=2, epochs=1, seed=2)
    h.backend.miscount_targets = {"a"}
    h.core.cfg = CoreConfig(single_job_fallback=True)
    h.run()
    assert h.failed == {"a": "RuntimeError"}
    h.assert_exact("b")


# Overflow handling ---------------------------------------------------------------------------
@pytest.mark.parametrize("policy", ["isolate", "replay"])
def test_overflow_of_one_job_never_duplicates_or_drops_neighbour_rows(policy):
    h = Harness(token_budget=64, min_retry_budget=16, overflow_policy=policy)
    heterogeneous(h)
    h.backend.overflow = lambda n, key, batch: key == "c" and n in (2, 3, 7) or key == "a" and n == 5
    h.run()
    for k in "abcd":
        h.assert_exact(k)  # includes "every row exactly once per step"
    assert h.core.stats.overflow_events >= 3
    if policy == "replay":
        assert h.core.stats.replayed_passes >= 3


def test_overflow_halves_only_the_overflowing_jobs_scale():
    h = Harness(token_budget=4096)
    h.add("a", encoded_rows(4), bs=4, epochs=1, seed=1)
    h.add("b", encoded_rows(4, start_id=50), bs=4, epochs=1, seed=2)
    h.add("c", encoded_rows(8, start_id=90), bs=4, epochs=1, seed=3)
    h.backend.overflow = lambda n, key, batch: key == "a" and n == 1
    rep = h.step()
    assert rep.overflowed == ["a"] and set(rep.committed) == {"b", "c"}
    assert h.core.job("a").state.loss_scale == 2.0**15
    assert h.core.job("c").state.loss_scale == 2.0**16
    assert h.core.job("a").overflow_retries == 1
    h.run()
    for k in "abc":
        h.assert_exact(k)


def test_isolate_keeps_valid_partial_accumulation_of_the_overflowing_job():
    h = Harness(token_budget=10, min_retry_budget=8)
    h.add("a", encoded_rows(4, lengths=[10]), bs=4, epochs=1, seed=1)  # 4 rows of 10: one row per pass
    h.backend.overflow = lambda n, key, batch: n == 3
    h.run()
    h.assert_exact("a")
    # 4 microbatches, the third overflowed and was recomputed alone: 5 passes, earlier ones kept.
    assert h.backend.pass_no == 5


def test_overflow_at_minimum_scale_fails_only_that_job():
    h = Harness()
    h.add("a", encoded_rows(4), bs=2, epochs=1, seed=1, scale=4.0)
    h.add("b", encoded_rows(4, start_id=50), bs=2, epochs=1, seed=2)
    h.backend.overflow = lambda n, key, batch: key == "a"
    h.run()
    assert h.failed == {"a": "GradientOverflowError"}
    assert h.reports["a"] == []  # no step was applied or skipped silently
    h.assert_exact("b")


def test_non_finite_loss_fails_only_that_job():
    h = Harness()
    h.add("a", encoded_rows(6), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(6, start_id=50), bs=2, epochs=1, seed=2)
    h.backend.nan_loss = lambda n, key, batch: key == "a" and n == 2
    h.run()
    assert h.failed == {"a": "NonFiniteLossError"}
    assert [d for d, _ in h.reports["a"]] == [1]
    h.assert_exact("b")
    assert "a" in h.backend.released


# OOM handling ---------------------------------------------------------------------------------
def test_oom_retries_with_smaller_budget_and_stays_exact():
    h = Harness(token_budget=1024, min_retry_budget=32, oom_cooldown_passes=3)
    heterogeneous(h)
    h.backend.oom = lambda n, batch: batch.width * sum(len(s.rows) for s in batch.segments) > 200
    h.run()
    for k in "abcd":
        h.assert_exact(k)
    assert h.core.stats.oom_events > 0 and h.backend.aborts == h.core.stats.oom_events
    # every oversized pass raised (and was retried smaller); only passes <= 200 tokens succeeded
    oversized = [b for b in h.backend.passes if b.width * sum(len(s.rows) for s in b.segments) > 200]
    assert len(oversized) == h.core.stats.oom_events
    assert h.core.effective_budget() <= 1024


def test_reduced_budget_is_restored_after_cooldown():
    h = Harness(token_budget=1024, min_retry_budget=32, oom_cooldown_passes=2)
    h.add("a", encoded_rows(40, lengths=[20]), bs=40, epochs=1, seed=1)
    h.backend.oom = lambda n, batch: n == 1
    h.step()
    assert h.core.effective_budget() < 1024
    h.step()
    h.step()
    assert h.core.effective_budget() == 1024


def test_persistent_oom_on_a_single_row_fails_only_that_job():
    h = Harness(token_budget=2048, min_retry_budget=64, max_oom_retries=2)
    h.add("big", encoded_rows(2, lengths=[500]), bs=2, epochs=1, seed=1)
    h.add("small", encoded_rows(4, start_id=50, lengths=[10]), bs=2, epochs=1, seed=2)
    h.backend.oom = lambda n, batch: any(len(r.input_ids) >= 500 for s in batch.segments for r in s.rows)
    h.run(order=["big", "small"])
    assert h.failed == {"big": "OutOfMemoryError"}
    h.assert_exact("small")


def test_oom_retries_are_bounded():
    h = Harness(token_budget=2048, min_retry_budget=1, max_oom_retries=3)
    h.add("a", encoded_rows(16, lengths=[100]), bs=16, epochs=1, seed=1)
    h.backend.oom = lambda n, batch: True
    rep = h.step()
    assert rep.failed == [("a", "OutOfMemoryError")]
    assert rep.oom_retries <= 3 + 2


# Unexpected errors: single-adapter fallback ------------------------------------------------------
def test_unexpected_error_falls_back_to_solo_passes():
    h = Harness()
    h.add("a", encoded_rows(6), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(6, start_id=50), bs=2, epochs=1, seed=2)
    h.add("bad", encoded_rows(6, start_id=90), bs=2, epochs=1, seed=3)
    h.backend.error = lambda n, batch: any(s.key == "bad" for s in batch.segments)
    reps = h.run()
    assert h.failed == {"bad": "RuntimeError"}
    for k in "ab":
        h.assert_exact(k)
    assert reps[0].fallback and h.core.stats.fallback_events == 1


def test_without_fallback_an_error_fails_every_participant():
    h = Harness(single_job_fallback=False)
    h.add("a", encoded_rows(4), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(4, start_id=50), bs=2, epochs=1, seed=2)
    h.backend.error = lambda n, batch: n == 1
    h.run()
    assert set(h.failed) == {"a", "b"}
    assert h.backend.slots == {}


# Commit boundaries ----------------------------------------------------------------------------------
def test_failed_commit_fails_that_job_and_spares_neighbours():
    h = Harness()
    h.add("a", encoded_rows(4), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(4, start_id=50), bs=2, epochs=1, seed=2)
    h.backend.commit_error = {"a"}
    h.run()
    assert h.failed == {"a": "OutOfMemoryError"} and h.reports["a"] == []
    h.assert_exact("b")


def test_crashing_commit_fails_all_jobs_being_committed():
    h = Harness()
    h.add("a", encoded_rows(4), bs=2, epochs=1, seed=1)
    h.add("b", encoded_rows(4, start_id=50), bs=2, epochs=1, seed=2)
    h.backend.commit_raises = True
    h.step()
    assert set(h.failed) == {"a", "b"} and not len(h.core)


def test_done_steps_advance_only_after_commit_and_never_mix_steps():
    h = Harness(token_budget=30, min_retry_budget=8)
    h.add("a", encoded_rows(6, lengths=[10]), bs=3, epochs=1, seed=5)
    rep = h.step()  # 3 rows of 10 -> 3*10 = 30 fits: whole step 1
    assert rep.committed == ["a"] and h.reports["a"][-1][0] == 1
    h.core.cfg = CoreConfig(token_budget=20, min_retry_budget=8)
    rep = h.step()  # 2 rows of step 2: partial, no commit
    assert rep.committed == [] and len(h.reports["a"]) == 1
    assert h.core.job("a").has_partial and not h.core.can_suspend("a")
    rep = h.step()
    assert rep.committed == ["a"] and rep.finished == ["a"]
    h.assert_exact("a")


def test_report_failure_fails_the_job():
    h = Harness()
    h.add("a", encoded_rows(4), bs=2, epochs=1, seed=1)

    def boom(d, loss):
        raise RuntimeError("job was cancelled")

    h.core.job("a").report = boom
    h.step()
    assert h.failed == {"a": "RuntimeError"}


# Suspension at committed boundaries ---------------------------------------------------------------
def test_detach_and_resume_at_step_boundary_is_exact():
    h = Harness(token_budget=2048)
    enc = encoded_rows(9)
    h.add("a", enc, bs=2, epochs=2, seed=7)
    h.add("b", encoded_rows(5, start_id=50), bs=1, epochs=1, seed=8)
    h.step()
    h.step()
    assert h.core.can_suspend("a")
    progress = h.core.detach("a")  # backend slot stays (the GPU backend moves it to CPU)
    assert "a" not in h.core and progress.cursor.done_steps == 2
    h.step()
    h.core.add_job("a", enc, progress, lambda d, loss: h.reports["a"].append((d, loss)))
    h.run()
    h.assert_exact("a")
    h.assert_exact("b")


def test_detach_refused_mid_step():
    h = Harness(token_budget=20, min_retry_budget=8)
    h.add("a", encoded_rows(4, lengths=[10]), bs=4, epochs=1, seed=1)
    h.step()
    with pytest.raises(RuntimeError):
        h.core.detach("a")


def test_add_job_validation():
    h = Harness()
    enc = encoded_rows(3)
    h.add("a", enc, bs=1, epochs=1, seed=1)
    with pytest.raises(ValueError):
        h.core.add_job("a", enc, ProgressState(StepPlan(3, 1, 1, 1), TrainCursor(), 1.0), lambda *_: None)
    with pytest.raises(ValueError):
        h.core.add_job("x", enc, ProgressState(StepPlan(4, 1, 1, 1), TrainCursor(), 1.0), lambda *_: None)
    with pytest.raises(ValueError):
        h.core.add_job("y", enc, ProgressState(StepPlan(3, 1, 1, 1), TrainCursor(1, 0, 3), 1.0), lambda *_: None)
    with pytest.raises(ValueError):
        CoreConfig(overflow_policy="skip")


# Ordering, determinism, randomized invariants ---------------------------------------------------------
def test_priority_order_gets_the_budget_first():
    h = Harness(token_budget=40)
    h.add("a", encoded_rows(4, lengths=[10]), bs=4, epochs=1, seed=1)
    h.add("b", encoded_rows(4, start_id=50, lengths=[10]), bs=4, epochs=1, seed=2)
    h.step(order=["b", "a"])
    assert [s.key for s in h.backend.passes[0].segments] == ["b"]


def test_runs_are_deterministic():
    def trace():
        h = Harness(token_budget=128, min_retry_budget=16)
        heterogeneous(h)
        h.backend.overflow = lambda n, key, batch: (n * 7 + len(key)) % 11 == 0
        h.run()
        return [(tuple(s.key for s in b.segments), tuple(len(s.rows) for s in b.segments)) for b in h.backend.passes]

    assert trace() == trace()


@pytest.mark.parametrize("seed", range(12))
def test_randomized_faults_keep_every_surviving_job_exact(seed):
    rng = random.Random(seed)
    h = Harness(token_budget=rng.choice([48, 128, 512]), min_retry_budget=8,
                overflow_policy=rng.choice(["isolate", "replay"]), max_oom_retries=3)
    keys = []
    for j in range(rng.randint(2, 5)):
        n = rng.randint(1, 12)
        key = f"j{j}"
        keys.append(key)
        h.add(key, encoded_rows(n, start_id=100 * (j + 1), lengths=[rng.randint(4, 40) for _ in range(3)]),
              bs=rng.randint(1, 6), epochs=rng.randint(1, 2), seed=rng.randrange(1000))
    h.backend.overflow = lambda n, key, batch: rng.random() < 0.08
    h.backend.oom = lambda n, batch: rng.random() < 0.05
    h.run(order=keys[::-1])
    for k in keys:
        if k not in h.failed:
            h.assert_exact(k)
    assert set(h.failed) | set(h.final) == set(keys)  # no job lost
    assert not h.backend.slots  # every slot released


def test_stats_describe_shared_execution():
    h = Harness(token_budget=2048)
    heterogeneous(h)
    h.run()
    d = h.core.stats.as_dict()
    assert d["multi_job_passes"] > 0 and d["mean_jobs_per_pass"] > 1
    assert 0.0 <= d["padding_ratio"] < 1.0
    assert d["logical_steps"] == sum(math.ceil(len(e) / bs) * ep for e, bs, ep, _ in h.specs.values())
    assert d["supervised_tokens"] == sum(
        sum(r.n_targets for r in e) * ep for e, bs, ep, _ in h.specs.values())


def test_reference_helper_is_sensitive_to_one_dropped_row():
    """Sanity of the test oracle itself: dropping a row changes the result."""
    enc = encoded_rows(5)
    theta = initial_theta(1)
    full = [sum((row_grad(r, theta)[d] for r in enc), Fraction(0)) for d in range(DIM)]
    part = [sum((row_grad(r, theta)[d] for r in enc[:-1]), Fraction(0)) for d in range(DIM)]
    assert full != part and LR > 0
