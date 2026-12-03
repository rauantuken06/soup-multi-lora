"""Step planning, microbatching, token-weighted accumulation, resume cursors."""

from __future__ import annotations

import math
import random

import pytest

from src.engine.batching import (
    StepPlan,
    TrainCursor,
    accumulate_token_weighted,
    epoch_orders,
    split_microbatches,
)


# Logical optimizer-step counting -------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 7, 31, 32, 33, 64, 160, 320])
@pytest.mark.parametrize("bs", [1, 2, 3, 8, 16])
@pytest.mark.parametrize("epochs", [1, 2])
def test_plan_covers_every_example_each_epoch(n, bs, epochs):
    plan = StepPlan(n=n, batch_size=bs, epochs=epochs, seed=123)
    assert plan.total_steps == math.ceil(n / bs) * epochs
    steps = list(plan.remaining(TrainCursor()))
    assert len(steps) == plan.total_steps
    per_epoch = math.ceil(n / bs)
    for e in range(epochs):
        chunk = steps[e * per_epoch : (e + 1) * per_epoch]
        seen = [i for _, idx in chunk for i in idx]
        assert sorted(seen) == list(range(n))  # every example exactly once
        sizes = [len(idx) for _, idx in chunk]
        assert all(s == bs for s in sizes[:-1])
        assert sizes[-1] == n - bs * (per_epoch - 1)  # remainder step is trained
    assert [c.done_steps for c, _ in steps] == list(range(plan.total_steps))


def test_orders_depend_only_on_seed():
    random.seed(1)
    a = epoch_orders(50, 2, seed=7)
    random.seed(999)
    random.random()
    b = epoch_orders(50, 2, seed=7)
    assert a == b
    assert epoch_orders(50, 2, seed=8) != a
    assert a[0] != a[1]  # each epoch reshuffled


def test_invalid_plans_rejected():
    with pytest.raises(ValueError):
        StepPlan(n=0, batch_size=1, epochs=1, seed=0)
    with pytest.raises(ValueError):
        StepPlan(n=5, batch_size=0, epochs=1, seed=0)
    plan = StepPlan(n=2, batch_size=2, epochs=1, seed=0)
    with pytest.raises(IndexError):
        plan.step_indices(TrainCursor(epoch=1, step_in_epoch=0, done_steps=1))


# Resume-state bookkeeping --------------------------------------------------------
@pytest.mark.parametrize("pause_at", [1, 3, 4, 5, 9])
def test_resume_continues_exactly(pause_at):
    full = [idx for _, idx in StepPlan(n=17, batch_size=4, epochs=2, seed=5).remaining(TrainCursor())]
    plan = StepPlan(n=17, batch_size=4, epochs=2, seed=5)
    cursor = TrainCursor()
    first = []
    for _ in range(pause_at):
        first.append(plan.step_indices(cursor))
        cursor = plan.advance(cursor)
    saved = TrainCursor(**vars(cursor))  # what a paused job keeps
    resumed = [idx for _, idx in plan.remaining(saved)]
    assert first + resumed == full
    assert saved.done_steps == pause_at
    assert saved.epoch == pause_at // plan.steps_per_epoch


def test_cursor_epoch_rollover():
    plan = StepPlan(n=5, batch_size=2, epochs=2, seed=0)  # 3 steps per epoch
    c = TrainCursor()
    for _ in range(3):
        c = plan.advance(c)
    assert (c.epoch, c.step_in_epoch, c.done_steps) == (1, 0, 3)


# Microbatch splitting -------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_microbatches_respect_budget_and_cover_rows(seed):
    rng = random.Random(seed)
    lengths = [rng.randint(5, 1024) for _ in range(rng.randint(1, 16))]
    budget = 2048
    groups = split_microbatches(lengths, budget)
    flat = sorted(i for g in groups for i in g)
    assert flat == list(range(len(lengths)))
    for g in groups:
        assert len(g) == 1 or len(g) * max(lengths[i] for i in g) <= budget
    assert groups == split_microbatches(lengths, budget)  # deterministic


def test_microbatch_examples():
    assert split_microbatches([1024] * 4, 2048) == [[0, 1], [2, 3]]
    assert split_microbatches([3000, 10], 2048) == [[0], [1]]
    assert split_microbatches([100] * 16, 2048) == [list(range(16))]
    with pytest.raises(ValueError):
        split_microbatches([1], 0)


# Token-weighted accumulation ---------------------------------------------------------
class Val:
    """A scalar loss sum together with its gradient w.r.t. one parameter."""

    def __init__(self, value: float, grad: float) -> None:
        self.value, self.grad = value, grad

    def __add__(self, other: "Val") -> "Val":
        return Val(self.value + other.value, self.grad + other.grad)


def _token_loss(w: float, xs: list[float]) -> Val:
    return Val(sum((w - x) ** 2 for x in xs), sum(2 * (w - x) for x in xs))


def test_accumulation_equals_full_batch_token_mean():
    w = 0.3
    # Three microbatches with very different supervised-token counts.
    micro = [[1.0, 2.0], [0.5] * 9, [-3.0]]
    acc_grad = 0.0

    def backward(v: Val, weight: float) -> None:
        nonlocal acc_grad
        acc_grad += v.grad * weight

    total, n = accumulate_token_weighted(micro, len, lambda mb: _token_loss(w, mb), backward)
    all_tokens = [x for mb in micro for x in mb]
    full = _token_loss(w, all_tokens)
    assert n == len(all_tokens) == 12
    assert acc_grad == pytest.approx(full.grad / n)
    assert total.value / n == pytest.approx(full.value / n)

    # Averaging microbatch means equally gives a different (wrong) gradient.
    naive = sum(_token_loss(w, mb).grad / len(mb) for mb in micro) / len(micro)
    assert naive != pytest.approx(acc_grad)


def test_accumulation_independent_of_split():
    w = -1.2
    tokens = [0.1 * i for i in range(23)]
    grads = []
    for split in ([23], [1, 22], [5, 5, 13], [1] * 23):
        mbs, i = [], 0
        for k in split:
            mbs.append(tokens[i : i + k])
            i += k
        g = 0.0

        def backward(v: Val, weight: float) -> None:
            nonlocal g
            g += v.grad * weight

        accumulate_token_weighted(mbs, len, lambda mb: _token_loss(w, mb), backward)
        grads.append(g)
    assert all(x == pytest.approx(grads[0]) for x in grads)


def test_accumulation_rejects_step_without_targets():
    with pytest.raises(ValueError):
        accumulate_token_weighted([[]], len, lambda mb: Val(0, 0), lambda v, w: None)
