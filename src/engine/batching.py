"""Optimizer-step planning, microbatching and resumable cursors (pure Python).

Semantics (brief §1.4):

* Each epoch visits every example exactly once in a per-job order derived
  only from the job's seed (``random.Random(seed)``; never the global RNG).
* An epoch is split into ``ceil(n / batch_size)`` logical steps; the last
  step takes the remainder. ``total_steps = ceil(n / batch_size) * epochs``.
* A logical step may be split into microbatches. Each microbatch contributes
  ``sum_of_token_losses / N_step`` to the objective, where ``N_step`` is the
  number of supervised (shifted) tokens in the *whole logical step*, so the
  accumulated gradient equals the gradient of the step's token-mean loss
  regardless of how the step is split. Averaging microbatch means equally
  would be wrong whenever their token counts differ.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Iterator, Sequence, TypeVar

T = TypeVar("T")


def epoch_orders(n: int, epochs: int, seed: int) -> list[list[int]]:
    if n <= 0 or epochs <= 0:
        raise ValueError("n and epochs must be positive")
    rng = random.Random(seed)
    return [rng.sample(range(n), n) for _ in range(epochs)]


@dataclass
class TrainCursor:
    """Position in the step plan; everything needed to resume exactly."""

    epoch: int = 0
    step_in_epoch: int = 0
    done_steps: int = 0


@dataclass
class StepPlan:
    n: int
    batch_size: int
    epochs: int
    seed: int
    orders: list[list[int]] = field(init=False)

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.orders = epoch_orders(self.n, self.epochs, self.seed)

    @property
    def steps_per_epoch(self) -> int:
        return math.ceil(self.n / self.batch_size)

    @property
    def total_steps(self) -> int:
        return self.steps_per_epoch * self.epochs

    def is_finished(self, cursor: TrainCursor) -> bool:
        return cursor.done_steps >= self.total_steps

    def step_indices(self, cursor: TrainCursor) -> list[int]:
        if self.is_finished(cursor):
            raise IndexError("plan already finished")
        start = cursor.step_in_epoch * self.batch_size
        return self.orders[cursor.epoch][start : start + self.batch_size]

    def advance(self, cursor: TrainCursor) -> TrainCursor:
        step, epoch = cursor.step_in_epoch + 1, cursor.epoch
        if step == self.steps_per_epoch:
            step, epoch = 0, epoch + 1
        return TrainCursor(epoch=epoch, step_in_epoch=step, done_steps=cursor.done_steps + 1)

    def remaining(self, cursor: TrainCursor) -> Iterator[tuple[TrainCursor, list[int]]]:
        """Yield (cursor_before_step, example_indices) until the plan ends."""
        while not self.is_finished(cursor):
            yield cursor, self.step_indices(cursor)
            cursor = self.advance(cursor)


def split_microbatches(lengths: Sequence[int], token_budget: int) -> list[list[int]]:
    """Group positions ``0..len(lengths)-1`` into microbatches.

    Each microbatch is right-padded to its longest row, so its cost is
    ``rows * max_len_in_microbatch``; rows are packed longest-first while that
    stays within ``token_budget``. A single row longer than the budget gets a
    microbatch of its own. Deterministic; every position appears exactly once.
    """
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    out: list[list[int]] = []
    current: list[int] = []
    for i in order:
        if current and (len(current) + 1) * lengths[current[0]] > token_budget:
            out.append(current)
            current = []
        current.append(i)
    if current:
        out.append(current)
    return out


def accumulate_token_weighted(
    microbatches: Sequence[T],
    targets_of: Callable[[T], int],
    forward_sum: Callable[[T], object],
    backward: Callable[[object, float], None],
) -> tuple[object, int]:
    """Run one logical step's microbatches with exact token weighting.

    ``forward_sum(mb)`` returns the *sum* of token losses of ``mb``;
    ``backward(loss_sum, weight)`` back-propagates ``loss_sum * weight`` with
    ``weight = 1 / N_step``. Returns ``(sum of loss sums, N_step)``; the step
    loss is their ratio. Framework-agnostic so the weighting can be tested
    without torch.
    """
    n_step = sum(targets_of(mb) for mb in microbatches)
    if n_step <= 0:
        raise ValueError("logical step has no supervised tokens")
    weight = 1.0 / n_step
    total = None
    for mb in microbatches:
        s = forward_sum(mb)
        backward(s, weight)
        total = s if total is None else total + s  # type: ignore[operator]
    return total, n_step
