"""Work and deadline estimation.

Phase 1 uses a tokenizer-free linear model with *uncalibrated* constants from
``Settings``. It only feeds the service-side fast deadline and the scheduler's
urgency test; the official harness computes its own deadlines independently.
Phase 2+ should calibrate these constants on Kaggle T4s (see hypotheses.md).
"""

from __future__ import annotations

from typing import Iterable, Protocol

from src.core.config import Settings
from src.core.jobs import Example, Job, Tier, TrainConfig, compute_total_steps

# Rough characters-per-token for English text plus chat-template overhead.
CHARS_PER_TOKEN = 4.0
TEMPLATE_OVERHEAD_TOKENS = 16


def approx_tokens(example: Example, max_len: int) -> int:
    chars = len(example.instruction) + len(example.input) + len(example.output)
    return min(max_len, int(chars / CHARS_PER_TOKEN) + TEMPLATE_OVERHEAD_TOKENS)


class WorkEstimator(Protocol):
    def estimate_total_seconds(self, examples: Iterable[Example], train: TrainConfig) -> float: ...

    def estimate_remaining_seconds(self, job: Job) -> float: ...


class LinearWorkEstimator:
    def __init__(self, settings: Settings) -> None:
        self._s = settings

    def estimate_total_seconds(self, examples: Iterable[Example], train: TrainConfig) -> float:
        examples = tuple(examples)
        tokens_per_epoch = sum(approx_tokens(e, train.max_len) for e in examples)
        steps = compute_total_steps(len(examples), train.batch_size, train.epochs)
        return (
            self._s.est_job_overhead_s
            + steps * self._s.est_step_overhead_s
            + tokens_per_epoch * train.epochs * self._s.est_token_cost_s
        )

    def estimate_remaining_seconds(self, job: Job) -> float:
        frac_left = 1.0 - job.done_steps / job.total_steps
        return job.est_total_s * frac_left


def compute_deadline(tier: Tier, arrival: float, est_total_s: float, settings: Settings) -> float:
    if tier is Tier.BATCH:
        return arrival + settings.batch_deadline_s
    return arrival + max(settings.fast_min_deadline_s, settings.fast_deadline_safety * est_total_s)
