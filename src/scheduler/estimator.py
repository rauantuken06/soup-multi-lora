"""Work and deadline estimation.

Phase 1 uses a tokenizer-free linear model with *uncalibrated* constants from
``Settings``. It only feeds the service-side fast deadline and the scheduler's
urgency test; the official harness computes its own deadlines independently.

Phase 4 adds ``AdaptiveWorkEstimator``: workers report the wall time and real
(unpadded) tokens of every physical pass, and an exponential moving average of
the observed seconds per token rescales *remaining-work* estimates. It uses
only runtime measurements of this service; it never sees reference times,
future arrivals or harness data. Deadlines returned to clients keep the prior
estimate (they are informational; the harness computes its own).
"""

from __future__ import annotations

import threading
from typing import Iterable, Protocol

from src.core.config import Settings
from src.core.jobs import Example, Job, Tier, TrainConfig, compute_total_steps

# Rough characters-per-token for English text plus chat-template overhead.
CHARS_PER_TOKEN = 4.0
TEMPLATE_OVERHEAD_TOKENS = 16


def approx_tokens(example: Example, max_len: int) -> int:
    chars = len(example.instruction) + len(example.input) + len(example.output)
    return min(max_len, int(chars / CHARS_PER_TOKEN) + TEMPLATE_OVERHEAD_TOKENS)


def estimate_step_tokens(examples: Iterable[Example], train: TrainConfig) -> int:
    """Estimated padded tokens of one logical step: batch rows x the longest example."""
    examples = tuple(examples)
    if not examples:
        return 0
    longest = max(approx_tokens(e, train.max_len) for e in examples)
    return min(train.batch_size, len(examples)) * longest


class WorkEstimator(Protocol):
    def estimate_total_seconds(self, examples: Iterable[Example], train: TrainConfig) -> float: ...

    def estimate_remaining_seconds(self, job: Job) -> float: ...

    def observe(self, real_tokens: int, seconds: float) -> None: ...

    def seconds_per_token(self) -> float: ...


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

    def observe(self, real_tokens: int, seconds: float) -> None:
        """The linear model ignores measurements."""

    def seconds_per_token(self) -> float:
        return self._s.est_token_cost_s


class AdaptiveWorkEstimator(LinearWorkEstimator):
    """Linear prior rescaled by the observed seconds per token (EMA, clamped)."""

    MIN_RATIO, MAX_RATIO = 0.02, 50.0

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._lock = threading.Lock()
        self._ratio = 1.0
        self.observations = 0

    @property
    def ratio(self) -> float:
        with self._lock:
            return self._ratio

    def observe(self, real_tokens: int, seconds: float) -> None:
        if real_tokens <= 0 or seconds <= 0 or self._s.est_token_cost_s <= 0:
            return
        sample = (seconds / real_tokens) / self._s.est_token_cost_s
        sample = min(self.MAX_RATIO, max(self.MIN_RATIO, sample))
        a = self._s.throughput_ema_alpha
        with self._lock:
            self._ratio = sample if self.observations == 0 else (1 - a) * self._ratio + a * sample
            self.observations += 1

    def seconds_per_token(self) -> float:
        return self._s.est_token_cost_s * self.ratio

    def estimate_remaining_seconds(self, job: Job) -> float:
        return super().estimate_remaining_seconds(job) * self.ratio


def compute_deadline(tier: Tier, arrival: float, est_total_s: float, settings: Settings) -> float:
    if tier is Tier.BATCH:
        return arrival + settings.batch_deadline_s
    return arrival + max(settings.fast_min_deadline_s, settings.fast_deadline_safety * est_total_s)
