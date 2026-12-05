"""Training-engine contract.

An engine trains one LoRA adapter per job on a frozen base model. It must:

* write exactly ``adapter_config.json`` and ``adapter_model.safetensors``
  (PEFT-compatible) into ``ctx.output_dir``, or return them as a deferred
  ``TrainOutcome.export`` writer (asynchronous export);
* call ``ctx.report_step(done_steps, loss)`` after every optimizer step;
* check ``ctx.should_yield()`` only at optimizer-step boundaries and, if it
  chooses to yield, keep the job's full training state (LoRA weights, AdamW
  moments, RNG and data-order state) so a later ``train`` call resumes
  exactly, then return ``TrainOutcome(paused=True)``;
* never reuse weights, optimizer state or results across jobs.

The worker, not the engine, packages the archive and marks the job done.
See AGENTS.md / docs/requirements.md for the numerical training contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from src.core.jobs import Job

ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"
ADAPTER_FILE_NAMES = (ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME)


@dataclass(frozen=True)
class TrainContext:
    worker_id: int
    device: str
    output_dir: Path
    report_step: Callable[[int, Optional[float]], None]
    should_yield: Callable[[], bool]


@dataclass(frozen=True)
class TrainOutcome:
    paused: bool = False
    # Optional deferred writer of the two PEFT files into a directory. An engine that
    # returns one has NOT written ``ctx.output_dir`` itself; the worker calls it (inline
    # or on its export thread) before packaging. It must hold CPU copies only.
    export: Optional[Callable[[Path], None]] = None
    # Unpadded tokens trained (all epochs); 0 = unknown. Feeds the work estimator.
    real_tokens: int = 0


class TrainingEngine(ABC):
    """Abstract engine. Implementations live in ``src/engine`` (production)
    or ``tests/`` (test-only fakes); fakes must never be importable from
    ``src``."""

    name: str = "abstract"

    @abstractmethod
    def is_ready(self) -> bool:
        """True only when the engine can really train (model loaded on every device)."""

    def start(self, devices: list[str]) -> None:  # noqa: B027 - optional hook
        """Load persistent resources (e.g. the frozen base model per GPU)."""

    def stop(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""

    @abstractmethod
    def train(self, job: Job, ctx: TrainContext) -> TrainOutcome:
        """Train (or resume) ``job``; see module docstring for obligations."""

    def stats(self) -> dict:
        """Aggregate, non-sensitive engine counters for /v1/stats."""
        return {}


class EngineUnavailable(RuntimeError):
    pass


class UnavailableEngine(TrainingEngine):
    """Production placeholder until the real GPU engine exists (Phase 2).

    It never reports ready and never produces adapters, so the service
    cannot claim readiness or emit fake artifacts in production.
    """

    name = "unavailable"

    def __init__(self, reason: str = "training engine not implemented") -> None:
        self.reason = reason

    def is_ready(self) -> bool:
        return False

    def train(self, job: Job, ctx: TrainContext) -> TrainOutcome:
        raise EngineUnavailable(self.reason)
