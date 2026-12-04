"""Job domain model and thread-safe state machine.

State transitions (all others are rejected):

    queued  -> running | failed
    running -> queued (paused at an optimizer-step boundary) | done | failed
    done, failed: terminal

A job only becomes ``done`` once its adapter archive exists on disk (it is
written atomically by ``src.adapters.export`` before ``mark_done`` is called)
and all optimizer steps have been reported.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Optional


class Tier(str, Enum):
    FAST = "fast"
    BATCH = "batch"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


_ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.FAILED}),
    JobStatus.RUNNING: frozenset({JobStatus.QUEUED, JobStatus.DONE, JobStatus.FAILED}),
    JobStatus.DONE: frozenset(),
    JobStatus.FAILED: frozenset(),
}


class InvalidTransition(RuntimeError):
    """Raised when a state transition is not permitted."""


@dataclass(frozen=True)
class LoraConfig:
    r: int
    alpha: int
    targets: tuple[str, ...]


@dataclass(frozen=True)
class TrainConfig:
    lr: float
    epochs: int
    batch_size: int
    max_len: int
    seed: int


@dataclass(frozen=True)
class Example:
    instruction: str
    input: str
    output: str


def compute_total_steps(num_examples: int, batch_size: int, epochs: int) -> int:
    """Optimizer steps = ceil(num_examples / batch_size) * epochs."""
    if num_examples <= 0 or batch_size <= 0 or epochs <= 0:
        raise ValueError("num_examples, batch_size and epochs must be positive")
    return math.ceil(num_examples / batch_size) * epochs


@dataclass(frozen=True)
class JobSnapshot:
    """Immutable, consistent view of a job's public status."""

    status: JobStatus
    done_steps: int
    total_steps: int
    loss: Optional[float]
    done_at: Optional[float]


class Job:
    """A single training job. Mutable fields are guarded by ``self._lock``."""

    def __init__(
        self,
        *,
        job_id: str,
        token: str,
        client_job_id: str,
        tier: Tier,
        lora: LoraConfig,
        train: TrainConfig,
        examples: tuple[Example, ...],
        arrival: float,
        deadline: float,
        est_total_s: float,
        seq: int,
        est_step_tokens: int = 0,
        progress_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not examples:
            raise ValueError("a job needs at least one example")
        # Immutable identity / spec.
        self.id = job_id
        self.token = token
        self.client_job_id = client_job_id
        self.tier = tier
        self.lora = lora
        self.train = train
        self.num_examples = len(examples)
        self.arrival = arrival
        self.deadline = deadline
        self.est_total_s = est_total_s
        self.seq = seq  # global admission order, deterministic tie-breaker
        # Estimated padded tokens of one logical step (0 = unknown); adaptive admission only.
        self.est_step_tokens = est_step_tokens
        self._progress_clock = progress_clock
        self.total_steps = compute_total_steps(len(examples), train.batch_size, train.epochs)

        self._lock = threading.Lock()
        self._examples: Optional[tuple[Example, ...]] = examples
        self._status = JobStatus.QUEUED
        self._done_steps = 0
        self._loss: Optional[float] = None
        self._done_at: Optional[float] = None
        self._started_at: Optional[float] = None
        self._worker_id: Optional[int] = None
        self._artifact_path: Optional[Path] = None
        self._error: Optional[str] = None
        self._preemptions = 0
        self._last_progress: Optional[float] = None  # progress clock at start or last step

    # ------------------------------------------------------------------ reads
    @property
    def status(self) -> JobStatus:
        with self._lock:
            return self._status

    @property
    def examples(self) -> tuple[Example, ...]:
        with self._lock:
            if self._examples is None:
                raise RuntimeError("training examples were released")
            return self._examples

    @property
    def artifact_path(self) -> Optional[Path]:
        with self._lock:
            return self._artifact_path if self._status is JobStatus.DONE else None

    @property
    def worker_id(self) -> Optional[int]:
        with self._lock:
            return self._worker_id

    @property
    def done_steps(self) -> int:
        with self._lock:
            return self._done_steps

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    @property
    def preemptions(self) -> int:
        with self._lock:
            return self._preemptions

    def seconds_since_progress(self) -> float:
        """Time since the job started or last reported a step (0 if it never started)."""
        with self._lock:
            last = self._last_progress
        return 0.0 if last is None else max(0.0, self._progress_clock() - last)

    def snapshot(self) -> JobSnapshot:
        with self._lock:
            return JobSnapshot(
                status=self._status,
                done_steps=self._done_steps,
                total_steps=self.total_steps,
                loss=self._loss,
                done_at=self._done_at,
            )

    # ------------------------------------------------------------ transitions
    def _transition(self, new: JobStatus) -> None:
        # Caller must hold self._lock.
        if new not in _ALLOWED_TRANSITIONS[self._status]:
            raise InvalidTransition(f"{self._status.value} -> {new.value}")
        self._status = new

    def start(self, worker_id: int, now: Optional[float] = None) -> None:
        with self._lock:
            self._transition(JobStatus.RUNNING)
            self._worker_id = worker_id
            self._last_progress = self._progress_clock()
            if self._started_at is None:
                self._started_at = time.time() if now is None else now

    def pause(self) -> None:
        """Return a running job to the queue at an optimizer-step boundary."""
        with self._lock:
            self._transition(JobStatus.QUEUED)
            self._worker_id = None
            self._preemptions += 1

    def report_step(self, done_steps: int, loss: Optional[float]) -> None:
        with self._lock:
            if self._status is not JobStatus.RUNNING:
                raise InvalidTransition(f"progress reported while {self._status.value}")
            if not (self._done_steps <= done_steps <= self.total_steps):
                raise ValueError(
                    f"done_steps must be monotonic and <= total_steps "
                    f"(was {self._done_steps}, got {done_steps}, total {self.total_steps})"
                )
            if loss is not None and not math.isfinite(loss):
                raise ValueError("loss must be finite")
            self._done_steps = done_steps
            self._last_progress = self._progress_clock()
            if loss is not None:
                self._loss = float(loss)

    def mark_done(self, artifact_path: Path, now: Optional[float] = None) -> None:
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(f"artifact missing: {artifact_path}")
        with self._lock:
            if self._done_steps != self.total_steps:
                raise InvalidTransition(
                    f"cannot finish after {self._done_steps}/{self.total_steps} steps"
                )
            self._transition(JobStatus.DONE)
            self._artifact_path = artifact_path
            self._done_at = time.time() if now is None else now
            self._examples = None  # release training data

    def mark_failed(self, reason: str) -> None:
        with self._lock:
            self._transition(JobStatus.FAILED)
            self._error = reason
            self._examples = None
