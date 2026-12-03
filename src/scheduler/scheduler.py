"""Deterministic two-tier scheduler.

Policy (Phase 1, documented in docs/architecture.md):

1. A waiting batch job is dispatched first if it is *urgent*
   (``now + margin + est_remaining >= deadline``) or if ``max_fast_streak``
   fast jobs were dispatched in a row while batch work was waiting.
2. Otherwise the fast job with the earliest deadline is dispatched.
3. Otherwise the batch job with the earliest deadline (i.e. FIFO).

Preemption hook: a running batch job may be asked to yield at an
optimizer-step boundary when a fast job is waiting, no worker is idle, the
batch job is not urgent, and it has not hit its preemption budget. The engine
decides whether to honor it; a paused job is requeued with its original key.

All decisions depend only on queue contents, the injected clock and the
estimator, so behavior is reproducible in tests.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from src.core.config import Settings
from src.core.jobs import Job, JobStatus, Tier
from src.scheduler.estimator import WorkEstimator
from src.scheduler.queues import DeadlineQueue

Clock = Callable[[], float]


class SchedulerClosed(RuntimeError):
    pass


class Scheduler:
    def __init__(self, settings: Settings, estimator: WorkEstimator, clock: Clock = time.time) -> None:
        self._s = settings
        self._est = estimator
        self._clock = clock
        self._cv = threading.Condition()
        self._fast = DeadlineQueue()
        self._batch = DeadlineQueue()
        self._fast_streak = 0
        self._idle_waiters = 0
        self._closed = False
        self._dispatched = {Tier.FAST.value: 0, Tier.BATCH.value: 0}
        self._starvation_promotions = 0

    # -------------------------------------------------------------- admission
    def _queue_for(self, job: Job) -> DeadlineQueue:
        return self._fast if job.tier is Tier.FAST else self._batch

    def submit(self, job: Job) -> None:
        if job.status is not JobStatus.QUEUED:
            raise ValueError("only queued jobs can be submitted")
        with self._cv:
            if self._closed:
                raise SchedulerClosed()
            self._queue_for(job).push(job)
            self._cv.notify()

    def requeue(self, job: Job) -> None:
        """Re-admit a job paused at a step boundary (keeps its original key)."""
        self.submit(job)

    # --------------------------------------------------------------- dispatch
    def is_urgent(self, job: Job, now: Optional[float] = None) -> bool:
        now = self._clock() if now is None else now
        remaining = self._est.estimate_remaining_seconds(job)
        return now + self._s.batch_urgency_margin_s + remaining >= job.deadline

    def _select_locked(self) -> Optional[Job]:
        batch_head = self._batch.peek()
        if batch_head is not None:
            urgent = self.is_urgent(batch_head)
            starved = len(self._fast) > 0 and self._fast_streak >= self._s.max_fast_streak
            if urgent or starved or len(self._fast) == 0:
                if len(self._fast) > 0:
                    self._starvation_promotions += 1
                self._fast_streak = 0
                return self._batch.pop()
        if len(self._fast) > 0:
            if len(self._batch) > 0:
                self._fast_streak += 1
            return self._fast.pop()
        return None

    def next_job(self, worker_id: int, timeout: Optional[float] = None) -> Optional[Job]:
        """Pop the next job, mark it running on ``worker_id``; None on timeout."""
        jobs = self.next_jobs(worker_id, max_jobs=1, timeout=timeout)
        return jobs[0] if jobs else None

    def next_jobs(self, worker_id: int, max_jobs: int, timeout: Optional[float] = None) -> list[Job]:
        """Pop up to ``max_jobs`` jobs for one worker (future multi-adapter batching).

        Blocks until at least one job is available, the timeout expires, or
        the scheduler is closed. Additional jobs are taken only if already
        queued; the policy is applied independently for each pick.
        """
        if max_jobs < 1:
            raise ValueError("max_jobs must be >= 1")
        with self._cv:
            self._idle_waiters += 1
            try:
                ok = self._cv.wait_for(
                    lambda: self._closed or len(self._fast) + len(self._batch) > 0, timeout
                )
            finally:
                self._idle_waiters -= 1
            if self._closed or not ok:
                return []
            picked: list[Job] = []
            while len(picked) < max_jobs:
                job = self._select_locked()
                if job is None:
                    break
                job.start(worker_id)
                self._dispatched[job.tier.value] += 1
                picked.append(job)
            return picked

    # ------------------------------------------------------------- preemption
    def should_preempt(self, job: Job) -> bool:
        """Called by workers at optimizer-step boundaries."""
        if job.tier is not Tier.BATCH or job.preemptions >= self._s.max_preemptions_per_job:
            return False
        with self._cv:
            if len(self._fast) == 0 or self._idle_waiters > 0:
                return False
        return not self.is_urgent(job)

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def stats(self) -> dict[str, object]:
        with self._cv:
            return {
                "queued_fast": len(self._fast),
                "queued_batch": len(self._batch),
                "dispatched": dict(self._dispatched),
                "batch_starvation_promotions": self._starvation_promotions,
                "idle_workers": self._idle_waiters,
            }
