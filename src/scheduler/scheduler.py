"""Deterministic two-tier scheduler with pool admission for the shared engine.

Dispatch policy (unchanged since Phase 1; docs/architecture.md):

1. A waiting batch job is dispatched first if it is *urgent*
   (``now + margin + est_remaining >= deadline``, i.e. its estimated slack is
   below the margin: deadline-slack aging) or if ``max_fast_streak`` fast jobs
   were dispatched in a row while batch work was waiting.
2. Otherwise the fast job with the earliest deadline is dispatched.
3. Otherwise the batch job with the earliest deadline (i.e. FIFO), or, with
   ``batch_order = "deadline_count"`` (Phase 5), the first job of the
   deadline-count order (``ordering.py``: maximize jobs that meet their deadline;
   shortest first among equal deadlines; starvation guard ``max_queue_wait_s``).
Ties: deadline, then arrival, then admission sequence.

Single-engine workers take one job at a time (``next_job``). Shared-engine
workers keep a pool and call ``admit`` between physical passes (never during
one). ``admit`` walks the policy order and, for the calling GPU:

* skips a job only if that GPU has no slot for it (a fast job may still use the
  fast-only extra slot, so a fast arrival never waits for a batch job's slot);
* stops at the first job whose memory estimate does not fit (no overtaking on
  memory, so a large job cannot be starved by a stream of small ones; an empty
  pool always fits, which is the single-adapter path);
* defers to another GPU when one is idle and waiting for work, or when another
  GPU with a free slot reports a lower load by ``balance_margin_s`` (snapshots
  older than ``balance_staleness_s`` are ignored, so a busy GPU never waits for
  a stalled one). An idle GPU always admits.

Within a pool, ``pool_order`` gives the token budget to the job with the least
estimated slack first (deadline - now - estimated remaining work).

Preemption: ``should_preempt`` is the Phase 1 single-engine hook;
``should_preempt_shared`` decides evictions from a pool (only at committed step
boundaries; disabled unless ``shared_preemption``).

Lock order: scheduler -> job. Callbacks from workers (``AdmissionView``) are
pure computations on the worker's own state and take no locks.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

from src.core.config import Settings
from src.core.jobs import Job, JobStatus, Tier
from src.scheduler.estimator import WorkEstimator
from src.scheduler.ordering import OrderItem, deadline_count_order
from src.scheduler.queues import DeadlineQueue

log = logging.getLogger(__name__)

Clock = Callable[[], float]


class SchedulerClosed(RuntimeError):
    pass


class AdmissionView(Protocol):
    """What a pool worker exposes to admission (evaluated under the scheduler lock)."""

    @property
    def active(self) -> int: ...

    @property
    def load_s(self) -> float: ...

    @property
    def free_slots(self) -> int: ...

    def has_slot(self, job: Job, pending: Sequence[Job]) -> bool: ...

    def fits(self, job: Job, pending: Sequence[Job]) -> bool: ...


@dataclass
class WorkerSnapshot:
    active: int = 0
    load_s: float = 0.0
    free_slots: int = 0
    polled_at: float = -math.inf
    waiting: bool = False  # blocked in admit() with an empty pool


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
        # Phase 4 bookkeeping
        self._workers: dict[int, WorkerSnapshot] = {}
        self._deferrals: Counter[str] = Counter()
        self._admission_delay = {t.value: [0, 0.0, 0.0] for t in Tier}  # count, sum, max
        self._started_at: dict[str, float] = {}
        self._shared_preemptions = 0
        self._resumes = 0
        self._running: dict[str, Job] = {}  # started and not yet finished/failed/paused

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
            self._cv.notify_all()

    def requeue(self, job: Job) -> None:
        """Re-admit a job paused at a step boundary (keeps its original key)."""
        with self._cv:
            self._running.pop(job.id, None)
        self.submit(job)

    # --------------------------------------------------------------- policy
    def is_urgent(self, job: Job, now: Optional[float] = None) -> bool:
        now = self._clock() if now is None else now
        remaining = self._est.estimate_remaining_seconds(job)
        return now + self._s.batch_urgency_margin_s + remaining >= job.deadline

    def slack(self, job: Job, now: Optional[float] = None) -> float:
        """Estimated deadline slack: deadline - now - estimated remaining work."""
        now = self._clock() if now is None else now
        return job.deadline - now - self._est.estimate_remaining_seconds(job)

    def _work(self, job: Job) -> float:
        return max(0.0, self._est.estimate_remaining_seconds(job))

    def _batch_order_locked(self, now: float) -> list[Job]:
        """Batch queue order: EDF (Phase 1) or deadline-count (``ordering.deadline_count_order``)."""
        if self._s.batch_order != "deadline_count":
            return self._batch.ordered()
        jobs = self._batch.ordered()
        if len(jobs) <= 1:
            return jobs
        machines = max(1, self._s.num_workers)
        # Capacity already promised: running jobs, and queued fast jobs (served first).
        ahead = sum(self._work(j) for j in self._running.values()) + sum(self._work(j) for j in self._fast.ordered())
        items = [OrderItem(j, j.deadline, self._work(j), j.arrival, j.seq) for j in jobs]
        return deadline_count_order(items, now + ahead / machines, machines, now=now,
                                    max_wait_s=self._s.max_queue_wait_s)

    def _policy_order_locked(self, limit: Optional[int] = None) -> list[Job]:
        """Jobs in the order repeated dispatches would take them (no side effects)."""
        now = self._clock()
        fast, batch = self._fast.ordered(), self._batch_order_locked(now)
        streak, fi, bi, out = self._fast_streak, 0, 0, []
        while (fi < len(fast) or bi < len(batch)) and (limit is None or len(out) < limit):
            head = batch[bi] if bi < len(batch) else None
            n_fast = len(fast) - fi
            if head is not None and (n_fast == 0 or streak >= self._s.max_fast_streak or self.is_urgent(head, now)):
                out.append(head)
                bi += 1
                streak = 0
            else:
                out.append(fast[fi])
                fi += 1
                if bi < len(batch):
                    streak += 1
        return out

    def _take_locked(self, job: Job) -> None:
        """Remove ``job`` from its queue and update the anti-starvation counters."""
        if job.tier is Tier.BATCH:
            if len(self._fast) > 0:
                self._starvation_promotions += 1
            self._fast_streak = 0
        elif len(self._batch) > 0:
            self._fast_streak += 1
        self._queue_for(job).remove(job)
        self._dispatched[job.tier.value] += 1

    def _select_locked(self) -> Optional[Job]:
        order = self._policy_order_locked(limit=1)
        if not order:
            return None
        self._take_locked(order[0])
        return order[0]

    def _record_start_locked(self, job: Job, worker_id: int, now: float) -> None:
        first = job.done_steps == 0 and job.preemptions == 0
        job.start(worker_id, now)
        self._started_at[job.id] = now
        self._running[job.id] = job
        if first:
            c = self._admission_delay[job.tier.value]
            delay = max(0.0, now - job.arrival)
            c[0] += 1
            c[1] += delay
            c[2] = max(c[2], delay)
        else:
            self._resumes += 1

    # ----------------------------------------------------- single-engine dispatch
    def next_job(self, worker_id: int, timeout: Optional[float] = None) -> Optional[Job]:
        """Pop the next job, mark it running on ``worker_id``; None on timeout."""
        jobs = self.next_jobs(worker_id, max_jobs=1, timeout=timeout)
        return jobs[0] if jobs else None

    def next_jobs(self, worker_id: int, max_jobs: int, timeout: Optional[float] = None) -> list[Job]:
        """Pop up to ``max_jobs`` jobs for one worker, applying the policy to each pick.

        Blocks until at least one job is available, the timeout expires, or the
        scheduler is closed. Additional jobs are taken only if already queued.
        """
        if max_jobs < 1:
            raise ValueError("max_jobs must be >= 1")
        with self._cv:
            self._idle_waiters += 1
            try:
                ok = self._cv.wait_for(lambda: self._closed or len(self._fast) + len(self._batch) > 0, timeout)
            finally:
                self._idle_waiters -= 1
            if self._closed or not ok:
                return []
            picked: list[Job] = []
            now = self._clock()
            while len(picked) < max_jobs:
                job = self._select_locked()
                if job is None:
                    break
                self._record_start_locked(job, worker_id, now)
                picked.append(job)
            return picked

    # ------------------------------------------------------- pool admission
    def _balance_ok_locked(
        self, worker_id: int, view: AdmissionView, now: float, active: Optional[int] = None,
        load_s: Optional[float] = None,
    ) -> bool:
        """May ``worker_id`` take the next job? ``active``/``load_s`` include jobs picked in this call."""
        active = view.active if active is None else active
        load_s = view.load_s if load_s is None else load_s
        if active == 0:
            return True  # an idle GPU always admits
        for wid, snap in self._workers.items():
            if wid == worker_id:
                continue
            if snap.waiting:
                return False  # another GPU is idle and blocked waiting: it takes the job
            fresh = now - snap.polled_at <= self._s.balance_staleness_s
            if fresh and snap.free_slots > 0 and snap.load_s + self._s.balance_margin_s < load_s:
                return False
        return True

    def _snapshot_locked(
        self, worker_id: int, view: AdmissionView, now: float, extra: int = 0, load_s: Optional[float] = None
    ) -> WorkerSnapshot:
        snap = self._workers.setdefault(worker_id, WorkerSnapshot())
        snap.active = view.active + extra
        snap.load_s = view.load_s if load_s is None else load_s  # includes jobs just admitted
        snap.free_slots = max(0, view.free_slots - extra)
        snap.polled_at = now
        return snap

    def admit(self, worker_id: int, view: AdmissionView, timeout: Optional[float] = None) -> list[Job]:
        """Admit jobs into ``worker_id``'s pool; blocks only while that pool is empty."""
        with self._cv:
            now = self._clock()
            snap = self._snapshot_locked(worker_id, view, now)
            if view.active == 0 and timeout != 0:
                snap.waiting = True
                self._idle_waiters += 1
                try:
                    self._cv.wait_for(lambda: self._closed or len(self._fast) + len(self._batch) > 0, timeout)
                finally:
                    snap.waiting = False
                    self._idle_waiters -= 1
                now = self._clock()
                snap.polled_at = now
            if self._closed:
                return []
            picked: list[Job] = []
            if not self._balance_ok_locked(worker_id, view, now):
                if len(self._fast) + len(self._batch) > 0:
                    self._deferrals["balance"] += 1
                    self._cv.notify_all()
                return picked
            load_s = view.load_s
            reason_of = getattr(view, "slot_reason", None)
            behind_large = False  # a batch job that must run alone is waiting: batch jobs may not overtake it
            try:
                for job in self._policy_order_locked():
                    # Re-check balance before every further pick: a GPU that was idle must
                    # not take the whole queue while a peer is waiting or lighter.
                    if picked and not self._balance_ok_locked(
                        worker_id, view, now, active=view.active + len(picked), load_s=load_s
                    ):
                        self._deferrals["balance"] += 1
                        break
                    if behind_large and job.tier is Tier.BATCH:
                        self._deferrals["behind_large"] += 1
                        continue
                    reason = reason_of(job, picked) if reason_of is not None else (
                        None if view.has_slot(job, picked) else "slots")
                    if reason is not None:
                        self._deferrals[reason] += 1
                        if reason == "not_shareable":
                            behind_large = True  # let this pool drain so the large job gets a GPU
                        continue  # only a job with a free slot of its kind may pass
                    if not view.fits(job, picked):
                        self._deferrals["memory"] += 1
                        break  # no overtaking on memory: the large job is next on a GPU that fits
                    self._take_locked(job)
                    picked.append(job)  # owned by the caller from here on, even if a later step raises
                    self._record_start_locked(job, worker_id, now)
                    load_s += self._est.estimate_remaining_seconds(job)
            except Exception:
                # Never lose a picked job: hand back what was taken; the worker fails a job
                # that could not be started.
                log.exception("admission failed on worker %d", worker_id)
            self._snapshot_locked(worker_id, view, now, extra=len(picked), load_s=load_s)
            return picked

    def report_worker(self, worker_id: int, view: AdmissionView) -> None:
        """Refresh a worker's load snapshot without admitting (after each pass)."""
        with self._cv:
            self._snapshot_locked(worker_id, view, self._clock())

    def pool_order(self, jobs: Sequence[Job]) -> list[str]:
        """Within-GPU priority.

        ``edf`` (Phase 4): least estimated slack first; fast, then admission order on ties.
        ``deadline_count``: the pool's jobs share one GPU, so the deadline-count order with
        one machine (EDF until a deadline would be missed; shortest first on equal deadlines).
        """
        now = self._clock()
        if self._s.batch_order == "deadline_count":
            items = [OrderItem(j.id, j.deadline, self._work(j), j.arrival, j.seq) for j in jobs]
            return deadline_count_order(items, now, 1)
        return [j.id for j in sorted(jobs, key=lambda j: (self.slack(j, now), j.tier is not Tier.FAST, j.seq))]

    # ------------------------------------------------------------- preemption
    def should_preempt(self, job: Job) -> bool:
        """Single-engine hook, called by workers at optimizer-step boundaries."""
        if job.tier is not Tier.BATCH or job.preemptions >= self._s.max_preemptions_per_job:
            return False
        with self._cv:
            if len(self._fast) == 0 or self._idle_waiters > 0:
                return False
        return not self.is_urgent(job)

    def should_preempt_shared(self, job: Job, view: AdmissionView, suspended: int) -> bool:
        """Evict ``job`` (at a committed step boundary) to make room for a blocked fast job?"""
        if not self._s.shared_preemption or job.tier is not Tier.BATCH:
            return False
        if job.preemptions >= self._s.max_preemptions_per_job or suspended >= self._s.max_suspended_jobs:
            return False
        with self._cv:
            head = self._fast.peek()
            if head is None or self._idle_waiters > 0:
                return False
            now = self._clock()
            if now - self._started_at.get(job.id, now) < self._s.preempt_min_quantum_s:
                return False
            if view.has_slot(head, []) and view.fits(head, []):
                return False  # the fast job will be admitted without evicting anyone
            if self.is_urgent(job, now):
                return False
            self._shared_preemptions += 1
            return True

    def forget(self, job: Job) -> None:
        """Drop per-job bookkeeping of a finished or failed job."""
        with self._cv:
            self._started_at.pop(job.id, None)
            self._running.pop(job.id, None)

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def stats(self) -> dict[str, object]:
        with self._cv:
            delay = {
                t: {"count": c[0], "mean_s": round(c[1] / c[0], 4) if c[0] else 0.0, "max_s": round(c[2], 4)}
                for t, c in self._admission_delay.items()
            }
            return {
                "queued_fast": len(self._fast),
                "queued_batch": len(self._batch),
                "dispatched": dict(self._dispatched),
                "batch_starvation_promotions": self._starvation_promotions,
                "idle_workers": self._idle_waiters,
                "admission_delay": delay,
                "deferrals": dict(self._deferrals),
                "shared_preemptions": self._shared_preemptions,
                "resumes": self._resumes,
                "batch_order": self._s.batch_order,
                "running": len(self._running),
                "workers": {
                    str(w): {"active": s.active, "load_s": round(s.load_s, 3), "free_slots": s.free_slots}
                    for w, s in sorted(self._workers.items())
                },
            }
