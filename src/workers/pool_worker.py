"""Shared-engine worker: one thread per GPU, continuous admission between passes.

Loop (one iteration):

1. **Admission** (``Scheduler.admit``): between physical passes only, so routing
   never changes while a pass uses it. Blocks only while the pool is empty.
   Each admitted job gets a fresh adapter slot (or its suspended state back).
2. **One shared pass** over the pool, ordered by ``Scheduler.pool_order``
   (least estimated slack first gets the token budget first).
3. **Completion**: every job whose last step committed during the pass is
   exported, packaged atomically and marked done immediately, independently
   of the other jobs in the pool. Failed jobs are marked failed; their slot is
   already released.
4. Throughput and load reporting; optional preemption at committed step
   boundaries (off by default).

A job-level failure never stops the worker. If the session itself raises
(an engine bug), every job in this GPU's pool is failed and the session is
rebuilt, so a valid job never stays ``running`` forever.
"""

from __future__ import annotations

import logging
import shutil
import time
from typing import Optional, Sequence

from src.adapters.export import package_adapter
from src.core.config import Settings
from src.core.jobs import Job, JobStatus, Tier
from src.engine.interfaces import TrainContext, TrainingEngine
from src.scheduler.estimator import WorkEstimator
from src.scheduler.scheduler import Scheduler
from src.workers.gpu_worker import GpuWorker

log = logging.getLogger(__name__)


class PoolAdmissionView:
    """``AdmissionView`` of one worker's pool (read under the scheduler lock, same thread)."""

    def __init__(self, session, settings: Settings, estimator: WorkEstimator) -> None:
        self._session = session
        self._s = settings
        self.active = len(session)
        self.load_s = session.remaining_tokens() * estimator.seconds_per_token()
        self.free_slots = max(0, settings.max_active_adapters - self.active)

    def has_slot(self, job: Job, pending: Sequence[Job]) -> bool:
        limit = self._s.max_active_adapters + (self._s.fast_extra_slots if job.tier is Tier.FAST else 0)
        return self.active + len(pending) < limit

    def fits(self, job: Job, pending: Sequence[Job]) -> bool:
        return self._session.fits(job, pending)


class PoolWorker(GpuWorker):
    def __init__(
        self,
        worker_id: int,
        device: str,
        engine: TrainingEngine,
        scheduler: Scheduler,
        settings: Settings,
        estimator: WorkEstimator,
        clock=time.perf_counter,
    ) -> None:
        super().__init__(worker_id, device, engine, scheduler, settings)
        self._estimator = estimator
        self._clock = clock
        self.session = None
        self.passes = 0
        self.idle_s = 0.0
        self.busy_s = 0.0
        self.worker_errors = 0
        self.preempted = 0
        # Jobs this worker owns that are in no session (just admitted, or just finished/failed
        # and not yet handled). If anything raises, ``_recover`` fails them: never stuck running.
        self._in_flight: list[Job] = []

    # ------------------------------------------------------------- lifecycle
    def _ensure_session(self):
        if self.session is None:
            self.session = self._engine.open_session(self.device)  # type: ignore[attr-defined]
        return self.session

    def _ctx(self, job: Job) -> TrainContext:
        staging = self._staging_dir(job)
        staging.mkdir(parents=True, exist_ok=True)
        return TrainContext(self.worker_id, self.device, staging, job.report_step, lambda: False)

    def _cleanup(self, job: Job) -> None:
        shutil.rmtree(self._staging_dir(job), ignore_errors=True)
        self._scheduler.forget(job)

    def _fail(self, job: Job, reason: str) -> None:
        """Fail one job. Marking it failed comes first; every cleanup step is best effort."""
        if job.status in (JobStatus.DONE, JobStatus.FAILED):
            return
        try:
            job.mark_failed(reason)
        except Exception:
            log.exception("could not mark a job failed on worker %d", self.worker_id)
        self.jobs_failed += 1
        drop = getattr(self._engine, "drop_suspended", None)
        for step in (lambda: self._artifact_path(job).unlink(missing_ok=True),
                     (lambda: drop(job.id)) if drop is not None else None,
                     lambda: self._cleanup(job)):
            if step is None:
                continue
            try:
                step()
            except Exception:
                log.exception("cleanup after a failure raised on worker %d", self.worker_id)

    def _finish(self, job: Job) -> None:
        try:
            artifact = package_adapter(self._staging_dir(job), self._artifact_path(job))
            job.mark_done(artifact)
            self.jobs_completed += 1
        except Exception as exc:
            log.exception("packaging failed on worker %d", self.worker_id)
            self._fail(job, type(exc).__name__)
            return
        self._cleanup(job)

    def _admit(self, session, job: Job) -> None:
        if job.status is not JobStatus.RUNNING:  # the scheduler could not start it
            self._fail(job, "AdmissionError")
            return
        resume = None
        take = getattr(self._engine, "take_suspended", None)
        if take is not None:
            resume = take(job.id)
        try:
            session.admit(job, self._ctx(job), resume)
        except Exception as exc:  # e.g. formatting errors: this job only
            log.warning("admission failed on worker %d: %s", self.worker_id, type(exc).__name__)
            self._fail(job, type(exc).__name__)

    # ------------------------------------------------------------- one iteration
    def iterate(self) -> None:
        session = self._ensure_session()
        view = PoolAdmissionView(session, self._settings, self._estimator)
        t0 = self._clock()
        timeout = self._settings.worker_poll_interval_s if len(session) == 0 else 0
        self._in_flight = list(self._scheduler.admit(self.worker_id, view, timeout=timeout))
        while self._in_flight:
            self._admit(session, self._in_flight[0])
            self._in_flight.pop(0)
        if len(session) == 0:
            self.idle_s += self._clock() - t0
            return
        order = self._scheduler.pool_order(session.active_jobs())
        t1 = self._clock()
        rep = session.run_pass(order)
        self.busy_s += self._clock() - t1
        self.passes += rep.passes
        self._estimator.observe(rep.real_tokens, rep.seconds)
        self._in_flight = [*rep.finished, *(job for job, _ in rep.failed)]
        for job in rep.finished:
            self._finish(job)
            self._in_flight.remove(job)
        for job, reason in rep.failed:
            self._fail(job, reason)
            self._in_flight.remove(job)
        view = PoolAdmissionView(session, self._settings, self._estimator)
        self._scheduler.report_worker(self.worker_id, view)
        if self._settings.shared_preemption:
            self._maybe_preempt(session, view)

    def _maybe_preempt(self, session, view: PoolAdmissionView) -> None:
        """Evict at most one job per pass, the one with the most slack, at a committed boundary."""
        suspended = self._engine.suspended_jobs() if hasattr(self._engine, "suspended_jobs") else 0
        candidates = sorted(session.active_jobs(), key=lambda j: (-self._scheduler.slack(j), -j.seq))
        for job in candidates:
            if not session.can_suspend(job):
                continue
            if not self._scheduler.should_preempt_shared(job, view, suspended):
                continue
            try:
                state = session.suspend(job)
            except Exception:  # the job stays in the pool (or the pass fails it): nothing lost
                log.exception("suspend failed on worker %d", self.worker_id)
                return
            try:
                self._engine.put_suspended(job.id, state)  # type: ignore[attr-defined]
                job.pause()
                self._scheduler.requeue(job)
            except Exception as exc:  # out of the session already: fail this job only
                log.exception("preemption failed on worker %d", self.worker_id)
                self._fail(job, type(exc).__name__)
                return
            self.preempted += 1
            return

    def _recover(self) -> None:
        """The session raised: fail every job of this pool and start a fresh session."""
        self.worker_errors += 1
        orphans, self._in_flight = self._in_flight, []
        session, self.session = self.session, None
        jobs = list(orphans)
        if session is not None:
            try:
                jobs += session.abandon_all()
            finally:
                close = getattr(self._engine, "close_session", None)
                if close is not None:
                    close(self.device)  # the next iteration builds a fresh session
        for job in jobs:
            self._fail(job, "WorkerError")

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.iterate()
            except Exception:
                log.exception("shared worker %d failed; failing its pool", self.worker_id)
                try:
                    self._recover()
                except Exception:
                    log.exception("recovery failed on worker %d", self.worker_id)
                    self.session = None
                self._stop.wait(self._settings.worker_poll_interval_s)  # never spin on a broken engine

    def stats(self) -> dict:
        return {
            "passes": self.passes,
            "jobs_completed": self.jobs_completed,
            "jobs_failed": self.jobs_failed,
            "idle_s": round(self.idle_s, 3),
            "busy_s": round(self.busy_s, 3),
            "worker_errors": self.worker_errors,
            "preempted": self.preempted,
            "active_jobs": len(self.session) if self.session is not None else 0,
        }
