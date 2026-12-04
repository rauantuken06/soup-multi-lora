"""GPU worker loops.

Each worker is a thread inside the API process; worker ``i`` is bound to
device ``cuda:i``. ``GpuWorker`` trains one job at a time (single engine);
``pool_worker.PoolWorker`` keeps a pool of jobs in shared passes (shared
engine). ``WorkerPool`` picks the kind the engine supports.

Completion (export, atomic archive, ``mark_done``) goes through
``completion.Completer``: inline by default, or on a background writer per
worker with ``async_export``. Every failure path marks the job ``failed``
with a classified reason (``InsufficientStorage``, ``ArtifactInvalid``, ...).
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from typing import Optional

from src.adapters.export import failure_reason
from src.adapters.store import ArtifactStore
from src.core.config import Settings
from src.core.jobs import InvalidTransition, Job, JobStatus
from src.engine.interfaces import TrainContext, TrainingEngine
from src.scheduler.estimator import LinearWorkEstimator, WorkEstimator
from src.scheduler.scheduler import Scheduler
from src.workers.completion import Completer

log = logging.getLogger(__name__)


def default_store(settings: Settings) -> ArtifactStore:
    return ArtifactStore(settings.artifacts_dir, settings.staging_dir, settings.artifact_reserve_bytes)


class GpuWorker:
    def __init__(
        self,
        worker_id: int,
        device: str,
        engine: TrainingEngine,
        scheduler: Scheduler,
        settings: Settings,
        store: Optional[ArtifactStore] = None,
        estimator: Optional[WorkEstimator] = None,
    ) -> None:
        self.worker_id = worker_id
        self.device = device
        self._engine = engine
        self._scheduler = scheduler
        self._settings = settings
        self._store = store if store is not None else default_store(settings)
        self._estimator = estimator
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._counter_lock = threading.Lock()
        self.jobs_completed = 0
        self.jobs_failed = 0
        self._completer = Completer(
            self._store, self._on_done, self._fail, self._cleanup,
            async_export=settings.async_export, max_pending=settings.export_queue_size,
            name=f"export-{worker_id}",
        )

    def _staging_dir(self, job: Job):
        return self._store.staging_dir(job.id)

    def _artifact_path(self, job: Job):
        return self._store.artifact_path(job.id)

    # ------------------------------------------------------------- outcomes
    def _on_done(self, job: Job) -> None:
        with self._counter_lock:
            self.jobs_completed += 1

    def _cleanup(self, job: Job) -> None:
        shutil.rmtree(self._staging_dir(job), ignore_errors=True)
        self._scheduler.forget(job)

    def _fail(self, job: Job, reason: str) -> None:
        """Fail one job. Marking it failed comes first; every cleanup step is best effort."""
        if job.status in (JobStatus.DONE, JobStatus.FAILED):
            return
        try:
            job.mark_failed(reason)
        except InvalidTransition:
            # Another thread made the job terminal first (e.g. its export finished while the
            # service was shutting down): leave it, and above all its published archive, alone.
            return
        except Exception:
            log.exception("could not mark a job failed on worker %d", self.worker_id)
        with self._counter_lock:
            self.jobs_failed += 1
        drop = getattr(self._engine, "drop_suspended", None)
        for step in (lambda: self._store.discard(job.id),  # never leave orphans
                     (lambda: drop(job.id)) if drop is not None else None,
                     lambda: self._scheduler.forget(job)):
            if step is None:
                continue
            try:
                step()
            except Exception:
                log.exception("cleanup after a failure raised on worker %d", self.worker_id)

    def _observe(self, real_tokens: int, seconds: float) -> None:
        # Single engine: calibrate only for the Phase 5 deadline-count order, which needs absolute
        # estimates. With "edf" (stable) nothing is observed, exactly as in Phases 2-4.
        if self._estimator is not None and real_tokens > 0 and self._settings.batch_order == "deadline_count":
            self._estimator.observe(real_tokens, seconds)

    # ------------------------------------------------------------- training
    def run_one(self, job: Job) -> None:
        """Train one already-started job to completion, pause, or failure."""
        staging = self._staging_dir(job)
        try:
            staging.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._fail(job, failure_reason(exc))
            return
        ctx = TrainContext(
            worker_id=self.worker_id,
            device=self.device,
            output_dir=staging,
            report_step=job.report_step,
            should_yield=lambda: self._scheduler.should_preempt(job),
        )
        t0 = time.perf_counter()
        try:
            outcome = self._engine.train(job, ctx)
            if outcome.paused:
                job.pause()
                self._scheduler.requeue(job)
                return  # staging is kept for the resumed run
        except Exception as exc:  # job-level failure must not kill the worker
            log.exception("job failed on worker %d", self.worker_id)
            self._fail(job, failure_reason(exc))
            shutil.rmtree(staging, ignore_errors=True)
            return
        self._observe(outcome.real_tokens, time.perf_counter() - t0)
        self._completer.complete(job, outcome.export)

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self._scheduler.next_job(self.worker_id, timeout=self._settings.worker_poll_interval_s)
            if job is not None:
                self.run_one(job)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"gpu-worker-{self.worker_id}", daemon=True)
        self._thread.start()

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._completer.drain(timeout)

    def stats(self) -> dict:
        return {"jobs_completed": self.jobs_completed, "jobs_failed": self.jobs_failed,
                "completion": self._completer.stats()}


class WorkerPool:
    def __init__(
        self,
        engine: TrainingEngine,
        scheduler: Scheduler,
        settings: Settings,
        estimator: Optional[WorkEstimator] = None,
        store: Optional[ArtifactStore] = None,
    ) -> None:
        est = estimator if estimator is not None else LinearWorkEstimator(settings)
        self.store = store if store is not None else default_store(settings)
        if getattr(engine, "supports_sessions", False):
            from src.workers.pool_worker import PoolWorker

            self.workers: list[GpuWorker] = [
                PoolWorker(i, f"cuda:{i}", engine, scheduler, settings, est, store=self.store)
                for i in range(settings.num_workers)
            ]
        else:
            self.workers = [GpuWorker(i, f"cuda:{i}", engine, scheduler, settings, store=self.store, estimator=est)
                            for i in range(settings.num_workers)]
        self._engine = engine
        self._scheduler = scheduler
        self.started = False

    @property
    def devices(self) -> list[str]:
        return [w.device for w in self.workers]

    def start(self) -> None:
        for w in self.workers:
            w.start()
        self.started = True

    def stop(self, timeout: Optional[float] = 5.0) -> None:
        self._scheduler.close()
        for w in self.workers:
            w.stop(timeout)
        self.started = False

    def stats(self) -> dict:
        return {str(w.worker_id): w.stats() for w in self.workers}
