"""GPU worker loops.

Each worker is a thread inside the API process; worker ``i`` is bound to
device ``cuda:i``. ``GpuWorker`` trains one job at a time (single engine);
``pool_worker.PoolWorker`` keeps a pool of jobs in shared passes (shared
engine). ``WorkerPool`` picks the kind the engine supports.
"""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import Optional

from src.adapters.export import package_adapter
from src.core.config import Settings
from src.core.jobs import Job
from src.engine.interfaces import TrainContext, TrainingEngine
from src.scheduler.estimator import LinearWorkEstimator, WorkEstimator
from src.scheduler.scheduler import Scheduler

log = logging.getLogger(__name__)


class GpuWorker:
    def __init__(
        self,
        worker_id: int,
        device: str,
        engine: TrainingEngine,
        scheduler: Scheduler,
        settings: Settings,
    ) -> None:
        self.worker_id = worker_id
        self.device = device
        self._engine = engine
        self._scheduler = scheduler
        self._settings = settings
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.jobs_completed = 0
        self.jobs_failed = 0

    def _staging_dir(self, job: Job) -> Path:
        return self._settings.staging_dir / job.id

    def _artifact_path(self, job: Job) -> Path:
        return self._settings.artifacts_dir / f"{job.id}.tar"

    def run_one(self, job: Job) -> None:
        """Train one already-started job to completion, pause, or failure."""
        staging = self._staging_dir(job)
        staging.mkdir(parents=True, exist_ok=True)
        ctx = TrainContext(
            worker_id=self.worker_id,
            device=self.device,
            output_dir=staging,
            report_step=job.report_step,
            should_yield=lambda: self._scheduler.should_preempt(job),
        )
        paused = False
        try:
            outcome = self._engine.train(job, ctx)
            if outcome.paused:
                job.pause()
                self._scheduler.requeue(job)
                paused = True
                return
            artifact = package_adapter(staging, self._artifact_path(job))
            job.mark_done(artifact)
            self.jobs_completed += 1
        except Exception as exc:  # job-level failure must not kill the worker
            log.exception("job %s failed on worker %d", job.id, self.worker_id)
            self._artifact_path(job).unlink(missing_ok=True)  # never leave orphans
            try:
                job.mark_failed(f"{type(exc).__name__}")
            except Exception:
                log.exception("could not mark job %s failed", job.id)
            self.jobs_failed += 1
        finally:
            if not paused:
                shutil.rmtree(staging, ignore_errors=True)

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

    def stats(self) -> dict:
        return {"jobs_completed": self.jobs_completed, "jobs_failed": self.jobs_failed}


class WorkerPool:
    def __init__(
        self,
        engine: TrainingEngine,
        scheduler: Scheduler,
        settings: Settings,
        estimator: Optional[WorkEstimator] = None,
    ) -> None:
        if getattr(engine, "supports_sessions", False):
            from src.workers.pool_worker import PoolWorker

            est = estimator if estimator is not None else LinearWorkEstimator(settings)
            self.workers: list[GpuWorker] = [
                PoolWorker(i, f"cuda:{i}", engine, scheduler, settings, est) for i in range(settings.num_workers)
            ]
        else:
            self.workers = [GpuWorker(i, f"cuda:{i}", engine, scheduler, settings) for i in range(settings.num_workers)]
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
