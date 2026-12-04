"""Application service container: wires registry, scheduler, engine, workers."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

from src.adapters.store import ArtifactStore
from src.core.config import Settings
from src.core.jobs import Example, Job, LoraConfig, Tier, TrainConfig
from src.core.registry import JobRegistry
from src.engine.interfaces import TrainingEngine
from src.scheduler.estimator import AdaptiveWorkEstimator, WorkEstimator, compute_deadline, estimate_step_tokens
from src.scheduler.scheduler import Scheduler
from src.workers.gpu_worker import WorkerPool, default_store

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    engine: TrainingEngine
    registry: JobRegistry
    estimator: WorkEstimator
    scheduler: Scheduler
    pool: WorkerPool
    store: ArtifactStore
    clock: Callable[[], float] = time.time
    started_at: float = field(default_factory=time.time)
    # True when a real engine tried to start and failed (an UnavailableEngine is not a failure).
    startup_failed: bool = False

    @classmethod
    def build(
        cls,
        settings: Settings,
        engine: TrainingEngine,
        clock: Callable[[], float] = time.time,
    ) -> "Services":
        settings.validate()
        estimator = AdaptiveWorkEstimator(settings)
        scheduler = Scheduler(settings, estimator, clock=clock)
        store = default_store(settings)
        return cls(
            settings=settings,
            engine=engine,
            registry=JobRegistry(),
            estimator=estimator,
            scheduler=scheduler,
            pool=WorkerPool(engine, scheduler, settings, estimator, store=store),
            store=store,
            clock=clock,
            started_at=clock(),
        )

    def is_ready(self) -> bool:
        return self.engine.is_ready() and self.pool.started

    def submit(
        self,
        *,
        client_job_id: str,
        tier: Tier,
        lora: LoraConfig,
        train: TrainConfig,
        examples: tuple[Example, ...],
    ) -> Job:
        arrival = self.clock()
        est = self.estimator.estimate_total_seconds(examples, train)
        step_tokens = estimate_step_tokens(examples, train)
        deadline = compute_deadline(tier, arrival, est, self.settings)
        job = self.registry.create(
            client_job_id=client_job_id,
            tier=tier,
            lora=lora,
            train=train,
            examples=examples,
            arrival=arrival,
            deadline=deadline,
            est_total_s=est,
            est_step_tokens=step_tokens,
        )
        self.scheduler.submit(job)
        return job

    def start(self, start_workers: bool = True) -> None:
        """Load the engine; start workers only if it then reports ready."""
        self.store.prepare()  # directories, plus removal of temporaries left by a crash
        try:
            self.engine.start(self.pool.devices)
        except Exception:  # keep serving 503 rather than crashing the process
            log.exception("engine failed to start; service stays not-ready")
            self.startup_failed = True
            return
        if not self.engine.is_ready():
            self.startup_failed = bool(getattr(self.engine, "startup_errors", None))
            return
        if start_workers:
            self.pool.start()

    def stop(self) -> None:
        self.pool.stop()
        self.engine.stop()
