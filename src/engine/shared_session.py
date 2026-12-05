"""One GPU's pool of active jobs on the shared engine (torch-free).

``SharedSession`` turns jobs into core entries (encode with soup-cli's
functions, build the seeded step plan, create a fresh adapter slot), runs
physical passes, exports finished adapters immediately, and supports
suspension at committed step boundaries. Torch-specific work is behind the
injected ``SlotManager`` (``runtime.TorchSlotManager`` on GPU; a numeric fake
in the CPU tests), so admission, export and failure handling are CPU-tested
with the real orchestrator.

The session is driven by exactly one worker thread; it is not thread-safe.
Job identifiers are used as internal keys only and never appear in stats.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

from src.core.jobs import Example, Job
from src.engine.batching import StepPlan, TrainCursor
from src.engine.formatting import EncodedExample
from src.engine.interfaces import TrainContext
from src.engine.memory import AdapterSpec, MemoryModel
from src.engine.shared_core import CoreConfig, ProgressState, SharedBackend, SharedTrainerCore

log = logging.getLogger(__name__)


class Encoder(Protocol):
    def encode_all(self, examples: Sequence[Example], max_len: int) -> list[EncodedExample]: ...


class SlotManager(Protocol):
    """Creates, exports, suspends and resumes per-job backend slots."""

    backend: SharedBackend

    def create(self, key: str, job: Job) -> None: ...

    def export(self, key: str, job: Job, out_dir: Path) -> None: ...

    def suspend(self, key: str) -> Any: ...

    def resume(self, key: str, handle: Any) -> None: ...


@dataclass
class SuspendedJob:
    """A job evicted at a committed step boundary. Its tensors live on the CPU."""

    progress: ProgressState
    encoded: list[EncodedExample]
    handle: Any


@dataclass
class SessionReport:
    finished: list[Job] = field(default_factory=list)
    failed: list[tuple[Job, str]] = field(default_factory=list)
    committed: int = 0
    passes: int = 0  # completed physical passes
    jobs_in_passes: int = 0
    real_tokens: int = 0
    padded_tokens: int = 0
    oom_retries: int = 0
    overflowed: int = 0
    fallback: bool = False
    seconds: float = 0.0
    # job id -> deferred PEFT writer (async export); absent = files already in the staging dir
    exports: dict = field(default_factory=dict)


@dataclass(frozen=True)
class LossScaleConfig:
    init: float = 2.0**16
    minimum: float = 1.0
    growth_interval: int = 2000


def adapter_spec(job: Job) -> AdapterSpec:
    return (job.lora.r, tuple(job.lora.targets))


class SharedSession:
    def __init__(
        self,
        device: str,
        slots: SlotManager,
        encoder: Encoder,
        core_config: CoreConfig,
        memory: Optional[MemoryModel] = None,
        loss_scale: LossScaleConfig = LossScaleConfig(),
        deferred_export: bool = False,
    ) -> None:
        self.device = device
        # Async export: copy the finished adapter to the CPU here and let the worker's
        # writer thread write the files (``SessionReport.exports``).
        self.deferred_export = deferred_export and hasattr(slots, "prepare_export")
        self.slots = slots
        self.encoder = encoder
        self.memory = memory
        self.loss_scale = loss_scale
        self.core = SharedTrainerCore(slots.backend, core_config)
        self._jobs: dict[str, tuple[Job, TrainContext]] = {}
        self.jobs_admitted = 0
        self.jobs_resumed = 0
        self.jobs_suspended = 0
        self.exports = 0

    # ------------------------------------------------------------- pool view
    def active_jobs(self) -> list[Job]:
        return [job for job, _ in self._jobs.values()]

    def __len__(self) -> int:
        return len(self._jobs)

    def fits(self, job: Job, pending: Sequence[Job] = ()) -> bool:
        """Memory admission for ``job`` given the active pool plus ``pending`` admissions."""
        if self.memory is None:
            return True
        active = [adapter_spec(j) for j in self.active_jobs()] + [adapter_spec(j) for j in pending]
        return self.memory.fits(active, adapter_spec(job))

    def remaining_tokens(self) -> int:
        return sum(self.core.job(k).remaining_tokens() for k in self.core.keys())

    # ------------------------------------------------------------- admission
    def admit(self, job: Job, ctx: TrainContext, resume: Optional[SuspendedJob] = None) -> None:
        """Add a running job to the pool (fresh, or resumed from a suspension)."""
        key = job.id
        if key in self._jobs:
            raise ValueError("job already active on this device")
        if resume is None:
            if job.done_steps != 0:
                raise RuntimeError("job has progress but no saved state; refusing to restart silently")
            encoded = self.encoder.encode_all(job.examples, job.train.max_len)
            plan = StepPlan(len(encoded), job.train.batch_size, job.train.epochs, job.train.seed)
            if plan.total_steps != job.total_steps:
                raise RuntimeError("step plan disagrees with the job's total_steps")
            progress = ProgressState(plan, TrainCursor(), self.loss_scale.init)
            self.slots.create(key, job)
        else:
            encoded, progress = resume.encoded, resume.progress
            if progress.cursor.done_steps != job.done_steps:
                raise RuntimeError("suspended state does not match the job's progress")
            self.slots.resume(key, resume.handle)
            self.jobs_resumed += 1
        try:
            self.core.add_job(
                key, encoded, progress, ctx.report_step,
                min_loss_scale=self.loss_scale.minimum, growth_interval=self.loss_scale.growth_interval,
            )
        except BaseException:
            self.core.remove(key)  # releases the slot
            raise
        self._jobs[key] = (job, ctx)
        self.jobs_admitted += 1

    # ------------------------------------------------------------- training
    def run_pass(self, order: Sequence[str] = ()) -> SessionReport:
        rep = self.core.run_pass(order)
        out = SessionReport(
            committed=len(rep.committed), passes=len(rep.plans),
            jobs_in_passes=sum(len(p.segments) for p in rep.plans),
            real_tokens=rep.real_tokens, padded_tokens=rep.padded_tokens,
            oom_retries=rep.oom_retries, overflowed=len(rep.overflowed),
            fallback=rep.fallback, seconds=rep.seconds,
        )
        for key, reason in rep.failed:
            job, _ = self._jobs.pop(key)
            out.failed.append((job, reason))
        for key in rep.finished:
            job, ctx = self._jobs.pop(key)
            try:
                if self.deferred_export:
                    out.exports[job.id] = self.slots.prepare_export(key, job)  # type: ignore[attr-defined]
                else:
                    self.slots.export(key, job, ctx.output_dir)
            except Exception as exc:
                log.exception("adapter export failed on %s", self.device)
                out.failed.append((job, type(exc).__name__))
            else:
                self.exports += 1
                out.finished.append(job)
            finally:
                self.core.remove(key)  # adapter and optimizer become unreachable
        return out

    # ------------------------------------------------------------- suspension
    def can_suspend(self, job: Job) -> bool:
        return job.id in self._jobs and self.core.can_suspend(job.id)

    def suspend(self, job: Job) -> SuspendedJob:
        key = job.id
        encoded = self.core.job(key).encoded
        progress = self.core.detach(key)
        try:
            handle = self.slots.suspend(key)
        except BaseException:
            self.core.add_job(key, encoded, progress, self._jobs[key][1].report_step,
                              min_loss_scale=self.loss_scale.minimum,
                              growth_interval=self.loss_scale.growth_interval)
            raise
        self._jobs.pop(key)
        self.jobs_suspended += 1
        return SuspendedJob(progress, encoded, handle)

    # ------------------------------------------------------------- cleanup
    def abandon(self, job: Job) -> None:
        """Drop a job from the pool and free its slot (worker-level failure)."""
        self._jobs.pop(job.id, None)
        if job.id in self.core:
            self.core.remove(job.id)
        else:
            self.slots.backend.release(job.id)

    def abandon_all(self) -> list[Job]:
        jobs = self.active_jobs()
        for job in jobs:
            self.abandon(job)
        return jobs

    def close(self) -> None:
        """Release every slot the backend still holds, tracked or orphaned (never reused after)."""
        self.abandon_all()
        backend = self.slots.backend
        for key in list(getattr(backend, "slots", {})):
            backend.release(key)
        backend.abort_pass()

    def stats(self) -> dict:
        return {
            "active_jobs": len(self._jobs),
            "jobs_admitted": self.jobs_admitted,
            "jobs_resumed": self.jobs_resumed,
            "jobs_suspended": self.jobs_suspended,
            "exports": self.exports,
            "token_budget": self.core.cfg.token_budget,
            "effective_token_budget": self.core.effective_budget(),
            **self.core.stats.as_dict(),
            **self.core.share_stats(),
        }
