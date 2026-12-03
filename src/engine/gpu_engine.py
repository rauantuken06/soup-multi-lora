"""Production engine: one persistent single-LoRA runtime per GPU.

This module is torch-free: it orchestrates ``DeviceRuntime`` objects built by
an injected factory (the real one is ``runtime.TorchDeviceRuntime``). That
keeps readiness, device routing, adapter-state lifecycle and pause/resume
bookkeeping testable on CPU.

Threads vs processes: each worker thread drives one runtime bound to one
explicit CUDA device. No code path uses global RNG (per-job ``Generator`` for
LoRA init, ``random.Random(seed)`` for example order, dropout 0), and CUDA's
current device is per host thread, so threads are sufficient for correctness
and isolation. Whether the GIL limits two-GPU throughput is hypothesis H7
(Pending); a process-per-GPU runtime can replace this behind the same
``TrainingEngine`` interface if measurements demand it.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional, Protocol

from src.core.jobs import Job
from src.engine.interfaces import EngineUnavailable, TrainContext, TrainingEngine, TrainOutcome

log = logging.getLogger(__name__)


class DeviceRuntime(Protocol):
    def load(self) -> None: ...

    def warmup(self) -> None: ...

    def train(self, job: Job, ctx: TrainContext, resume: Optional[Any]) -> tuple[TrainOutcome, Optional[Any]]: ...

    def stats(self) -> dict: ...


RuntimeFactory = Callable[[str], DeviceRuntime]


class GpuTrainingEngine(TrainingEngine):
    name = "gpu-single-lora"

    def __init__(
        self,
        runtime_factory: RuntimeFactory,
        expected_devices: int,
        device_count: Callable[[], int],
    ) -> None:
        self._factory = runtime_factory
        self._expected = expected_devices
        self._device_count = device_count
        self._runtimes: dict[str, DeviceRuntime] = {}
        self._ready = False
        self.startup_errors: dict[str, str] = {}
        self._suspended: dict[str, Any] = {}  # job id -> resumable state (paused jobs only)
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- startup
    def start(self, devices: list[str]) -> None:
        self._ready = False
        self.startup_errors.clear()
        if len(devices) != self._expected:
            self.startup_errors["config"] = f"expected {self._expected} workers, got {len(devices)}"
            log.error(self.startup_errors["config"])
            return
        visible = self._device_count()
        if visible < self._expected:
            self.startup_errors["cuda"] = f"{visible} CUDA devices visible, {self._expected} required"
            log.error(self.startup_errors["cuda"])
            return

        runtimes: dict[str, DeviceRuntime] = {}

        def bring_up(dev: str) -> None:
            try:
                rt = self._factory(dev)
                rt.load()
                rt.warmup()
                runtimes[dev] = rt
            except Exception as exc:  # recorded; readiness stays False
                log.exception("device %s failed to initialize", dev)
                self.startup_errors[dev] = f"{type(exc).__name__}: {exc}"

        threads = [threading.Thread(target=bring_up, args=(d,), name=f"load-{d}") for d in devices]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if self.startup_errors or set(runtimes) != set(devices):
            return
        self._runtimes = runtimes
        self._ready = True

    def is_ready(self) -> bool:
        return self._ready

    def stop(self) -> None:
        self._ready = False
        with self._lock:
            self._suspended.clear()
        self._runtimes = {}

    # --------------------------------------------------------------- training
    def train(self, job: Job, ctx: TrainContext) -> TrainOutcome:
        runtime = self._runtimes.get(ctx.device)
        if runtime is None:
            raise EngineUnavailable(f"no runtime for device {ctx.device}")
        with self._lock:
            resume = self._suspended.pop(job.id, None)
        if resume is None and job.done_steps != 0:
            raise RuntimeError("job has progress but no saved state; refusing to restart silently")
        try:
            outcome, state = runtime.train(job, ctx, resume)
        except BaseException:
            with self._lock:
                self._suspended.pop(job.id, None)
            raise
        if outcome.paused:
            if state is None:
                raise RuntimeError("runtime paused a job without returning its state")
            with self._lock:
                self._suspended[job.id] = state
        return outcome

    def suspended_jobs(self) -> int:
        with self._lock:
            return len(self._suspended)

    def stats(self) -> dict:
        return {
            "ready": self._ready,
            "devices": {dev: rt.stats() for dev, rt in self._runtimes.items()},
            "suspended_jobs": self.suspended_jobs(),
            "startup_errors": dict(self.startup_errors),
        }
