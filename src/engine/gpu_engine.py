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
import time
from dataclasses import dataclass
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


@dataclass(frozen=True)
class StartupPolicy:
    """How devices are brought up. The default is the Phase 2-4 behaviour (parallel, no retry)."""

    mode: str = "parallel"  # or "sequential"
    retries: int = 0
    backoff_s: float = 2.0
    deadline_s: float = 240.0


class GpuTrainingEngine(TrainingEngine):
    name = "gpu-single-lora"

    def __init__(
        self,
        runtime_factory: RuntimeFactory,
        expected_devices: int,
        device_count: Callable[[], int],
        startup: Optional["StartupPolicy"] = None,
        device_init: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._factory = runtime_factory
        self._expected = expected_devices
        self._device_count = device_count
        self._startup = startup if startup is not None else StartupPolicy()
        self._device_init = device_init
        self._clock = clock
        self._sleep = sleep
        self._runtimes: dict[str, DeviceRuntime] = {}
        self._ready = False
        self.startup_errors: dict[str, str] = {}
        self.startup_report: dict = {}
        self._suspended: dict[str, Any] = {}  # job id -> resumable state (paused jobs only)
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- startup
    def start(self, devices: list[str]) -> None:
        """Bring every expected device up (load + warmup + health check); ready only if all succeed.

        ``startup.mode == "sequential"`` first creates every CUDA context on this thread
        (``device_init``), then brings devices up one after the other, so two threads never
        initialize CUDA or move weights concurrently. ``"parallel"`` is the Phase 2-4
        behaviour. A failed device is retried up to ``startup.retries`` times (after its
        runtime is closed and its cached memory released) while the startup deadline allows.
        A device that still fails leaves the engine not ready: it never reports a partial
        configuration as healthy.
        """
        self._ready = False
        self.startup_errors.clear()
        pol = self._startup
        t_start = self._clock()
        deadline = t_start + pol.deadline_s
        self.startup_report = {"mode": pol.mode, "retries": pol.retries, "devices": {}, "total_s": None}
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
        if pol.mode == "sequential":
            for dev in devices:  # CUDA contexts first, one at a time, on this thread
                if not self._init_device(dev):
                    break
            if not self.startup_errors:
                for dev in devices:
                    rt = self._bring_up(dev, deadline)
                    if rt is None:
                        break  # fail fast: a missing device can never be made ready later
                    runtimes[dev] = rt
        else:
            lock = threading.Lock()

            def run(dev: str) -> None:
                rt = self._bring_up(dev, deadline)
                if rt is not None:
                    with lock:
                        runtimes[dev] = rt

            threads = [threading.Thread(target=run, args=(d,), name=f"load-{d}") for d in devices]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.startup_report["total_s"] = round(self._clock() - t_start, 3)
        if self.startup_errors or set(runtimes) != set(devices):
            for rt in runtimes.values():  # never keep half a configuration around
                self._close(rt)
            log.error("engine not ready: %s", sorted(self.startup_errors))
            return
        self._runtimes = runtimes
        self._ready = True
        log.info("engine ready on %s in %.1fs (%s)", devices, self.startup_report["total_s"], pol.mode)

    def _diag(self, dev: str) -> dict:
        return self.startup_report["devices"].setdefault(dev, {"attempts": 0, "seconds": [], "errors": []})

    def _init_device(self, dev: str) -> bool:
        if self._device_init is None:
            return True
        t0 = self._clock()
        try:
            self._device_init(dev)
        except Exception as exc:
            log.exception("CUDA context creation failed on %s", dev)
            self.startup_errors[dev] = f"{type(exc).__name__}: {exc}"
            self._diag(dev)["errors"].append(f"init: {type(exc).__name__}: {str(exc)[:200]}")
            return False
        self._diag(dev)["context_s"] = round(self._clock() - t0, 3)
        return True

    def _bring_up(self, dev: str, deadline: float) -> Optional[DeviceRuntime]:
        pol = self._startup
        diag = self._diag(dev)
        for attempt in range(pol.retries + 1):
            diag["attempts"] = attempt + 1
            t0 = self._clock()
            rt: Optional[DeviceRuntime] = None
            try:
                rt = self._factory(dev)
                rt.load()
                rt.warmup()
                check = getattr(rt, "health_check", None)
                if check is not None:
                    check()
            except Exception as exc:  # recorded; retried while allowed, else readiness stays False
                log.exception("device %s failed to initialize (attempt %d/%d)", dev, attempt + 1, pol.retries + 1)
                diag["seconds"].append(round(self._clock() - t0, 3))
                diag["errors"].append(f"{type(exc).__name__}: {str(exc)[:200]}")
                self.startup_errors[dev] = f"{type(exc).__name__}: {exc}"
                if rt is not None:
                    self._close(rt)
                rt = None
                wait = pol.backoff_s * (attempt + 1)
                if attempt < pol.retries and self._clock() + wait < deadline:
                    self._sleep(wait)
                    continue
                return None
            diag["seconds"].append(round(self._clock() - t0, 3))
            self.startup_errors.pop(dev, None)
            return rt
        return None

    @staticmethod
    def _close(rt: DeviceRuntime) -> None:
        close = getattr(rt, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                log.exception("closing a failed runtime raised")

    def is_ready(self) -> bool:
        return self._ready

    def stop(self) -> None:
        self._ready = False
        with self._lock:
            self._suspended.clear()
        runtimes, self._runtimes = self._runtimes, {}
        for rt in runtimes.values():
            self._close(rt)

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
            "startup": self.startup_report,
        }
