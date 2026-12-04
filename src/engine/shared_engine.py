"""Production shared multi-LoRA engine: one persistent runtime and session per GPU.

Torch-free orchestration, like ``gpu_engine.GpuTrainingEngine``, whose startup
and readiness logic it reuses unchanged: ready only when every expected GPU
has loaded the frozen base model and finished its warmup.

Workers drive it through *sessions* (``open_session(device)``): each GPU's
worker owns one ``SharedSession`` that keeps several active jobs and trains
them in shared physical passes. Suspended jobs (shared preemption, off by
default) are kept here, on the CPU, until any GPU resumes them.

The single-job ``train`` method inherited from ``GpuTrainingEngine`` stays
available and unchanged (the Phase 2 path).
"""

from __future__ import annotations

from typing import Any, Optional

from src.engine.gpu_engine import GpuTrainingEngine
from src.engine.interfaces import EngineUnavailable


class SharedGpuEngine(GpuTrainingEngine):
    name = "gpu-shared-lora"
    supports_sessions = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._sessions: dict[str, Any] = {}

    def open_session(self, device: str):
        """The (single) shared session of ``device``; created on first use."""
        runtime = self._runtimes.get(device)
        if runtime is None or not self._ready:
            raise EngineUnavailable(f"no runtime for device {device}")
        with self._lock:
            if device not in self._sessions:
                self._sessions[device] = runtime.shared_session()
            return self._sessions[device]

    def close_session(self, device: str) -> None:
        """Drop ``device``'s session (after a worker error); its slots are released."""
        with self._lock:
            session = self._sessions.pop(device, None)
        if session is not None:
            session.close()

    def put_suspended(self, job_id: str, state: Any) -> None:
        with self._lock:
            if job_id in self._suspended:
                raise RuntimeError("job already suspended")
            self._suspended[job_id] = state

    def take_suspended(self, job_id: str) -> Optional[Any]:
        with self._lock:
            return self._suspended.pop(job_id, None)

    def drop_suspended(self, job_id: str) -> None:
        with self._lock:
            self._suspended.pop(job_id, None)

    def stop(self) -> None:
        with self._lock:
            self._sessions.clear()
        super().stop()

    def stats(self) -> dict:
        out = super().stats()
        with self._lock:
            sessions = dict(self._sessions)
        out["shared"] = {dev: s.stats() for dev, s in sessions.items()}
        return out
