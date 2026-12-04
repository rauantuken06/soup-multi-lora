"""Builds the production training engine.

``SOUP_ENGINE_MODE=single`` (default, profile ``stable``): the Phase 2
per-GPU single-LoRA engine. ``shared``: the Phase 3 shared multi-LoRA engine,
which uses the same per-GPU runtime. If the GPU stack (torch, transformers,
safetensors, soup-cli) cannot be imported, the service gets an
``UnavailableEngine`` and reports not-ready. There is no fallback to a fake.
"""

from __future__ import annotations

import logging

from src.core.config import Settings
from src.engine.interfaces import TrainingEngine, UnavailableEngine

log = logging.getLogger(__name__)


def build_production_engine(settings: Settings) -> TrainingEngine:
    try:
        import torch

        from src.engine.gpu_engine import GpuTrainingEngine
        from src.engine.runtime import TorchDeviceRuntime
        from src.engine.shared_engine import SharedGpuEngine
    except ImportError as exc:  # missing GPU dependencies: never claim readiness
        log.error("GPU engine unavailable: %s", exc)
        return UnavailableEngine(f"GPU dependencies missing: {exc}")

    from src.engine.gpu_engine import StartupPolicy
    from src.engine.runtime import init_cuda_device

    engine_cls = SharedGpuEngine if settings.shared else GpuTrainingEngine
    log.info("engine mode %s (profile %s)", settings.engine_mode, settings.profile)
    return engine_cls(
        runtime_factory=lambda device: TorchDeviceRuntime(device, settings),
        expected_devices=settings.num_workers,
        device_count=lambda: torch.cuda.device_count() if torch.cuda.is_available() else 0,
        startup=StartupPolicy(settings.startup_mode, settings.startup_retries, settings.startup_retry_backoff_s,
                              settings.startup_deadline_s),
        device_init=init_cuda_device,
    )
