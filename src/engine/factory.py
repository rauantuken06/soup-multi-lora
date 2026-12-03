"""Builds the production training engine.

Phase 2: the real per-GPU single-LoRA engine. If the GPU stack (torch,
transformers, safetensors, soup-cli) cannot be imported, the service gets an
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
    except ImportError as exc:  # missing GPU dependencies: never claim readiness
        log.error("GPU engine unavailable: %s", exc)
        return UnavailableEngine(f"GPU dependencies missing: {exc}")

    return GpuTrainingEngine(
        runtime_factory=lambda device: TorchDeviceRuntime(device, settings),
        expected_devices=settings.num_workers,
        device_count=lambda: torch.cuda.device_count() if torch.cuda.is_available() else 0,
    )
