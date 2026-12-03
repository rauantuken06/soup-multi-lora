"""Fixtures for CUDA integration tests (Kaggle 2xT4 only).

Run with:  python -m pytest tests/gpu --run-gpu -v -s
Missing CUDA or GPU packages are hard failures here, never skips.
"""

from __future__ import annotations

import os

import pytest

from src.core.config import Settings


def _require_gpu_stack(n: int = 2):
    try:
        import torch  # noqa: F401
        import peft  # noqa: F401
        import soup_cli  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        pytest.fail(f"GPU stack missing: {exc}")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < n:
        pytest.fail(f"need {n} CUDA devices, found {torch.cuda.device_count() if torch.cuda.is_available() else 0}")


@pytest.fixture(scope="session")
def gpu_settings(tmp_path_factory) -> Settings:
    _require_gpu_stack()
    return Settings(
        data_dir=tmp_path_factory.mktemp("gpu-data"),
        model_path=os.environ.get("SOUP_MODEL_PATH", ""),
    )


@pytest.fixture(scope="session")
def runtimes(gpu_settings):
    from src.engine.runtime import TorchDeviceRuntime

    rts = {}
    for dev in ("cuda:0", "cuda:1"):
        rt = TorchDeviceRuntime(dev, gpu_settings)
        rt.load()
        rt.warmup()
        rts[dev] = rt
    return rts
