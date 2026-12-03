from __future__ import annotations

import threading
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from src.core.config import Settings
from tests.fakes import FakeEngine
from tests.helpers import client_for


GPU_DIR = "gpu"


def pytest_addoption(parser):
    parser.addoption(
        "--run-gpu",
        action="store_true",
        default=False,
        help="run CUDA integration tests in tests/gpu (Kaggle 2xT4 only)",
    )


def _is_gpu_test(item) -> bool:
    return item.get_closest_marker("gpu") is not None


def pytest_collection_modifyitems(config, items):
    """GPU tests are *deselected* (not skipped) unless --run-gpu is given, so a
    CPU run can never report them as passed; with --run-gpu, missing CUDA is a
    hard failure (see tests/gpu/conftest.py), not a skip."""
    if config.getoption("--run-gpu"):
        return
    gpu = [i for i in items if _is_gpu_test(i)]
    if gpu:
        config.hook.pytest_deselected(items=gpu)
        items[:] = [i for i in items if not _is_gpu_test(i)]
        config._soup_gpu_deselected = len(gpu)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    n = getattr(config, "_soup_gpu_deselected", 0)
    if n:
        terminalreporter.write_line(
            f"NOTE: {n} GPU integration tests were NOT run (deselected; use --run-gpu on Kaggle).",
            yellow=True,
        )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, num_workers=2, worker_poll_interval_s=0.02)


@pytest.fixture
def client(settings) -> Iterator[TestClient]:
    """Ready service whose engine blocks until teardown: jobs never finish."""
    gate = threading.Event()
    try:
        with client_for(settings, FakeEngine(gate=gate)) as c:
            yield c
            gate.set()
    finally:
        gate.set()


@pytest.fixture
def running_client(settings) -> Iterator[TestClient]:
    """Ready service whose fake engine completes jobs immediately."""
    with client_for(settings, FakeEngine()) as c:
        yield c
