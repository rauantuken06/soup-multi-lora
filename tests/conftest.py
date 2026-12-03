from __future__ import annotations

import threading
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from src.core.config import Settings
from tests.fakes import FakeEngine
from tests.helpers import client_for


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
