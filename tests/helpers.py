from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from fastapi.testclient import TestClient

from src.core.config import Settings
from src.core.jobs import Example, Job, LoraConfig, Tier, TrainConfig
from src.engine.interfaces import TrainingEngine
from src.main import create_app
from tests.fakes import FakeEngine

BASE_REQUEST = {
    "job_id": "client-1",
    "tier": "fast",
    "lora": {"r": 8, "alpha": 16, "targets": ["q_proj", "v_proj"]},
    "train": {"lr": 0.0002, "epochs": 2, "batch_size": 4, "max_len": 256, "seed": 42},
    "examples": [{"instruction": f"Say {i}", "input": "", "output": f"{i}"} for i in range(10)],
}


def make_job(
    n: int = 10,
    batch_size: int = 4,
    epochs: int = 2,
    tier: Tier = Tier.FAST,
    seq: int = 1,
    arrival: float = 0.0,
    deadline: float = 100.0,
    est_total_s: float = 10.0,
) -> Job:
    """Build a Job directly (bypassing the API) for unit tests."""
    return Job(
        job_id=f"job_{seq}",
        token=f"token_{seq}",
        client_job_id="c",
        tier=tier,
        lora=LoraConfig(r=8, alpha=16, targets=("q_proj",)),
        train=TrainConfig(lr=1e-4, epochs=epochs, batch_size=batch_size, max_len=256, seed=0),
        examples=tuple(Example("i", "", "o") for _ in range(n)),
        arrival=arrival,
        deadline=deadline,
        est_total_s=est_total_s,
        seq=seq,
    )


def make_request(**overrides) -> dict:
    req = copy.deepcopy(BASE_REQUEST)
    req.update(overrides)
    return req


@contextmanager
def client_for(
    settings: Settings,
    engine: Optional[TrainingEngine] = None,
    start_workers: bool = True,
) -> Iterator[TestClient]:
    app = create_app(settings, engine if engine is not None else FakeEngine(), start_workers=start_workers)
    with TestClient(app) as client:
        yield client


def submit(client: TestClient, **overrides) -> dict:
    r = client.post("/v1/jobs", json=make_request(**overrides))
    assert r.status_code == 200, r.text
    return r.json()


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def wait_for_status(client: TestClient, job: dict, wanted: set[str], timeout: float = 5.0) -> dict:
    body: dict = {}
    end = time.time() + timeout
    while time.time() < end:
        r = client.get(f"/v1/jobs/{job['job_id']}", headers=auth(job["token"]))
        # job["job_id"] must be the server-generated id from the POST response.
        assert r.status_code == 200, f"status poll returned {r.status_code} (server job_id used?)"
        body = r.json()
        if body["status"] in wanted:
            return body
        time.sleep(0.01)
    raise AssertionError(f"job never reached {wanted}; last={body}")
