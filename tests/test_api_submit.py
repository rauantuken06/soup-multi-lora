"""POST /v1/jobs: validation, identifiers, tokens, concurrency."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.core.config import ALLOWED_TARGET_MODULES
from tests.helpers import make_request, submit


# 1. Valid job submission ------------------------------------------------------
def test_valid_submission_returns_contract_fields(client):
    before = time.time()
    r = client.post("/v1/jobs", json=make_request())
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"job_id", "token", "tier", "deadline"}
    assert body["tier"] == "fast"
    assert isinstance(body["job_id"], str) and body["job_id"] != "client-1"
    assert isinstance(body["deadline"], float)
    assert body["deadline"] >= before + 60  # fast minimum


def test_batch_deadline_is_arrival_plus_360(client):
    before = time.time()
    body = submit(client, tier="batch")
    after = time.time()
    assert before + 360 <= body["deadline"] <= after + 360


# 2/3/4. Invalid requests return 400, never 422 --------------------------------
def _without(d: dict, *path: str) -> dict:
    target = d
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    return d


def test_invalid_tier_returns_400(client):
    for tier in ["urgent", "FAST", "", None, 1]:
        r = client.post("/v1/jobs", json=make_request(tier=tier))
        assert r.status_code == 400, (tier, r.text)


def test_missing_output_returns_400(client):
    req = make_request()
    del req["examples"][3]["output"]
    assert client.post("/v1/jobs", json=req).status_code == 400


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: _without(r, "job_id"),
        lambda r: _without(r, "tier"),
        lambda r: _without(r, "lora"),
        lambda r: _without(r, "train"),
        lambda r: _without(r, "examples"),
        lambda r: _without(r, "lora", "r"),
        lambda r: _without(r, "lora", "alpha"),
        lambda r: _without(r, "lora", "targets"),
        lambda r: _without(r, "train", "lr"),
        lambda r: _without(r, "train", "epochs"),
        lambda r: _without(r, "train", "batch_size"),
        lambda r: _without(r, "train", "max_len"),
        lambda r: _without(r, "train", "seed"),
        lambda r: r.update(examples=[]),
        lambda r: r.update(examples="nope"),
        lambda r: r.update(examples=[{"instruction": "x"}]),
        lambda r: r.update(examples=[{"output": "x"}]),
        lambda r: r.update(examples=[{"instruction": "", "output": "x"}]),
        lambda r: r.update(examples=[{"instruction": "x", "output": ""}]),
        lambda r: r.update(examples=[{"instruction": 1, "output": "x"}]),
        lambda r: r.update(examples=[{"instruction": "x", "input": 5, "output": "x"}]),
        lambda r: r.update(examples=["just a string"]),
        lambda r: r["lora"].update(r=3, alpha=6),
        lambda r: r["lora"].update(r=65, alpha=130),
        lambda r: r["lora"].update(alpha=8),  # alpha != 2r
        lambda r: r["lora"].update(r=8.0),
        lambda r: r["lora"].update(r=True),
        lambda r: r["lora"].update(targets=[]),
        lambda r: r["lora"].update(targets=["q_proj", "q_proj"]),
        lambda r: r["lora"].update(targets=["lm_head"]),
        lambda r: r["lora"].update(targets="q_proj"),
        lambda r: r["train"].update(lr=0.00005),
        lambda r: r["train"].update(lr=0.0003),
        lambda r: r["train"].update(lr="0.0001"),
        lambda r: r["train"].update(lr=True),
        lambda r: r["train"].update(epochs=0),
        lambda r: r["train"].update(epochs=3),
        lambda r: r["train"].update(batch_size=0),
        lambda r: r["train"].update(batch_size=17),
        lambda r: r["train"].update(max_len=127),
        lambda r: r["train"].update(max_len=1025),
        lambda r: r["train"].update(seed=1.5),
        lambda r: r["train"].update(seed="42"),
        lambda r: r.update(job_id=123),
        lambda r: r.update(job_id=""),
        lambda r: r.update(lora=None),
    ],
)
def test_malformed_job_specs_return_400(client, mutate):
    req = make_request()
    mutate(req)
    r = client.post("/v1/jobs", json=req)
    assert r.status_code == 400, r.text


@pytest.mark.parametrize(
    "raw,ctype",
    [
        (b"", "application/json"),
        (b"{not json", "application/json"),
        (b"[]", "application/json"),
        (b"null", "application/json"),
        (b"\xff\xfe", "application/json"),
        (b"tier=fast", "application/x-www-form-urlencoded"),
    ],
)
def test_malformed_bodies_return_400(client, raw, ctype):
    r = client.post("/v1/jobs", content=raw, headers={"Content-Type": ctype})
    assert r.status_code == 400


def test_validation_errors_do_not_echo_training_data(client):
    req = make_request()
    req["examples"][0] = {"instruction": "SECRET-INSTRUCTION", "output": 7}
    r = client.post("/v1/jobs", json=req)
    assert r.status_code == 400
    assert "SECRET-INSTRUCTION" not in r.text


# Full valid parameter space ---------------------------------------------------
@pytest.mark.parametrize("rank", [4, 5, 8, 16, 33, 64])
def test_all_ranks_accepted(client, rank):
    lora = {"r": rank, "alpha": 2 * rank, "targets": list(ALLOWED_TARGET_MODULES)}
    submit(client, lora=lora)


def test_float_alpha_equal_to_twice_rank_accepted(client):
    submit(client, lora={"r": 8, "alpha": 16.0, "targets": ["o_proj"]})


@pytest.mark.parametrize(
    "train",
    [
        {"lr": 0.0001, "epochs": 1, "batch_size": 1, "max_len": 128, "seed": 0},
        {"lr": 0.0002, "epochs": 2, "batch_size": 16, "max_len": 1024, "seed": -7},
        {"lr": 1.5e-4, "epochs": 1, "batch_size": 3, "max_len": 500, "seed": 2**63},
        {"lr": 2e-4, "epochs": 2, "batch_size": 7, "max_len": 1000, "seed": 123456789},
    ],
)
def test_train_parameter_space_accepted(client, train):
    submit(client, train=train)


def test_small_smoke_dataset_and_optional_input(client):
    examples = [{"instruction": "hi", "output": "hello"}, {"instruction": "x", "input": None, "output": "y"}]
    body = submit(client, examples=examples, train={**make_request()["train"], "batch_size": 16})
    status = client.get(f"/v1/jobs/{body['job_id']}", headers={"Authorization": f"Bearer {body['token']}"})
    assert status.json()["total_steps"] == math.ceil(2 / 16) * 2


def test_unknown_extra_fields_are_ignored(client):
    submit(client, extra_field={"anything": 1})


# 5/6/7. Identifiers and tokens -------------------------------------------------
def test_server_ids_unique_and_tokens_independent(client):
    bodies = [submit(client) for _ in range(30)]
    ids = {b["job_id"] for b in bodies}
    tokens = {b["token"] for b in bodies}
    assert len(ids) == 30 and len(tokens) == 30
    for b in bodies:
        assert len(b["token"]) >= 40  # 32 random bytes, urlsafe base64
        assert b["token"] not in b["job_id"] and b["job_id"] not in b["token"]


def test_duplicate_client_ids_are_independent_jobs(client):
    a = submit(client, job_id="same")
    b = submit(client, job_id="same")
    assert a["job_id"] != b["job_id"] and a["token"] != b["token"]
    # Each token works only for its own job.
    assert client.get(f"/v1/jobs/{a['job_id']}", headers={"Authorization": f"Bearer {a['token']}"}).status_code == 200
    assert client.get(f"/v1/jobs/{a['job_id']}", headers={"Authorization": f"Bearer {b['token']}"}).status_code == 404


# 20. Concurrent submissions -------------------------------------------------------
def test_concurrent_submissions(client):
    def post(i: int):
        return client.post("/v1/jobs", json=make_request(job_id=f"c{i % 3}", tier="fast" if i % 2 else "batch"))

    with ThreadPoolExecutor(max_workers=16) as pool:
        responses = list(pool.map(post, range(64)))
    assert all(r.status_code == 200 for r in responses)
    bodies = [r.json() for r in responses]
    assert len({b["job_id"] for b in bodies}) == 64
    assert len({b["token"] for b in bodies}) == 64
    assert client.app.state.services.registry.counters()["jobs_total"] == 64
