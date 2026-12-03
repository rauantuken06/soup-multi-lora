"""Authorization on GET /v1/jobs/{id} and /adapter: uniform 404s, 409 when not ready."""

from __future__ import annotations

import pytest

from tests.helpers import auth, submit

PROTECTED = ["/v1/jobs/{id}", "/v1/jobs/{id}/adapter"]


def _assert_uniform_404(r):
    assert r.status_code == 404
    assert r.json() == {"detail": "Not Found"}


@pytest.mark.parametrize("path", PROTECTED)
def test_missing_token_returns_404(client, path):
    job = submit(client)
    _assert_uniform_404(client.get(path.format(id=job["job_id"])))


@pytest.mark.parametrize("path", PROTECTED)
@pytest.mark.parametrize(
    "header",
    [
        "Bearer wrong-token",
        "Bearer ",
        "Bearer",
        "Basic dXNlcjpwYXNz",
        "",
        "{token}",  # right token without the scheme
        "Bearer {token}x",
        "Bearer {prefix}",
    ],
)
def test_wrong_token_returns_404(client, path, header):
    job = submit(client)
    value = header.format(token=job["token"], prefix=job["token"][:-1])
    _assert_uniform_404(client.get(path.format(id=job["job_id"]), headers={"Authorization": value}))


@pytest.mark.parametrize("path", PROTECTED)
def test_cross_job_token_returns_404(client, path):
    a = submit(client)
    b = submit(client)
    _assert_uniform_404(client.get(path.format(id=a["job_id"]), headers=auth(b["token"])))


@pytest.mark.parametrize("path", PROTECTED)
def test_unknown_job_returns_404(client, path):
    job = submit(client)
    _assert_uniform_404(client.get(path.format(id="job_doesnotexist"), headers=auth(job["token"])))
    _assert_uniform_404(client.get(path.format(id="job_doesnotexist")))


def test_bearer_scheme_case_insensitive(client):
    job = submit(client)
    r = client.get(f"/v1/jobs/{job['job_id']}", headers={"Authorization": f"bearer {job['token']}"})
    assert r.status_code == 200


def test_status_contract_for_queued_job(client):
    job = submit(client)  # 10 examples, batch 4, 2 epochs
    r = client.get(f"/v1/jobs/{job['job_id']}", headers=auth(job["token"]))
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"status", "done_steps", "total_steps", "loss", "done_at"}
    assert body["status"] in {"queued", "running"}
    assert body["done_steps"] == 0
    assert body["total_steps"] == 6
    assert body["loss"] is None and body["done_at"] is None


def test_adapter_not_ready_returns_409(client):
    job = submit(client)
    r = client.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job["token"]))
    assert r.status_code == 409
