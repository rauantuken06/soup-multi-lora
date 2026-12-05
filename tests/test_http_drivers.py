"""Regression tests for the HTTP drivers used by GPU tests and Kaggle notebooks.

Bug found during Phase 3/4 Kaggle validation: the comparison test and the
notebook's smoke cell polled ``/v1/jobs/{client job_id}``. The service
generates its own ``job_id``, so those requests could only return 404. These
tests run both drivers against the real app (with the test-only FakeEngine).
They check that every request uses the server ID, that the client ID stays a
local key, and that a wrong ID fails at once instead of polling until timeout.

The generated notebooks must also match their generators.
"""

from __future__ import annotations

import ast
import io
import json
import runpy
import shutil
import sys
import tarfile
import time
from pathlib import Path

import pytest

from src.core.config import Settings
from tests.helpers import auth, client_for, make_request
from tests.http_driver import Submitted, download_adapter, drive_jobs, get_status

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, num_workers=2, worker_poll_interval_s=0.01)


def plan(n: int = 3) -> list[tuple[float, dict]]:
    return [(0.0, make_request(job_id=f"client-{i}", tier="batch" if i % 2 else "fast")) for i in range(n)]


# --------------------------------------------------------------------------- tests/http_driver.py
def test_driver_polls_and_downloads_with_server_ids(tmp_path):
    with client_for(settings(tmp_path)) as c:
        sub, status = drive_jobs(c, plan(), timeout_s=10, poll_s=0.01)
        assert set(sub) == set(status) == {"client-0", "client-1", "client-2"}
        for key, s in sub.items():
            assert s.job_id != key  # the service generated its own id
            assert status[key]["status"] == "done"
            with tarfile.open(fileobj=io.BytesIO(download_adapter(c, s)), mode="r:") as tf:
                assert sorted(m.name for m in tf.getmembers()) == ["adapter_config.json", "adapter_model.safetensors"]


def test_driver_fails_fast_when_a_client_id_is_used_as_server_id(tmp_path):
    with client_for(settings(tmp_path)) as c:
        sub, _ = drive_jobs(c, plan(1), timeout_s=10, poll_s=0.01)
        real = sub["client-0"]
        wrong = Submitted(key=real.key, job_id=real.key, token=real.token, t_submit=real.t_submit)
        t0 = time.time()
        with pytest.raises(AssertionError, match="returned 404"):
            get_status(c, wrong)
        with pytest.raises(AssertionError, match="returned 404"):
            download_adapter(c, wrong)
        assert time.time() - t0 < 2.0


def test_driver_rejects_duplicate_client_ids_and_bad_posts(tmp_path):
    with client_for(settings(tmp_path)) as c:
        dup = [(0.0, make_request(job_id="same")), (0.0, make_request(job_id="same"))]
        with pytest.raises(ValueError, match="unique"):
            drive_jobs(c, dup, timeout_s=5)
        bad = [(0.0, make_request(job_id="bad", lora={"r": 3, "alpha": 6, "targets": ["q_proj"]}))]
        with pytest.raises(AssertionError, match="returned 400"):
            drive_jobs(c, bad, timeout_s=5)


def test_duplicate_client_ids_from_other_clients_stay_independent(tmp_path):
    """Contract (docs/requirements.md): duplicate client ids create independent jobs."""
    with client_for(settings(tmp_path)) as c:
        a = c.post("/v1/jobs", json=make_request(job_id="dup"))
        b = c.post("/v1/jobs", json=make_request(job_id="dup"))
        assert a.status_code == b.status_code == 200
        assert a.json()["job_id"] != b.json()["job_id"]
        assert c.get(f"/v1/jobs/{a.json()['job_id']}", headers=auth(b.json()["token"])).status_code == 404


# --------------------------------------------------------------------------- notebook smoke driver
def _notebook_function(nb_path: Path, name: str):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                ns: dict = {"time": time}
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(nb_path), "exec"), ns)
                return ns[name]
    raise AssertionError(f"{name} not found in {nb_path.name}")


def _http_shim(client):
    """The notebook's ``http(method, path, body, token, raw, timeout) -> (code, body)`` over TestClient."""

    def http(method, path, body=None, token=None, raw=False, timeout=30):
        r = client.request(method, path, json=body, headers=auth(token) if token else {})
        if raw:
            return r.status_code, r.content
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, r.content

    return http


@pytest.mark.parametrize("notebook", ["phase3_phase4_validation.ipynb", "phase5_validation.ipynb"])
def test_notebook_smoke_driver_uses_server_ids(tmp_path, notebook):
    drive = _notebook_function(NOTEBOOKS / notebook, "drive_jobs_http")
    with client_for(settings(tmp_path)) as c:
        calls: list[tuple[str, str]] = []
        http = _http_shim(c)

        def recording(method, path, *a, **kw):
            calls.append((method, path))
            return http(method, path, *a, **kw)

        sub, status = drive(recording, plan(), timeout_s=10, poll_s=0.01, log=lambda *_: None)
        assert {k: v["status"] for k, v in status.items()} == {f"client-{i}": "done" for i in range(3)}
        server_ids = {s["job_id"] for s in sub.values()}
        polled = {p.rsplit("/", 1)[-1] for m, p in calls if m == "GET"}
        assert polled and polled <= server_ids  # never a client id
        assert not polled & {"client-0", "client-1", "client-2"}


@pytest.mark.parametrize("notebook", ["phase3_phase4_validation.ipynb", "phase5_validation.ipynb"])
def test_notebook_smoke_driver_fails_fast_on_404(notebook):
    drive = _notebook_function(NOTEBOOKS / notebook, "drive_jobs_http")

    def http(method, path, body=None, token=None, raw=False, timeout=30):
        if method == "POST":
            return 200, {"job_id": "srv-1", "token": "t" * 32}
        return 404, b'{"detail":"Not Found"}'

    t0 = time.time()
    with pytest.raises(AssertionError, match="HTTP 404"):
        drive(http, [(0.0, {"job_id": "c1"})], timeout_s=30, poll_s=0.01, log=lambda *_: None)
    assert time.time() - t0 < 2.0


# --------------------------------------------------------------------------- generated notebooks
@pytest.mark.parametrize("generator, notebook", [
    ("make_phase2_smoke.py", "phase2_smoke.ipynb"),
    ("make_phase3_phase4_validation.py", "phase3_phase4_validation.ipynb"),
    ("make_harness_run.py", "harness_run.ipynb"),
    ("make_phase5_validation.py", "phase5_validation.ipynb"),
])
def test_generated_notebook_matches_its_generator(tmp_path, generator, notebook):
    shutil.copy(NOTEBOOKS / generator, tmp_path / generator)
    shutil.copy(NOTEBOOKS / "nb_common.py", tmp_path / "nb_common.py")  # shared cell code
    sys.path.insert(0, str(tmp_path))
    try:
        sys.modules.pop("nb_common", None)
        runpy.run_path(str(tmp_path / generator), run_name="__main__")
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("nb_common", None)
    produced = (tmp_path / notebook).read_text(encoding="utf-8")
    assert produced == (NOTEBOOKS / notebook).read_text(encoding="utf-8"), f"regenerate {notebook}"
    nb = json.loads(produced)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == [] and cell["execution_count"] is None
