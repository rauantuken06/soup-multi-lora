"""GET /v1/stats safety and production-readiness behavior."""

from __future__ import annotations

import ast
import json
import pathlib

import pytest

from src.core.config import Settings
from src.engine.factory import build_production_engine
from src.engine.interfaces import UnavailableEngine
from tests.fakes import FakeEngine
from tests.helpers import client_for, make_request, submit, wait_for_status

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


# 18. Safe metrics output --------------------------------------------------------
def test_stats_ready_and_free_of_sensitive_data(running_client):
    secret_text = "TOP-SECRET-TRAINING-TEXT"
    req = make_request(job_id="client-secret-id")
    req["examples"][0]["output"] = secret_text
    body = running_client.post("/v1/jobs", json=req).json()
    wait_for_status(running_client, body, {"done"})
    queued = submit(running_client, tier="batch")

    r = running_client.get("/v1/stats")
    assert r.status_code == 200
    stats = r.json()
    assert stats["ready"] is True and stats["engine"] == "test-fake"
    assert stats["jobs_total"] == 2
    assert stats["submitted_by_tier"] == {"fast": 1, "batch": 1}
    text = json.dumps(stats)
    for forbidden in [body["token"], queued["token"], body["job_id"], secret_text, "client-secret-id"]:
        assert forbidden not in text


# 19. Production readiness ---------------------------------------------------------
def _gpu_stack_missing() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return True
    return False


needs_cpu_only_env = pytest.mark.skipif(not _gpu_stack_missing(), reason="GPU stack installed")


@needs_cpu_only_env
def test_production_engine_without_gpu_stack_is_never_ready():
    engine = build_production_engine(Settings())
    assert isinstance(engine, UnavailableEngine)
    assert engine.is_ready() is False


@needs_cpu_only_env
def test_production_service_reports_not_ready(tmp_path):
    with client_for(Settings(data_dir=tmp_path), build_production_engine(Settings())) as c:
        assert c.get("/v1/stats").status_code == 503
        # Submissions are refused rather than silently queued forever.
        assert c.post("/v1/jobs", json=make_request()).status_code == 503
        # Invalid requests are still rejected as 400.
        assert c.post("/v1/jobs", json=make_request(tier="x")).status_code == 400
        assert c.app.state.services.pool.started is False


def test_not_ready_engine_starts_no_workers(tmp_path):
    with client_for(Settings(data_dir=tmp_path), FakeEngine(ready=False)) as c:
        assert c.get("/v1/stats").status_code == 503
        assert c.app.state.services.pool.started is False


def test_default_app_uses_production_engine():
    from src.engine.gpu_engine import GpuTrainingEngine
    from src.main import app

    assert isinstance(app.state.services.engine, (UnavailableEngine, GpuTrainingEngine))
    if _gpu_stack_missing():
        assert isinstance(app.state.services.engine, UnavailableEngine)


def test_src_never_imports_test_code():
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            for mod in modules:
                assert mod.split(".")[0] not in {"tests", "conftest", "pytest"}, (path, mod)
        assert "FakeEngine" not in path.read_text(encoding="utf-8"), path


def test_unknown_route_404_matches_auth_404(running_client):
    r = running_client.get("/v1/nope")
    assert r.status_code == 404 and r.json() == {"detail": "Not Found"}
