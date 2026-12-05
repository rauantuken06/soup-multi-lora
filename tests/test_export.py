"""Adapter archive layout and atomic packaging, plus end-to-end download."""

from __future__ import annotations

import io
import json
import os
import tarfile
import threading
import time

import pytest

from src.adapters.export import ArtifactError, package_adapter, validate_adapter_dir, validate_adapter_tar
from src.core.jobs import JobStatus
from tests.fakes import FakeEngine, write_minimal_safetensors
from tests.helpers import auth, client_for, submit, wait_for_status

EXPECTED = ["adapter_config.json", "adapter_model.safetensors"]
VALID_CONFIG = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}


def _adapter_dir(tmp_path):
    d = tmp_path / "staging"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps(VALID_CONFIG))
    write_minimal_safetensors(d / "adapter_model.safetensors")
    return d


# 15. Exact archive member names --------------------------------------------------
def test_tar_contains_exactly_two_regular_root_files(tmp_path):
    src = _adapter_dir(tmp_path)
    out = package_adapter(src, tmp_path / "out" / "job.tar")
    with tarfile.open(out, mode="r:") as tar:  # raises if compressed
        members = tar.getmembers()
        assert sorted(m.name for m in members) == EXPECTED
        assert all(m.isreg() for m in members)
        for m in members:
            assert tar.extractfile(m).read() == (src / m.name).read_bytes()
    validate_adapter_tar(out)
    assert os.listdir(out.parent) == ["job.tar"]  # no temp leftovers


def test_rejects_extra_or_missing_files(tmp_path):
    src = _adapter_dir(tmp_path)
    (src / "README.md").write_text("x")
    with pytest.raises(ArtifactError):
        package_adapter(src, tmp_path / "x.tar")
    (src / "README.md").unlink()
    (src / "adapter_config.json").unlink()
    with pytest.raises(ArtifactError):
        package_adapter(src, tmp_path / "x.tar")
    assert not (tmp_path / "x.tar").exists()


def test_rejects_subdirectory_and_invalid_contents(tmp_path):
    src = _adapter_dir(tmp_path)
    (src / "adapter_config.json").unlink()
    (src / "adapter_config.json").mkdir()
    with pytest.raises(ArtifactError):
        validate_adapter_dir(src)

    src2 = tmp_path / "s2"
    src2.mkdir()
    (src2 / "adapter_config.json").write_text("[1, 2]")
    write_minimal_safetensors(src2 / "adapter_model.safetensors")
    with pytest.raises(ArtifactError):
        validate_adapter_dir(src2)
    (src2 / "adapter_config.json").write_text("{}")
    (src2 / "adapter_model.safetensors").write_bytes(b"\x00" * 4)
    with pytest.raises(ArtifactError):
        validate_adapter_dir(src2)


def test_validate_tar_rejects_bad_layouts(tmp_path):
    def build(names, dirs=()):
        p = tmp_path / f"t{len(os.listdir(tmp_path))}.tar"
        with tarfile.open(p, "w") as tar:
            for d in dirs:
                info = tarfile.TarInfo(d)
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            for n in names:
                info = tarfile.TarInfo(n)
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
        return p

    for bad in [
        build(EXPECTED + ["README.md"]),
        build(["adapter_config.json"]),
        build(["x/adapter_config.json", "x/adapter_model.safetensors"]),
        build(EXPECTED, dirs=["x"]),
    ]:
        with pytest.raises(ArtifactError):
            validate_adapter_tar(bad)


def test_end_to_end_adapter_download(running_client):
    job = submit(running_client)
    status = wait_for_status(running_client, job, {"done", "failed"})
    assert status["status"] == "done"
    assert status["done_steps"] == status["total_steps"] == 6
    assert status["done_at"] is not None and status["loss"] is not None
    r = running_client.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job["token"]))
    assert r.status_code == 200
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:") as tar:
        assert sorted(tar.getnames()) == EXPECTED
        cfg = json.load(tar.extractfile("adapter_config.json"))
        assert cfg["r"] == 8 and cfg["lora_alpha"] == 16


def test_job_not_done_if_artifact_invalid(settings):
    engine = FakeEngine(extra_file=True)
    with client_for(settings, engine) as c:
        job = submit(c)
        status = wait_for_status(c, job, {"done", "failed"})
        assert status["status"] == "failed"
        assert c.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job["token"])).status_code == 409
    assert not list(settings.artifacts_dir.iterdir())


def test_engine_failure_marks_failed_and_worker_survives(settings):
    engine = FakeEngine(fail=True)
    with client_for(settings, engine) as c:
        a = submit(c)
        assert wait_for_status(c, a, {"done", "failed"})["status"] == "failed"
        engine.fail = False
        b = submit(c)
        assert wait_for_status(c, b, {"done", "failed"})["status"] == "done"


def test_status_never_done_before_artifact_exists(settings):
    """Poll aggressively: whenever status says done, the archive must be complete."""
    gate = threading.Event()
    with client_for(settings, FakeEngine(gate=gate)) as c:
        jobs = [submit(c) for _ in range(6)]
        gate.set()
        svc = c.app.state.services
        pending = {j["job_id"] for j in jobs}
        end = time.time() + 10
        while pending:
            assert time.time() < end, "jobs did not finish"
            for jid in list(pending):
                job = svc.registry.get(jid)
                if job.status is JobStatus.DONE:
                    validate_adapter_tar(job.artifact_path)
                    pending.discard(jid)
                elif job.status is JobStatus.FAILED:
                    pytest.fail("unexpected failure")
