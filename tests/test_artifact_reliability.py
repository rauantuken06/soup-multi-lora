"""Phase 5 P0: artifact integrity, storage failures, async export and liveness.

Every failure must end in ``failed`` with a classified reason, never in a
published damaged archive and never in a job that stays ``running``.
"""

from __future__ import annotations

import errno
import json
import os
import struct
import tarfile
import threading
import time
from collections import namedtuple
from pathlib import Path

import pytest

from src.adapters import export as export_mod
from src.adapters.export import (
    ArtifactError,
    ArtifactStorageError,
    failure_reason,
    package_adapter,
    remove_stale_temporaries,
    validate_adapter_dir,
    validate_safetensors,
)
from src.adapters.store import ArtifactStore
from src.core.config import Settings
from src.core.jobs import JobStatus
from src.engine.interfaces import TrainOutcome
from tests.fakes import FakeEngine, safetensors_bytes, write_fake_adapter, write_minimal_safetensors
from tests.helpers import auth, client_for, make_job, submit, wait_for_status

CONFIG = {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}
NAMES = ["adapter_config.json", "adapter_model.safetensors"]


def staging(tmp_path: Path, name: str = "s", weights: bytes | None = None, config: dict | None = None) -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps(config or CONFIG))
    if weights is None:
        write_minimal_safetensors(d / "adapter_model.safetensors", r=8, fan=16)
    else:
        (d / "adapter_model.safetensors").write_bytes(weights)
    return d


def good_weights() -> bytes:
    return safetensors_bytes({"m.lora_A.weight": [8, 16], "m.lora_B.weight": [32, 8]}, {"format": "pt"})


# ------------------------------------------------------------------ safetensors integrity
@pytest.mark.parametrize("cut", [0, 4, 7, 8, 20, -1, -4, -64])
def test_every_truncation_of_a_safetensors_file_is_rejected(tmp_path, cut):
    """The official evaluator's two errors (header too small, file not fully covered) are caught here."""
    blob = good_weights()
    d = staging(tmp_path, weights=blob[:cut] if cut >= 0 else blob[:len(blob) + cut])
    with pytest.raises(ArtifactError):
        validate_adapter_dir(d)
    with pytest.raises(ArtifactError):
        package_adapter(d, tmp_path / "out" / "a.tar")
    assert not (tmp_path / "out" / "a.tar").exists()


def test_complete_file_is_accepted_and_shapes_are_returned(tmp_path):
    d = staging(tmp_path, weights=good_weights())
    assert validate_safetensors(d / "adapter_model.safetensors") == {"m.lora_A.weight": [8, 16], "m.lora_B.weight": [32, 8]}
    validate_adapter_dir(d)


def _raw(header: dict, data: bytes) -> bytes:
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + data


@pytest.mark.parametrize("header,data", [
    # trailing bytes after the last tensor
    ({"a.lora_A.weight": {"dtype": "F32", "shape": [8, 1], "data_offsets": [0, 32]},
      "a.lora_B.weight": {"dtype": "F32", "shape": [1, 8], "data_offsets": [32, 64]}}, bytes(72)),
    # gap between tensors
    ({"a.lora_A.weight": {"dtype": "F32", "shape": [8, 1], "data_offsets": [0, 32]},
      "a.lora_B.weight": {"dtype": "F32", "shape": [1, 8], "data_offsets": [40, 72]}}, bytes(72)),
    # overlapping tensors
    ({"a.lora_A.weight": {"dtype": "F32", "shape": [8, 1], "data_offsets": [0, 32]},
      "a.lora_B.weight": {"dtype": "F32", "shape": [1, 8], "data_offsets": [16, 48]}}, bytes(48)),
    # range does not match dtype x shape
    ({"a.lora_A.weight": {"dtype": "F32", "shape": [8, 2], "data_offsets": [0, 32]},
      "a.lora_B.weight": {"dtype": "F32", "shape": [1, 8], "data_offsets": [32, 64]}}, bytes(64)),
    # unknown dtype
    ({"a.lora_A.weight": {"dtype": "Q4", "shape": [8, 1], "data_offsets": [0, 32]}}, bytes(32)),
    # no tensors
    ({"__metadata__": {"format": "pt"}}, b""),
    # not a JSON object
    ([], b""),
])
def test_structurally_invalid_safetensors_are_rejected(tmp_path, header, data):
    d = staging(tmp_path, weights=_raw(header, data))
    with pytest.raises(ArtifactError):
        validate_adapter_dir(d)


@pytest.mark.parametrize("tensors", [
    {"m.lora_A.weight": [8, 16]},                                   # A without B
    {"m.lora_A.weight": [4, 16], "m.lora_B.weight": [32, 4]},        # rank differs from config r=8
    {"m.lora_A.weight": [8, 16], "m.lora_B.weight": [32, 8], "m.bias": [32]},  # foreign tensor
])
def test_lora_pairs_must_match_the_config(tmp_path, tensors):
    d = staging(tmp_path, weights=safetensors_bytes(tensors))
    with pytest.raises(ArtifactError):
        validate_adapter_dir(d)


@pytest.mark.parametrize("config", [
    {"peft_type": "IA3", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]},
    {"peft_type": "LORA", "r": 0, "lora_alpha": 16, "target_modules": ["q_proj"]},
    {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": []},
    {"peft_type": "LORA", "r": 8, "target_modules": ["q_proj"]},
])
def test_invalid_configs_are_rejected(tmp_path, config):
    with pytest.raises(ArtifactError):
        validate_adapter_dir(staging(tmp_path, config=config))


# ------------------------------------------------------------------ storage failures
def test_insufficient_space_fails_before_writing(tmp_path, monkeypatch):
    d = staging(tmp_path)
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(export_mod.shutil, "disk_usage", lambda _p: Usage(10, 10, 1000))
    with pytest.raises(ArtifactStorageError) as ei:
        package_adapter(d, tmp_path / "out" / "a.tar")
    assert ei.value.reason == "InsufficientStorage"
    assert failure_reason(ei.value) == "InsufficientStorage"
    assert os.listdir(tmp_path / "out") == []


@pytest.mark.parametrize("where", ["write", "fsync", "replace"])
def test_enospc_during_publication_leaves_nothing_behind(tmp_path, monkeypatch, where):
    d = staging(tmp_path)

    def boom(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")

    if where == "write":
        real_addfile = tarfile.TarFile.addfile
        state = {"n": 0}

        def addfile(self, info, fileobj=None):
            state["n"] += 1
            if state["n"] == 2:  # the weights: the archive is half written
                boom()
            return real_addfile(self, info, fileobj)

        monkeypatch.setattr(tarfile.TarFile, "addfile", addfile)
    elif where == "fsync":
        monkeypatch.setattr(export_mod.os, "fsync", boom)
    else:
        monkeypatch.setattr(export_mod.os, "replace", boom)
    with pytest.raises(ArtifactStorageError) as ei:
        package_adapter(d, tmp_path / "out" / "a.tar")
    assert ei.value.reason == "InsufficientStorage"
    assert os.listdir(tmp_path / "out") == []  # no temporary, no archive


def test_generic_io_error_is_classified(tmp_path, monkeypatch):
    d = staging(tmp_path)
    monkeypatch.setattr(export_mod.os, "fsync", lambda *_: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error")))
    with pytest.raises(ArtifactStorageError) as ei:
        package_adapter(d, tmp_path / "out" / "a.tar")
    assert ei.value.reason == "StorageIOError"


def test_archive_is_verified_before_publication(tmp_path, monkeypatch):
    d = staging(tmp_path)
    monkeypatch.setattr(export_mod, "_verify_tar", lambda *_: (_ for _ in ()).throw(ArtifactError("bad")))
    with pytest.raises(ArtifactError):
        package_adapter(d, tmp_path / "out" / "a.tar")
    assert os.listdir(tmp_path / "out") == []


def test_stale_temporaries_are_removed_and_nothing_else(tmp_path):
    (tmp_path / ".job_1.tar.0123456789abcdef.tmp").write_bytes(b"partial")
    (tmp_path / "job_2.tar").write_bytes(b"published")
    (tmp_path / "notes.tmp").write_bytes(b"not ours: no leading dot")
    assert remove_stale_temporaries(tmp_path) == 1
    assert sorted(os.listdir(tmp_path)) == ["job_2.tar", "notes.tmp"]
    assert remove_stale_temporaries(tmp_path / "missing") == 0


def test_concurrent_exports_are_isolated_and_complete(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts", tmp_path / "staging")
    store.prepare()
    dirs = []
    for i in range(16):
        d = store.staging_dir(f"job_{i}")
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text(json.dumps({**CONFIG, "r": 4 + i}))
        write_minimal_safetensors(d / "adapter_model.safetensors", r=4 + i, fan=8 + i)
        dirs.append(d)
    errors = []
    barrier = threading.Barrier(16)

    def run(i):
        try:
            barrier.wait()
            store.publish(dirs[i], f"job_{i}")
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sorted(os.listdir(store.artifacts_dir)) == sorted(f"job_{i}.tar" for i in range(16))
    for i in range(16):
        with tarfile.open(store.artifact_path(f"job_{i}"), "r:") as tar:
            assert json.load(tar.extractfile("adapter_config.json"))["r"] == 4 + i
            assert tar.extractfile("adapter_model.safetensors").read() == (dirs[i] / "adapter_model.safetensors").read_bytes()
    assert store.stats()["published"] == 16


# ------------------------------------------------------------------ service level
class TruncatingEngine(FakeEngine):
    """Writes the adapter, then truncates the weights (as a full disk would)."""

    def train(self, job, ctx):
        out = super().train(job, ctx)
        w = ctx.output_dir / "adapter_model.safetensors"
        w.write_bytes(w.read_bytes()[:-5])
        return out


class DeferredEngine(FakeEngine):
    """Returns a deferred export (async export path); optionally fails mid-write."""

    def __init__(self, *a, fail_export: bool = False, delay: float = 0.0, **k):
        super().__init__(*a, **k)
        self.fail_export = fail_export
        self.delay = delay

    def train(self, job, ctx):
        for step in range(job.done_steps + 1, job.total_steps + 1):
            ctx.report_step(step, 1.0 / step)

        def export(out_dir: Path) -> None:
            time.sleep(self.delay)
            write_fake_adapter(out_dir, job)
            if self.fail_export:
                (out_dir / "adapter_model.safetensors").write_bytes(b"\x01\x02")  # interrupted serialization
                raise OSError(errno.ENOSPC, "No space left on device")

        return TrainOutcome(export=export, real_tokens=100)


def test_truncated_weights_fail_the_job_and_are_never_published(settings):
    with client_for(settings, TruncatingEngine()) as c:
        job = submit(c)
        status = wait_for_status(c, job, {"done", "failed"})
        assert status["status"] == "failed"
        assert c.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job["token"])).status_code == 409
        stats = c.get("/v1/stats").json()["artifacts"]
        assert stats["failures"] == {"ArtifactInvalid": 1} and stats["published"] == 0
        assert c.app.state.services.registry.get(job["job_id"]).error == "ArtifactInvalid"
    assert list(settings.artifacts_dir.iterdir()) == []
    assert list(settings.staging_dir.iterdir()) == []


def test_disk_full_fails_the_job_with_an_actionable_reason(settings, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(export_mod.shutil, "disk_usage", lambda _p: Usage(10, 10, 100))
    with client_for(settings, FakeEngine()) as c:
        job = submit(c)
        assert wait_for_status(c, job, {"done", "failed"})["status"] == "failed"
        assert c.app.state.services.registry.get(job["job_id"]).error == "InsufficientStorage"
        body = c.get("/v1/stats").json()
        assert body["artifacts"]["failures"] == {"InsufficientStorage": 1}
        assert str(settings.data_dir) not in json.dumps(body)  # never a path
        # The worker survives: once space is back, the next job succeeds.
        monkeypatch.undo()
        later = submit(c)
        assert wait_for_status(c, later, {"done", "failed"})["status"] == "done"


@pytest.mark.parametrize("async_export", [False, True])
def test_deferred_export_publishes_before_done(tmp_path, async_export):
    s = Settings(data_dir=tmp_path, num_workers=2, worker_poll_interval_s=0.02, async_export=async_export)
    with client_for(s, DeferredEngine(delay=0.05)) as c:
        jobs = [submit(c) for _ in range(6)]
        svc = c.app.state.services
        end = time.time() + 10
        pending = {j["job_id"] for j in jobs}
        while pending:
            assert time.time() < end
            for jid in list(pending):
                job = svc.registry.get(jid)
                if job.status is JobStatus.DONE:
                    assert job.artifact_path.is_file()
                    pending.discard(jid)
                assert job.status is not JobStatus.FAILED
            time.sleep(0.005)
        workers = c.get("/v1/stats").json()["workers_stats"]
        assert sum(w["completion"]["completed"] for w in workers.values()) == 6
        assert all(w["completion"]["async"] is async_export for w in workers.values())


@pytest.mark.parametrize("async_export", [False, True])
def test_interrupted_serialization_fails_the_job(tmp_path, async_export):
    s = Settings(data_dir=tmp_path, num_workers=1, worker_poll_interval_s=0.02, async_export=async_export)
    with client_for(s, DeferredEngine(fail_export=True)) as c:
        job = submit(c)
        assert wait_for_status(c, job, {"done", "failed"})["status"] == "failed"
        assert c.app.state.services.registry.get(job["job_id"]).error == "InsufficientStorage"
        assert c.get("/v1/stats").json()["artifacts"]["failures"] == {"InsufficientStorage": 1}
    assert list((tmp_path / "artifacts").iterdir()) == []
    assert list((tmp_path / "staging").iterdir()) == []


def test_async_shutdown_drains_pending_exports(tmp_path):
    s = Settings(data_dir=tmp_path, num_workers=1, worker_poll_interval_s=0.02, async_export=True)
    with client_for(s, DeferredEngine(delay=0.2)) as c:
        job = submit(c)
        svc = c.app.state.services
        end = time.time() + 5
        while svc.registry.get(job["job_id"]).done_steps < 6:
            assert time.time() < end
            time.sleep(0.01)
    # Leaving the client stopped the service: the pending export was finished, not dropped.
    assert svc.registry.get(job["job_id"]).status is JobStatus.DONE


def test_startup_removes_stale_temporaries(settings):
    settings.artifacts_dir.mkdir(parents=True)
    stale = settings.artifacts_dir / ".job_x.tar.deadbeefdeadbeef.tmp"
    stale.write_bytes(b"partial")
    with client_for(settings, FakeEngine()) as c:
        assert not stale.exists()
        assert c.get("/v1/stats").json()["artifacts"]["stale_temporaries_removed"] == 1


def test_startup_removes_unreachable_artifacts_of_a_previous_process(settings, tmp_path):
    """Jobs live in memory only: a previous process's archives can never be downloaded again."""
    settings.artifacts_dir.mkdir(parents=True)
    settings.staging_dir.mkdir(parents=True)
    old_tar = settings.artifacts_dir / "old-job.tar"
    old_tar.write_bytes(b"x" * 1000)
    (settings.staging_dir / "old-job").mkdir()
    (settings.staging_dir / "old-job" / "adapter_model.safetensors").write_bytes(b"x")
    keep = settings.artifacts_dir / "README.txt"  # not ours: never touched
    keep.write_text("keep")
    outside = tmp_path / "outside.tar"
    outside.write_bytes(b"x")
    with client_for(settings, FakeEngine()) as c:
        assert not old_tar.exists() and not (settings.staging_dir / "old-job").exists()
        assert keep.exists() and outside.exists()
        assert c.get("/v1/stats").json()["artifacts"]["orphans_removed"] == 2
        job = submit(c)  # the new process still works normally
        wait_for_status(c, job, {"done"}, timeout=10)
        assert c.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job["token"])).status_code == 200


# ------------------------------------------------------------------ liveness
def test_seconds_since_progress_tracks_the_last_step():
    now = {"t": 100.0}
    job = make_job()
    job._progress_clock = lambda: now["t"]
    assert job.seconds_since_progress() == 0.0
    job.start(0)
    now["t"] = 103.5
    assert job.seconds_since_progress() == pytest.approx(3.5)
    job.report_step(1, 1.0)
    now["t"] = 104.0
    assert job.seconds_since_progress() == pytest.approx(0.5)


def test_stats_report_the_longest_stall_of_running_jobs(settings):
    gate = threading.Event()
    with client_for(settings, FakeEngine(gate=gate)) as c:
        submit(c)
        time.sleep(0.3)
        stall = c.get("/v1/stats").json()["running_max_seconds_since_progress"]
        gate.set()
    assert stall >= 0.2


# ------------------------------------------------------------------ async completion: races and shutdown
def trained_job(seq):
    job = make_job(seq=seq, n=4, batch_size=4, epochs=1)
    job.start(0)
    job.report_step(job.total_steps, 1.0)
    return job


def good_export(job):
    return lambda out: write_fake_adapter(out, job)


class Recorder:
    def __init__(self):
        self.done, self.failed, self.cleaned = [], [], []

    def on_done(self, job):
        self.done.append(job.id)

    def on_failed(self, job, reason):
        from src.core.jobs import InvalidTransition

        try:
            job.mark_failed(reason)
        except InvalidTransition:
            return
        self.failed.append((job.id, reason))

    def cleanup(self, job):
        self.cleaned.append(job.id)


def completer(tmp_path, rec, **kw):
    from src.workers.completion import Completer

    store = ArtifactStore(tmp_path / "artifacts", tmp_path / "staging")
    store.prepare()
    return store, Completer(store, rec.on_done, rec.on_failed, rec.cleanup, async_export=True, **kw)


def test_drain_is_bounded_when_the_writer_is_stuck_and_the_queue_is_full(tmp_path):
    rec = Recorder()
    store, comp = completer(tmp_path, rec, max_pending=1)
    gate = threading.Event()
    stuck, queued = trained_job(1), trained_job(2)

    def blocking(out):
        gate.wait(10)
        write_fake_adapter(out, stuck)

    comp.complete(stuck, blocking)  # the writer picks it up and blocks
    time.sleep(0.05)
    comp.complete(queued, good_export(queued))  # fills the queue (max 1)
    t0 = time.time()
    comp.drain(timeout=0.3)
    assert time.time() - t0 < 2.0  # never blocks on the full queue
    assert stuck.status is JobStatus.FAILED and queued.status is JobStatus.FAILED
    assert {r for _, r in rec.failed} == {"ShutdownBeforeExport"}
    gate.set()  # the stuck export finishes late: the job stays failed and no archive is left
    deadline = time.time() + 5
    while comp._thread.is_alive() and time.time() < deadline:
        time.sleep(0.02)
    assert stuck.status is JobStatus.FAILED
    assert not store.artifact_path(stuck.id).exists() and not store.artifact_path(queued.id).exists()


def test_fail_after_done_never_deletes_the_published_archive(tmp_path):
    """Shutdown race: drain fails a job the writer has just marked done."""
    from src.scheduler.estimator import LinearWorkEstimator
    from src.scheduler.scheduler import Scheduler
    from src.workers.gpu_worker import GpuWorker

    s = Settings(data_dir=tmp_path)
    store = ArtifactStore(s.artifacts_dir, s.staging_dir)
    store.prepare()
    w = GpuWorker(0, "cuda:0", FakeEngine(), Scheduler(s, LinearWorkEstimator(s)), s, store=store)
    job = trained_job(3)
    w._completer.complete(job, good_export(job))  # sync mode: published and done
    assert job.status is JobStatus.DONE
    path = store.artifact_path(job.id)
    assert path.exists()
    # Simulate the losing side of the race: the status check passed just before mark_done.
    job_status = JobStatus.RUNNING
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(job), "status", property(lambda self: job_status))
        w._fail(job, "ShutdownBeforeExport")
    assert path.exists() and w.jobs_failed == 0
    assert job.artifact_path == path


def test_complete_after_drain_runs_inline(tmp_path):
    rec = Recorder()
    store, comp = completer(tmp_path, rec)
    first, late = trained_job(4), trained_job(5)
    comp.complete(first, good_export(first))
    comp.drain(timeout=5)
    comp.complete(late, good_export(late))  # e.g. a worker thread that outlived its join timeout
    assert first.status is JobStatus.DONE and late.status is JobStatus.DONE
    assert rec.cleaned == [first.id, late.id]


def test_on_done_errors_do_not_disturb_a_done_job(tmp_path):
    from src.workers.completion import Completer

    store = ArtifactStore(tmp_path / "a", tmp_path / "s")
    store.prepare()
    cleaned = []

    def boom(job):
        raise RuntimeError("counter bug")

    comp = Completer(store, boom, lambda j, r: j.mark_failed(r), lambda j: cleaned.append(j.id))
    job = trained_job(6)
    comp.complete(job, good_export(job))
    assert job.status is JobStatus.DONE and store.artifact_path(job.id).exists() and cleaned == [job.id]


@pytest.mark.parametrize("async_export", [False, True])
@pytest.mark.parametrize("failure", ["train", "export", "publish"])
def test_every_accepted_job_reaches_a_valid_terminal_state(tmp_path, async_export, failure):
    """Mixed outcomes through the real service: every job ends done (valid tar) or failed (no tar)."""
    from src.adapters.export import validate_adapter_tar

    class Engine(FakeEngine):
        def train(self, job, ctx):
            bad = job.seq % 3 == 0
            if failure == "train" and bad:
                raise RuntimeError("boom")
            out = super().train(job, ctx)
            if failure == "export" and bad:
                def export(out_dir):
                    raise OSError(errno.ENOSPC, "No space left on device")
                return TrainOutcome(export=export)
            if failure == "publish" and bad:
                (ctx.output_dir / "adapter_model.safetensors").write_bytes(b"\x00" * 7)  # truncated
            return out

    s = Settings(data_dir=tmp_path, async_export=async_export, worker_poll_interval_s=0.01)
    with client_for(s, Engine()) as c:
        jobs = [submit(c) for _ in range(9)]
        finals = [wait_for_status(c, j, {"done", "failed"}, timeout=15) for j in jobs]
        for j, st in zip(jobs, finals):
            r = c.get(f"/v1/jobs/{j['job_id']}/adapter", headers=auth(j["token"]))
            if st["status"] == "done":
                assert r.status_code == 200
                p = tmp_path / "check.tar"
                p.write_bytes(r.content)
                validate_adapter_tar(p)
            else:
                assert r.status_code == 409
        assert {f["status"] for f in finals} == {"done", "failed"}
        stats = c.get("/v1/stats").json()
        assert stats["jobs_by_status"].get("running", 0) == 0 and stats["jobs_by_status"].get("queued", 0) == 0
