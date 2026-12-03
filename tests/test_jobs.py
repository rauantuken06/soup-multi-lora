"""Job model: step math and thread-safe state machine."""

from __future__ import annotations

import math
import threading

import pytest

from src.core.jobs import InvalidTransition, JobStatus, compute_total_steps
from tests.helpers import make_job


# 13. Optimizer-step calculation --------------------------------------------------
@pytest.mark.parametrize(
    "n,bs,ep",
    [(1, 1, 1), (1, 16, 2), (10, 4, 2), (16, 16, 1), (17, 16, 1), (31, 8, 2), (1000, 7, 2), (5, 1, 2)],
)
def test_total_steps(n, bs, ep):
    assert compute_total_steps(n, bs, ep) == math.ceil(n / bs) * ep
    assert make_job(n=n, batch_size=bs, epochs=ep).total_steps == math.ceil(n / bs) * ep


def test_total_steps_api(running_client):
    from tests.helpers import auth, make_request

    req = make_request(train={"lr": 1e-4, "epochs": 2, "batch_size": 3, "max_len": 128, "seed": 1})
    req["examples"] = req["examples"][:7]
    body = running_client.post("/v1/jobs", json=req).json()
    status = running_client.get(f"/v1/jobs/{body['job_id']}", headers=auth(body["token"])).json()
    assert status["total_steps"] == math.ceil(7 / 3) * 2 == 6


@pytest.mark.parametrize("args", [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_total_steps_rejects_nonpositive(args):
    with pytest.raises(ValueError):
        compute_total_steps(*args)


# 14. Thread-safe transitions -----------------------------------------------------
def test_only_one_thread_can_start_a_job():
    for _ in range(20):
        job = make_job()
        barrier = threading.Barrier(16)
        wins: list[int] = []
        lock = threading.Lock()

        def attempt(i: int) -> None:
            barrier.wait()
            try:
                job.start(i)
                with lock:
                    wins.append(i)
            except InvalidTransition:
                pass

        threads = [threading.Thread(target=attempt, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(wins) == 1
        assert job.status is JobStatus.RUNNING and job.worker_id == wins[0]


def test_concurrent_progress_reads_are_consistent():
    job = make_job(n=400, batch_size=1, epochs=2)
    job.start(0)
    stop = threading.Event()
    bad: list[object] = []

    def reader() -> None:
        last = 0
        while not stop.is_set():
            s = job.snapshot()
            if s.done_steps < last or s.done_steps > s.total_steps:
                bad.append(s)
            if s.done_steps > 0 and s.loss != pytest.approx(1.0 / s.done_steps):
                bad.append(s)  # loss and step must come from the same update
            last = s.done_steps

    readers = [threading.Thread(target=reader) for _ in range(4)]
    for t in readers:
        t.start()
    for step in range(1, job.total_steps + 1):
        job.report_step(step, 1.0 / step)
    stop.set()
    for t in readers:
        t.join()
    assert not bad


def test_illegal_transitions_rejected(tmp_path):
    job = make_job(n=1, batch_size=1, epochs=1)
    with pytest.raises(InvalidTransition):
        job.pause()  # queued -> queued
    with pytest.raises(InvalidTransition):
        job.report_step(1, 0.5)  # not running
    job.start(0)
    with pytest.raises(InvalidTransition):
        job.start(1)
    job.report_step(1, 0.5)
    with pytest.raises(ValueError):
        job.report_step(0, 0.5)  # non-monotonic
    with pytest.raises(ValueError):
        job.report_step(2, 0.5)  # beyond total
    with pytest.raises(ValueError):
        job.report_step(1, float("nan"))
    artifact = tmp_path / "a.tar"
    artifact.write_bytes(b"x")
    job.mark_done(artifact)
    assert job.status is JobStatus.DONE
    with pytest.raises(InvalidTransition):
        job.mark_failed("late")
    with pytest.raises(RuntimeError):
        _ = job.examples  # released after completion


def test_done_requires_artifact_and_all_steps(tmp_path):
    job = make_job(n=2, batch_size=1, epochs=1)
    job.start(0)
    job.report_step(1, 0.1)
    artifact = tmp_path / "a.tar"
    with pytest.raises(FileNotFoundError):
        job.mark_done(artifact)
    artifact.write_bytes(b"x")
    with pytest.raises(InvalidTransition):
        job.mark_done(artifact)  # only 1/2 steps
    assert job.status is JobStatus.RUNNING and job.artifact_path is None


def test_pause_and_resume_keeps_progress():
    job = make_job(n=4, batch_size=1, epochs=1)
    job.start(0)
    job.report_step(2, 0.3)
    job.pause()
    snap = job.snapshot()
    assert snap.status is JobStatus.QUEUED and snap.done_steps == 2 and job.preemptions == 1
    job.start(1)
    assert job.worker_id == 1
    job.report_step(4, 0.2)
