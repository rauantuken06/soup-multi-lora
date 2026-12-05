"""Phase 5 P0: CUDA startup reliability (CPU, fake runtimes and injected clocks)."""

from __future__ import annotations

import threading

import pytest

from src.core.config import Settings
from src.engine.gpu_engine import GpuTrainingEngine, StartupPolicy
from tests.fakes import FakeRuntime
from tests.helpers import client_for, make_request

DEVICES = ["cuda:0", "cuda:1"]


class FlakyRuntime(FakeRuntime):
    """Fails ``load`` the first ``failures`` times it is created for its device."""

    created: dict[str, int] = {}

    def __init__(self, device: str, failures: int, events: list, error="CUDA driver error: operation not permitted"):
        super().__init__(device)
        n = FlakyRuntime.created.get(device, 0)
        FlakyRuntime.created[device] = n + 1
        self.should_fail = n < failures
        self.events = events
        self.error = error
        self.closed = False

    def load(self) -> None:
        self.events.append(("load", self.device, threading.current_thread().name))
        if self.should_fail:
            raise RuntimeError(self.error)
        self.loaded = True

    def warmup(self) -> None:
        self.events.append(("warmup", self.device, threading.current_thread().name))
        self.warmed = True

    def close(self) -> None:
        self.closed = True
        self.events.append(("close", self.device, threading.current_thread().name))


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def make_engine(failures: dict[str, int], policy: StartupPolicy, events: list, clock: Clock, inits=None, **kw):
    FlakyRuntime.created = {}
    made: list[FlakyRuntime] = []

    def factory(dev):
        rt = FlakyRuntime(dev, failures.get(dev, 0), events, **kw)
        made.append(rt)
        return rt

    def init(dev):
        events.append(("context", dev, threading.current_thread().name))
        if inits and dev in inits:
            raise RuntimeError("context creation failed")

    eng = GpuTrainingEngine(factory, 2, lambda: 2, startup=policy, device_init=init, clock=clock, sleep=clock.sleep)
    return eng, made


def test_sequential_startup_creates_contexts_first_then_one_device_at_a_time():
    events: list = []
    eng, _ = make_engine({}, StartupPolicy("sequential", 2, 1.0, 240), events, Clock())
    eng.start(DEVICES)
    assert eng.is_ready()
    assert [e[:2] for e in events] == [("context", "cuda:0"), ("context", "cuda:1"),
                                       ("load", "cuda:0"), ("warmup", "cuda:0"),
                                       ("load", "cuda:1"), ("warmup", "cuda:1")]
    assert len({e[2] for e in events}) == 1  # all on the startup thread: never concurrent
    rep = eng.stats()["startup"]
    assert rep["mode"] == "sequential" and rep["devices"]["cuda:1"]["attempts"] == 1


def test_a_transient_failure_is_retried_after_cleanup():
    events: list = []
    clock = Clock()
    eng, made = make_engine({"cuda:1": 1}, StartupPolicy("sequential", 2, 2.0, 240), events, clock)
    eng.start(DEVICES)
    assert eng.is_ready() and eng.startup_errors == {}
    failed = [rt for rt in made if rt.device == "cuda:1" and rt.should_fail]
    assert len(failed) == 1 and failed[0].closed  # the failed attempt's runtime was released
    assert clock.sleeps == [2.0]
    diag = eng.stats()["startup"]["devices"]["cuda:1"]
    assert diag["attempts"] == 2 and "operation not permitted" in diag["errors"][0]


def test_retries_are_bounded_and_the_service_never_claims_readiness():
    events: list = []
    clock = Clock()
    eng, made = make_engine({"cuda:1": 99}, StartupPolicy("sequential", 2, 1.0, 240), events, clock)
    eng.start(DEVICES)
    assert not eng.is_ready()
    assert "cuda:1" in eng.startup_errors
    assert eng.stats()["startup"]["devices"]["cuda:1"]["attempts"] == 3
    assert clock.sleeps == [1.0, 2.0]
    # the healthy device's runtime is closed too: no partial configuration is kept
    assert all(rt.closed for rt in made)


def test_the_startup_deadline_stops_retries():
    events: list = []
    clock = Clock()
    eng, _ = make_engine({"cuda:0": 99}, StartupPolicy("sequential", 5, 30.0, 50.0), events, clock)
    eng.start(DEVICES)
    assert not eng.is_ready()
    assert eng.stats()["startup"]["devices"]["cuda:0"]["attempts"] == 2  # 30 s wait ok, 60 s would pass 50 s
    assert ("load", "cuda:1") not in [e[:2] for e in events]  # fail fast: cuda:1 is not even loaded


def test_context_creation_failure_fails_fast():
    events: list = []
    eng, made = make_engine({}, StartupPolicy("sequential", 2, 1.0, 240), events, Clock(), inits={"cuda:1"})
    eng.start(DEVICES)
    assert not eng.is_ready() and "cuda:1" in eng.startup_errors and made == []


def test_failed_health_check_counts_as_a_failed_attempt():
    events: list = []

    class Unhealthy(FlakyRuntime):
        def health_check(self):
            raise RuntimeError("adapter still attached")

    FlakyRuntime.created = {}
    eng = GpuTrainingEngine(lambda d: Unhealthy(d, 0, events), 2, lambda: 2,
                            startup=StartupPolicy("sequential", 1, 0.0, 240), clock=Clock())
    eng.start(DEVICES)
    assert not eng.is_ready()
    assert eng.stats()["startup"]["devices"]["cuda:0"]["attempts"] == 2


def test_parallel_mode_also_retries():
    events: list = []
    eng, _ = make_engine({"cuda:0": 1}, StartupPolicy("parallel", 1, 0.5, 240), events, Clock())
    eng.start(DEVICES)
    assert eng.is_ready()


def test_default_policy_is_the_phase4_behaviour():
    assert StartupPolicy() == StartupPolicy("parallel", 0, 2.0, 240.0)


def test_production_defaults_are_sequential_with_retries():
    s = Settings()
    assert (s.startup_mode, s.startup_retries) == ("sequential", 2)
    assert s.startup_deadline_s < 300  # the harness readiness limit


def _failing_engine():
    FlakyRuntime.created = {}
    return GpuTrainingEngine(lambda d: FlakyRuntime(d, 99, []), 2, lambda: 2)


def test_failed_startup_keeps_serving_503_by_default(tmp_path):
    with client_for(Settings(data_dir=tmp_path), _failing_engine()) as c:
        assert c.get("/v1/stats").status_code == 503
        assert c.post("/v1/jobs", json=make_request()).status_code == 503
        assert c.app.state.services.startup_failed


def test_exit_on_startup_failure_fails_the_app_startup(tmp_path):
    """run.sh restarts the process in that case (fresh CUDA contexts)."""
    with pytest.raises(RuntimeError, match="failed to start"):
        with client_for(Settings(data_dir=tmp_path, exit_on_startup_failure=True), _failing_engine()):
            pass


def test_unavailable_engine_is_not_a_startup_failure(tmp_path):
    from src.engine.interfaces import UnavailableEngine

    with client_for(Settings(data_dir=tmp_path, exit_on_startup_failure=True), UnavailableEngine()) as c:
        assert c.get("/v1/stats").status_code == 503
        assert not c.app.state.services.startup_failed
