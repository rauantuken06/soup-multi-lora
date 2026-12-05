"""Phase 5 candidate profiles: configuration and end-to-end service behaviour (CPU).

``stable`` must keep every Phase 5 switch at its Phase 4 value: it is the
reproducible fallback and the official baseline (score 1.1746).
"""

from __future__ import annotations

import json

import pytest

from src.core.config import PROFILES, Settings
from src.engine.shared_core import CoreConfig
from tests.fakes import write_fake_adapter
from tests.fakes_shared import FakeSharedEngine, FakeSlotManager
from tests.helpers import auth, client_for, wait_for_status
from tests.test_shared_service import assert_exact, body, post, shared_settings

PHASE4_VALUES = {"answer_only_logits": False, "batch_order": "edf", "share_policy": "greedy", "async_export": False,
                 "single_segment_fast_path": False}


@pytest.mark.parametrize("name", ["stable", "conservative-shared", "experimental"])
def test_baseline_profiles_keep_every_phase5_switch_off(name):
    s = Settings(profile=name, **PROFILES[name]).validate()
    for k, v in PHASE4_VALUES.items():
        assert getattr(s, k) == v, (name, k)
    assert s.engine_mode == ("single" if name == "stable" else "shared")


def test_candidate_profiles():
    single = Settings(profile="optimized-single", **PROFILES["optimized-single"])
    assert (single.engine_mode, single.answer_only_logits, single.batch_order, single.async_export) == (
        "single", True, "deadline_count", True)
    shared = Settings(profile="optimized-shared", **PROFILES["optimized-shared"])
    assert (shared.engine_mode, shared.share_policy, shared.single_segment_fast_path, shared.max_active_adapters) == (
        "shared", "greedy", True, 4)
    hybrid = Settings(profile="adaptive-hybrid", **PROFILES["adaptive-hybrid"])
    assert (hybrid.engine_mode, hybrid.share_policy, hybrid.answer_only_logits, hybrid.batch_order) == (
        "shared", "adaptive", True, "deadline_count")
    assert Settings().profile == "stable"  # the default never changes without official evidence


def test_environment_overrides_phase5_switches(monkeypatch):
    monkeypatch.setenv("SOUP_PROFILE", "adaptive-hybrid")
    monkeypatch.setenv("SOUP_ANSWER_ONLY_LOGITS", "0")
    monkeypatch.setenv("SOUP_SHARE_MAX_LEADER_SLOWDOWN", "0.25")
    monkeypatch.setenv("SOUP_ARTIFACT_RESERVE_MB", "10")
    s = Settings.from_env()
    assert s.answer_only_logits is False and s.share_max_leader_slowdown == 0.25
    assert s.artifact_reserve_bytes == 10 * 2**20 and s.share_policy == "adaptive"


@pytest.mark.parametrize("env", [
    {"SOUP_BATCH_ORDER": "random"}, {"SOUP_SHARE_POLICY": "always"}, {"SOUP_STARTUP_MODE": "lazy"},
    {"SOUP_STARTUP_DEADLINE_S": "0"}, {"SOUP_EXPORT_QUEUE_SIZE": "0"}, {"SOUP_SHARE_MAX_STEP_TOKENS": "0"},
    {"SOUP_MAX_QUEUE_WAIT_S": "0"}, {"SOUP_ASYNC_EXPORT": "maybe"},
])
def test_invalid_phase5_settings_are_rejected(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError):
        Settings.from_env()


def test_public_config_lists_the_phase5_knobs_and_nothing_sensitive(tmp_path):
    cfg = Settings(data_dir=tmp_path).public_config()
    for k in ("answer_only_logits", "batch_order", "share_policy", "async_export", "startup_mode"):
        assert k in cfg
    assert str(tmp_path) not in json.dumps(cfg)


# ------------------------------------------------------------------ end to end (exact fake engine)
def run_mixed_workload(c, eng, n=14):
    jobs = [post(c, body(i, tier="fast" if i % 4 == 0 else "batch", n=3 + i % 8, bs=1 + i % 5, epochs=1 + i % 2))
            for i in range(n)]
    for j in jobs:
        st = wait_for_status(c, j, {"done", "failed"}, timeout=30)
        assert st["status"] == "done" and st["done_steps"] == st["total_steps"]
        assert c.get(f"/v1/jobs/{j['job_id']}/adapter", headers=auth(j["token"])).status_code == 200
    for j in jobs:
        assert_exact(eng, j)
    return c.get("/v1/stats").json()


def test_adaptive_hybrid_service_trains_every_job_exactly(tmp_path):
    core = CoreConfig(token_budget=256, min_retry_budget=32, share_policy="adaptive", max_leader_slowdown=0.5,
                      overhead_tokens=128, cost_learning=True, starvation_passes=16)
    eng = FakeSharedEngine(core=core, pass_delay=0.002)
    s = shared_settings(tmp_path, profile="adaptive-hybrid", max_active_adapters=4, share_policy="adaptive",
                        batch_order="deadline_count", share_max_step_tokens=60)
    with client_for(s, eng) as c:
        stats = run_mixed_workload(c, eng)
    shared = stats["engine_stats"]["shared"]
    assert all(d["share_policy"] == "adaptive" for d in shared.values())
    assert sum(d["single_job_passes"] for d in shared.values()) > 0
    assert stats["scheduler"]["batch_order"] == "deadline_count"


def test_optimized_shared_service_trains_every_job_exactly(tmp_path):
    eng = FakeSharedEngine(core=CoreConfig(token_budget=256, min_retry_budget=32, starvation_passes=16),
                           pass_delay=0.002)
    s = shared_settings(tmp_path, profile="optimized-shared", max_active_adapters=4, batch_order="deadline_count")
    with client_for(s, eng) as c:
        run_mixed_workload(c, eng)


class DeferredSlots(FakeSlotManager):
    """Async export through the session: a CPU snapshot now, the files later."""

    prepared = 0

    def prepare_export(self, key, job):
        slot = self.backend.slots[key]
        with self.engine.lock:
            self.engine.final_theta[key] = list(slot.theta)
            self.engine.commit_counts[key] = len(slot.commits)
            DeferredSlots.prepared += 1
        return lambda out_dir: write_fake_adapter(out_dir, job)


class DeferredEngine(FakeSharedEngine):
    def open_session(self, device):
        from src.engine.shared_session import SharedSession
        from tests.fakes_shared import FakeEncoder

        with self.lock:
            if device not in self.sessions:
                self.sessions[device] = SharedSession(device, DeferredSlots(self, device), FakeEncoder(),
                                                      self.core_cfg, self.memory, deferred_export=True)
            return self.sessions[device]


def test_shared_session_async_export_publishes_before_done(tmp_path):
    DeferredSlots.prepared = 0
    eng = DeferredEngine(core=CoreConfig(token_budget=256, min_retry_budget=32), pass_delay=0.002)
    with client_for(shared_settings(tmp_path, async_export=True), eng) as c:
        stats = run_mixed_workload(c, eng, n=8)
    assert DeferredSlots.prepared == 8
    assert sum(w["completion"]["completed"] for w in stats["workers_stats"].values()) == 8


class CountingEstimator:
    def __init__(self):
        self.seen = []

    def observe(self, tokens, seconds):
        self.seen.append(tokens)


@pytest.mark.parametrize("order,learns", [("edf", False), ("deadline_count", True)])
def test_single_engine_estimator_learning_only_for_deadline_count(tmp_path, order, learns):
    from src.scheduler.estimator import LinearWorkEstimator
    from src.scheduler.scheduler import Scheduler
    from src.workers.gpu_worker import GpuWorker

    s = Settings(data_dir=tmp_path, batch_order=order)
    est = CountingEstimator()
    w = GpuWorker(0, "cuda:0", None, Scheduler(s, LinearWorkEstimator(s)), s, estimator=est)
    w._observe(1000, 2.0)
    assert bool(est.seen) is learns


def test_production_profile_is_what_run_sh_gets_without_any_soup_variable(monkeypatch):
    """The organizers run `bash run.sh` on a clean machine: no SOUP_* variable is set there."""
    import os

    from src.core import config

    for k in [k for k in os.environ if k.startswith("SOUP_")]:
        monkeypatch.delenv(k)
    assert config.PRODUCTION_PROFILE in config.PROFILES
    s = Settings.from_env()
    assert s.profile == config.PRODUCTION_PROFILE
    for k, v in config.PROFILES[config.PRODUCTION_PROFILE].items():
        assert getattr(s, k) == v, k


def test_run_sh_sets_no_profile():
    """run.sh must not override the production profile (the code constant is the single source)."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "run.sh").read_text(encoding="utf-8")
    assert "SOUP_PROFILE" not in text
