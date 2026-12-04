"""Memory model for admission, and Phase 3/4 configuration (profiles, validation)."""

from __future__ import annotations

import json

import pytest

from src.core.config import ALLOWED_TARGET_MODULES, PROFILES, Settings
from src.engine.memory import QWEN3_0_6B_DIMS, MemoryModel, lora_param_count

GiB = 2**30
ALL = tuple(ALLOWED_TARGET_MODULES)


def test_lora_param_count_matches_qwen3_shapes():
    # Per layer per rank: q 3072, k 2048, v 2048, o 3072, gate/up/down 4096 each = 22528.
    assert lora_param_count(1, ALL, QWEN3_0_6B_DIMS) == 22528 * 28
    assert lora_param_count(64, ALL, QWEN3_0_6B_DIMS) == 22528 * 28 * 64
    assert lora_param_count(8, ("q_proj", "v_proj"), QWEN3_0_6B_DIMS) == (3072 + 2048) * 28 * 8
    assert lora_param_count(8, ("q_proj", "q_proj"), QWEN3_0_6B_DIMS) == 3072 * 28 * 8


def model(capacity=14.56 * GiB, budget=2048):
    return MemoryModel(capacity_bytes=int(capacity), base_bytes=int(1.2 * GiB), token_budget=budget,
                       activation_bytes_per_token=4 * 2**20, safety_margin_bytes=int(1.5 * GiB))


def test_adapter_state_is_five_fp32_tensors_per_param():
    m = model()
    assert m.adapter_bytes((64, ALL)) == 22528 * 28 * 64 * 4 * 5


def test_empty_pool_always_admits_even_if_estimate_exceeds_capacity():
    tiny = model(capacity=1 * GiB)
    assert tiny.fits([], (64, ALL))
    assert not tiny.fits([(4, ("q_proj",))], (4, ("q_proj",)))


def test_conservative_estimate_limits_worst_case_adapters():
    m = model()
    active = []
    while m.fits(active, (64, ALL)):
        active.append((64, ALL))
        assert len(active) < 50
    # 1.2 + 8 (activations) + 1.5 margin leaves ~3.9 GiB: about 4 worst-case adapters.
    assert 3 <= len(active) <= 6
    assert m.headroom_bytes(active) >= 0
    # Small adapters are far cheaper.
    assert m.fits([(8, ("q_proj", "v_proj"))] * 20, (8, ("q_proj", "v_proj")))


def test_default_settings_are_the_stable_profile():
    s = Settings().validate()
    assert s.profile == "stable" and s.engine_mode == "single" and not s.shared
    assert s.shared_preemption is False and s.engine_preemption is False


def test_profiles_from_env(monkeypatch):
    monkeypatch.setenv("SOUP_PROFILE", "conservative-shared")
    s = Settings.from_env()
    assert s.shared and s.max_active_adapters == 2 and s.shared_token_budget == 2048
    assert s.shared_preemption is False and s.fast_extra_slots == 1
    monkeypatch.setenv("SOUP_PROFILE", "experimental")
    s = Settings.from_env()
    assert s.shared and s.max_active_adapters == 4 and s.shared_preemption is False


def test_individual_variables_override_the_profile(monkeypatch):
    monkeypatch.setenv("SOUP_PROFILE", "conservative-shared")
    monkeypatch.setenv("SOUP_MAX_ACTIVE_ADAPTERS", "3")
    monkeypatch.setenv("SOUP_ENGINE_MODE", "single")
    monkeypatch.setenv("SOUP_MEMORY_SAFETY_MARGIN_MB", "512")
    s = Settings.from_env()
    assert s.max_active_adapters == 3 and s.engine_mode == "single"
    assert s.memory_safety_margin_bytes == 512 * 2**20


@pytest.mark.parametrize(
    "env",
    [
        {"SOUP_PROFILE": "turbo"},
        {"SOUP_ENGINE_MODE": "multi"},
        {"SOUP_MAX_ACTIVE_ADAPTERS": "0"},
        {"SOUP_SHARED_OVERFLOW_POLICY": "skip"},
        {"SOUP_MIN_RETRY_TOKEN_BUDGET": "4096"},
        {"SOUP_FAST_EXTRA_SLOTS": "-1"},
        {"SOUP_THROUGHPUT_EMA_ALPHA": "0"},
        {"SOUP_SHARED_PREEMPTION": "maybe"},
        {"SOUP_INIT_LOSS_SCALE": "50000"},  # not a power of two: unscaling would be inexact
        {"SOUP_MIN_LOSS_SCALE": "0"},
        {"SOUP_MIN_LOSS_SCALE": "131072"},  # above the initial scale
    ],
)
def test_invalid_configuration_is_rejected_at_startup(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError):
        Settings.from_env()


def test_every_profile_is_valid():
    for name, values in PROFILES.items():
        Settings(profile=name, **values).validate()


def test_stats_report_the_effective_profile_configuration(monkeypatch, tmp_path):
    """The harness notebook checks /v1/stats to verify that the chosen profile is in effect."""
    from tests.helpers import client_for

    monkeypatch.setenv("SOUP_PROFILE", "experimental")
    monkeypatch.setenv("SOUP_DATA_DIR", str(tmp_path))
    s = Settings.from_env()
    with client_for(s) as c:
        r = c.get("/v1/stats")
        assert r.status_code == 200
        cfg = r.json()["config"]
    expected = {"profile": "experimental", **PROFILES["experimental"]}
    for k, v in expected.items():
        assert cfg[k] == v, k
    assert cfg["max_active_adapters"] == 4 and cfg["balance_margin_s"] == 2.0
    assert set(cfg) == set(Settings.PUBLIC_KEYS)
    assert str(tmp_path) not in json.dumps(cfg) and "model_path" not in cfg and "data_dir" not in cfg
