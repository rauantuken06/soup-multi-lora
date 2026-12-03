"""PEFT export layout assumptions for Qwen3 (verified end-to-end on Kaggle)."""

from __future__ import annotations

import pytest

from src.core.config import ALLOWED_TARGET_MODULES, BASE_MODEL_ID
from src.engine.peft_format import adapter_config, lora_scaling, lora_shapes, module_name, peft_key


def test_module_paths_match_qwen3_layout():
    assert module_name(0, "q_proj") == "model.layers.0.self_attn.q_proj"
    assert module_name(27, "o_proj") == "model.layers.27.self_attn.o_proj"
    assert module_name(3, "gate_proj") == "model.layers.3.mlp.gate_proj"
    assert module_name(3, "down_proj") == "model.layers.3.mlp.down_proj"


def test_peft_keys():
    m = module_name(5, "v_proj")
    assert peft_key(m, "A") == "base_model.model.model.layers.5.self_attn.v_proj.lora_A.weight"
    assert peft_key(m, "B") == "base_model.model.model.layers.5.self_attn.v_proj.lora_B.weight"
    with pytest.raises(ValueError):
        peft_key(m, "C")


def test_shapes_and_scaling():
    assert lora_shapes(16, 1024, 2048) == ((16, 1024), (2048, 16))
    for r in (4, 8, 16, 33, 64):
        assert lora_scaling(r, 2 * r) == 2.0


def test_adapter_config_fields():
    cfg = adapter_config(16, 32, ["v_proj", "q_proj"], BASE_MODEL_ID)
    assert cfg["peft_type"] == "LORA" and cfg["task_type"] == "CAUSAL_LM"
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32
    assert cfg["lora_dropout"] == 0.0 and cfg["bias"] == "none"
    assert cfg["use_rslora"] is False and cfg["use_dora"] is False
    assert cfg["target_modules"] == ["q_proj", "v_proj"]
    assert cfg["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert cfg["modules_to_save"] is None
    full = adapter_config(8, 16, list(ALLOWED_TARGET_MODULES), BASE_MODEL_ID)
    assert set(full["target_modules"]) == set(ALLOWED_TARGET_MODULES)
    with pytest.raises(ValueError):
        adapter_config(8, 16, ["lm_head"], BASE_MODEL_ID)
