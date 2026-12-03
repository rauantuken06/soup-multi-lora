"""PEFT adapter layout for Qwen3 (pure Python; no peft import).

``PeftModel.from_pretrained(base, dir)`` loads ``adapter_model.safetensors``
whose keys are the LoRA module paths under the PeftModel wrapper with the
adapter name stripped, e.g.

    base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight  (r, in)
    base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight  (out, r)

and scales the update by ``lora_alpha / r`` (``use_rslora=False``). These
assumptions are unit-tested here and verified end-to-end on Kaggle by loading
the export with PEFT and comparing logits against the training-time model.
"""

from __future__ import annotations

from src.core.config import ALLOWED_TARGET_MODULES

TARGET_PARENT = {
    "q_proj": "self_attn",
    "k_proj": "self_attn",
    "v_proj": "self_attn",
    "o_proj": "self_attn",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "mlp",
}
assert set(TARGET_PARENT) == set(ALLOWED_TARGET_MODULES)

PEFT_PREFIX = "base_model.model."


def module_name(layer: int, target: str) -> str:
    """Path of a target Linear inside ``Qwen3ForCausalLM``."""
    return f"model.layers.{layer}.{TARGET_PARENT[target]}.{target}"


def peft_key(module: str, which: str) -> str:
    if which not in ("A", "B"):
        raise ValueError("which must be 'A' or 'B'")
    return f"{PEFT_PREFIX}{module}.lora_{which}.weight"


def lora_shapes(r: int, in_features: int, out_features: int) -> tuple[tuple[int, int], tuple[int, int]]:
    return (r, in_features), (out_features, r)


def lora_scaling(r: int, alpha: int) -> float:
    return alpha / r


def adapter_config(r: int, alpha: int, targets: list[str] | tuple[str, ...], base_model: str) -> dict:
    """Fields understood by ``peft.LoraConfig`` (unknown keys are avoided)."""
    unknown = set(targets) - set(TARGET_PARENT)
    if unknown:
        raise ValueError(f"unsupported targets: {sorted(unknown)}")
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "revision": None,
        "inference_mode": True,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": sorted(targets),
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "init_lora_weights": True,
        "modules_to_save": None,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
    }
