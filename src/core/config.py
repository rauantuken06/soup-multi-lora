"""Service configuration.

All values can be overridden through ``SOUP_*`` environment variables. Work
estimation constants are *uncalibrated placeholders* until measured on Kaggle
T4 hardware (see docs/hypotheses.md); they only influence the service-side
fast-tier deadline estimate and scheduler urgency, never correctness.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

BASE_MODEL_ID = "Qwen/Qwen3-0.6B"

ALLOWED_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Competition parameter space (inclusive bounds).
LORA_RANK_MIN, LORA_RANK_MAX = 4, 64
LR_MIN, LR_MAX = 1e-4, 2e-4
EPOCHS_MIN, EPOCHS_MAX = 1, 2
BATCH_SIZE_MIN, BATCH_SIZE_MAX = 1, 16
MAX_LEN_MIN, MAX_LEN_MAX = 128, 1024
# torch.manual_seed accepts [-2**63, 2**64 - 1].
SEED_MIN, SEED_MAX = -(2**63), 2**64 - 1


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None or raw == "" else float(raw)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if raw.strip().lower() in ("1", "true", "yes", "on"):
        return True
    if raw.strip().lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _default_data_dir() -> Path:
    return Path(tempfile.gettempdir()) / "soup-multi-lora"


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000

    # One worker per GPU in production (Kaggle: 2 x T4).
    num_workers: int = 2
    data_dir: Path = field(default_factory=_default_data_dir)

    # Deadlines.
    batch_deadline_s: float = 360.0
    fast_min_deadline_s: float = 60.0
    fast_deadline_safety: float = 3.0

    # Work-estimation placeholders (seconds). Uncalibrated.
    est_job_overhead_s: float = 2.0
    est_step_overhead_s: float = 0.05
    est_token_cost_s: float = 2.0e-5

    # Anti-starvation policy.
    batch_urgency_margin_s: float = 30.0
    max_fast_streak: int = 8
    max_preemptions_per_job: int = 2

    # Input guard rails (not tied to any benchmark scenario).
    max_examples: int = 100_000
    max_request_bytes: int = 256 * 1024 * 1024

    worker_poll_interval_s: float = 0.25

    # GPU engine (Phase 2).
    model_id: str = BASE_MODEL_ID
    model_path: str = ""  # local snapshot dir (set by run.sh); empty = model_id
    attn_implementation: str = "sdpa"  # T4 (sm75): no FlashAttention-2
    # Max padded tokens per microbatch. 2048 is the reference's own cap
    # (soup_ref.REF_MICRO_TOKENS); ours counts real padded length, never more.
    micro_token_budget: int = 2048
    init_loss_scale: float = 2.0**16
    min_loss_scale: float = 1.0
    loss_scale_growth_interval: int = 2000
    # Real-engine preemption stays off until resume equivalence is verified on Kaggle.
    engine_preemption: bool = False

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def staging_dir(self) -> Path:
        return self.data_dir / "staging"

    def with_overrides(self, **kwargs: object) -> "Settings":
        return replace(self, **kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            host=_env_str("SOUP_HOST", d.host),
            port=_env_int("SOUP_PORT", d.port),
            num_workers=_env_int("SOUP_NUM_WORKERS", d.num_workers),
            data_dir=Path(_env_str("SOUP_DATA_DIR", str(d.data_dir))),
            batch_deadline_s=_env_float("SOUP_BATCH_DEADLINE_S", d.batch_deadline_s),
            fast_min_deadline_s=_env_float("SOUP_FAST_MIN_DEADLINE_S", d.fast_min_deadline_s),
            fast_deadline_safety=_env_float("SOUP_FAST_DEADLINE_SAFETY", d.fast_deadline_safety),
            est_job_overhead_s=_env_float("SOUP_EST_JOB_OVERHEAD_S", d.est_job_overhead_s),
            est_step_overhead_s=_env_float("SOUP_EST_STEP_OVERHEAD_S", d.est_step_overhead_s),
            est_token_cost_s=_env_float("SOUP_EST_TOKEN_COST_S", d.est_token_cost_s),
            batch_urgency_margin_s=_env_float("SOUP_BATCH_URGENCY_MARGIN_S", d.batch_urgency_margin_s),
            max_fast_streak=_env_int("SOUP_MAX_FAST_STREAK", d.max_fast_streak),
            max_preemptions_per_job=_env_int("SOUP_MAX_PREEMPTIONS_PER_JOB", d.max_preemptions_per_job),
            max_examples=_env_int("SOUP_MAX_EXAMPLES", d.max_examples),
            max_request_bytes=_env_int("SOUP_MAX_REQUEST_BYTES", d.max_request_bytes),
            worker_poll_interval_s=_env_float("SOUP_WORKER_POLL_INTERVAL_S", d.worker_poll_interval_s),
            model_id=_env_str("SOUP_MODEL_ID", d.model_id),
            model_path=_env_str("SOUP_MODEL_PATH", d.model_path),
            attn_implementation=_env_str("SOUP_ATTN_IMPLEMENTATION", d.attn_implementation),
            micro_token_budget=_env_int("SOUP_MICRO_TOKEN_BUDGET", d.micro_token_budget),
            init_loss_scale=_env_float("SOUP_INIT_LOSS_SCALE", d.init_loss_scale),
            min_loss_scale=_env_float("SOUP_MIN_LOSS_SCALE", d.min_loss_scale),
            loss_scale_growth_interval=_env_int("SOUP_LOSS_SCALE_GROWTH_INTERVAL", d.loss_scale_growth_interval),
            engine_preemption=_env_bool("SOUP_ENGINE_PREEMPTION", d.engine_preemption),
        )
