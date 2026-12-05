"""Service configuration.

All values can be overridden through ``SOUP_*`` environment variables. Work
estimation constants are *uncalibrated placeholders* until measured on Kaggle
T4 hardware (see docs/hypotheses.md); they only influence the service-side
fast-tier deadline estimate and scheduler urgency, never correctness.
"""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

BASE_MODEL_ID = "Qwen/Qwen3-0.6B"

# The profile `bash run.sh` runs when SOUP_PROFILE is not set: the organizers' clean machine
# sets no SOUP_* variable, so this constant *is* the submitted configuration. It changes only on
# a release commit, and stays only if that commit's official harness run passes every gate
# (docs/progress.md, docs/submission.md).
PRODUCTION_PROFILE = "optimized-single"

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

    # ---- Phase 3: shared multi-LoRA engine -------------------------------------------
    # Which profile produced the defaults below (informational; see PROFILES).
    profile: str = "stable"
    # "single": Phase 2 engine, one job per GPU (GPU-verified). "shared": several jobs'
    # adapters in one physical forward/backward per GPU (GPU validation pending).
    engine_mode: str = "single"
    # Normal admission limit of active adapters per GPU.
    max_active_adapters: int = 2
    # Extra slots only fast-tier jobs may use, so a fast arrival never waits for a slot
    # while batch work holds all normal ones. No capacity is reserved when no fast job waits.
    fast_extra_slots: int = 1
    # Max padded tokens (rows x padded width) of one shared physical pass.
    shared_token_budget: int = 2048
    # OOM recovery: a failed pass is retried with half the budget, never below this
    # (a single row is always allowed), at most max_oom_retries times per pass.
    min_retry_token_budget: int = 256
    max_oom_retries: int = 4
    # Passes to keep a reduced budget after an OOM before restoring the configured one.
    oom_cooldown_passes: int = 50
    # "isolate": an overflowing job redoes only its own rows; "replay": any overflow
    # discards the whole pass. Neither skips an optimizer step.
    shared_overflow_policy: str = "isolate"
    # Retry the participants of a pass that raised an unexpected error one at a time.
    single_job_fallback: bool = True
    # Memory model (uncalibrated; see docs/hypotheses.md H13). Bytes.
    memory_safety_margin_bytes: int = 1536 * 2**20
    activation_bytes_per_token: int = 4 * 2**20
    # Shared-engine preemption (eviction at committed step boundaries). Off until GPU-verified.
    shared_preemption: bool = False
    preempt_min_quantum_s: float = 5.0
    max_suspended_jobs: int = 2

    # ---- Phase 4: scheduling ------------------------------------------------------------
    # A busy GPU defers a new job to another GPU whose estimated load is lower by this much.
    balance_margin_s: float = 5.0
    # Snapshots older than this are ignored by balancing (that worker is busy in a long pass).
    balance_staleness_s: float = 2.0
    # EMA weight for the observed seconds-per-token calibration of the estimator.
    throughput_ema_alpha: float = 0.2

    # ---- Phase 5: reliability ---------------------------------------------------------
    # Free space (bytes) that must remain on the artifact filesystem after publishing an
    # archive. Publication fails fast with InsufficientStorage instead of writing a partial file.
    artifact_reserve_bytes: int = 64 * 2**20
    # Export (PEFT files + atomic tar + mark_done) on a background writer per worker, so the
    # GPU thread starts its next pass at once. done still follows publication.
    async_export: bool = False
    export_queue_size: int = 4
    # GPU bring-up: "sequential" initializes one device after the other (CUDA context, load,
    # warmup) after creating every CUDA context on the startup thread; "parallel" is the
    # Phase 2-4 behaviour. Bounded retries for failed devices, within the startup deadline.
    startup_mode: str = "sequential"
    startup_retries: int = 2
    startup_retry_backoff_s: float = 2.0
    startup_deadline_s: float = 240.0
    # Exit the process (non-zero) when the GPU engine cannot start, so run.sh can restart it
    # in a fresh process (a CUDA driver error can poison the process's contexts).
    exit_on_startup_failure: bool = False

    # ---- Phase 5: performance -------------------------------------------------------------
    # Vocabulary projection only at supervised (shifted) positions; same objective (H3).
    answer_only_logits: bool = False
    # A pass with one job uses the plain single-adapter hook (no routing table, no cat).
    single_segment_fast_path: bool = False
    # Batch-queue order: "edf" (deadline, then arrival: FIFO for equal deadlines) or
    # "deadline_count" (Moore-Hodgson style: maximize jobs finishing by their deadline,
    # shortest first among equal deadlines; hopeless jobs after the feasible ones).
    batch_order: str = "edf"
    # Starvation guard for any order: a job queued longer than this goes first (FIFO).
    max_queue_wait_s: float = 900.0
    # Shared engine: "greedy" fills every pass up to the token budget (Phase 3); "adaptive"
    # adds other jobs' rows only while the predicted pass cost stays within
    # (1 + share_max_leader_slowdown) x the leader's own pass cost, and admits a batch job
    # into a non-empty pool only if its steps are small (share_max_step_tokens).
    share_policy: str = "greedy"
    share_max_leader_slowdown: float = 0.5  # uncalibrated
    share_max_step_tokens: int = 1024  # uncalibrated; estimated padded tokens per logical step
    # Fixed cost of one pass in padded-token equivalents (prior; uncalibrated). With
    # pass_cost_learning it is re-estimated online from measured pass times.
    pass_overhead_tokens: int = 1024
    pass_cost_learning: bool = True
    # A pool job that made no progress for this many passes leads the next pass.
    starvation_passes: int = 64
    # Development instrumentation: CUDA-event timings of forward/backward/optimizer phases.
    # Adds device synchronizations; keep off for official runs.
    profile_timing: bool = False

    @property
    def shared(self) -> bool:
        return self.engine_mode == "shared"

    def validate(self) -> "Settings":
        """Reject inconsistent configuration at startup (never at request time)."""
        errors = []
        if self.profile not in PROFILES:
            errors.append(f"profile must be one of {sorted(PROFILES)}")
        if self.engine_mode not in ENGINE_MODES:
            errors.append(f"engine_mode must be one of {ENGINE_MODES}")
        if self.shared_overflow_policy not in OVERFLOW_POLICIES:
            errors.append(f"shared_overflow_policy must be one of {OVERFLOW_POLICIES}")
        if self.num_workers < 1:
            errors.append("num_workers must be >= 1")
        if self.max_active_adapters < 1:
            errors.append("max_active_adapters must be >= 1")
        if self.fast_extra_slots < 0:
            errors.append("fast_extra_slots must be >= 0")
        if self.micro_token_budget < 1 or self.shared_token_budget < 1:
            errors.append("token budgets must be positive")
        if not 1 <= self.min_retry_token_budget <= self.shared_token_budget:
            errors.append("min_retry_token_budget must be in [1, shared_token_budget]")
        if self.max_oom_retries < 0 or self.oom_cooldown_passes < 0:
            errors.append("max_oom_retries and oom_cooldown_passes must be >= 0")
        if self.memory_safety_margin_bytes < 0 or self.activation_bytes_per_token < 0:
            errors.append("memory model constants must be >= 0")
        if self.max_suspended_jobs < 0 or self.preempt_min_quantum_s < 0:
            errors.append("preemption limits must be >= 0")
        if self.balance_margin_s < 0 or self.balance_staleness_s < 0:
            errors.append("balancing constants must be >= 0")
        for name in ("init_loss_scale", "min_loss_scale"):  # unscaling must be exact (power of two)
            v = getattr(self, name)
            if not (v > 0 and math.frexp(v)[0] == 0.5):
                errors.append(f"{name} must be a positive power of two")
        if self.min_loss_scale > self.init_loss_scale:
            errors.append("min_loss_scale must be <= init_loss_scale")
        if not 0.0 < self.throughput_ema_alpha <= 1.0:
            errors.append("throughput_ema_alpha must be in (0, 1]")
        if self.artifact_reserve_bytes < 0 or self.export_queue_size < 1:
            errors.append("artifact_reserve_bytes must be >= 0 and export_queue_size >= 1")
        if self.startup_mode not in STARTUP_MODES:
            errors.append(f"startup_mode must be one of {STARTUP_MODES}")
        if self.startup_retries < 0 or self.startup_retry_backoff_s < 0 or self.startup_deadline_s <= 0:
            errors.append("startup retries/backoff must be >= 0 and startup_deadline_s > 0")
        if self.batch_order not in BATCH_ORDERS:
            errors.append(f"batch_order must be one of {BATCH_ORDERS}")
        if self.share_policy not in SHARE_POLICIES:
            errors.append(f"share_policy must be one of {SHARE_POLICIES}")
        if self.share_max_leader_slowdown < 0 or self.share_max_step_tokens < 1 or self.pass_overhead_tokens < 0:
            errors.append("share_max_leader_slowdown and pass_overhead_tokens must be >= 0, share_max_step_tokens >= 1")
        if self.max_queue_wait_s <= 0 or self.starvation_passes < 1:
            errors.append("max_queue_wait_s must be > 0 and starvation_passes >= 1")
        if errors:
            raise ValueError("invalid settings: " + "; ".join(errors))
        return self

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def staging_dir(self) -> Path:
        return self.data_dir / "staging"

    # Knobs reported by /v1/stats so a run can verify its effective configuration.
    # Scheduling and engine shape only: never paths, tokens or anything job-specific.
    PUBLIC_KEYS = (
        "profile", "engine_mode", "num_workers", "max_active_adapters", "fast_extra_slots", "shared_token_budget",
        "micro_token_budget", "shared_overflow_policy", "single_job_fallback", "shared_preemption",
        "engine_preemption", "balance_margin_s", "balance_staleness_s", "memory_safety_margin_bytes",
        "activation_bytes_per_token", "throughput_ema_alpha",
        "artifact_reserve_bytes", "async_export", "startup_mode", "startup_retries", "answer_only_logits",
        "single_segment_fast_path", "batch_order", "max_queue_wait_s", "share_policy", "share_max_leader_slowdown",
        "share_max_step_tokens", "pass_overhead_tokens", "pass_cost_learning", "starvation_passes", "profile_timing",
    )

    def public_config(self) -> dict:
        return {k: getattr(self, k) for k in self.PUBLIC_KEYS}

    def with_overrides(self, **kwargs: object) -> "Settings":
        return replace(self, **kwargs)  # type: ignore[arg-type]

    @classmethod
    def from_env(cls) -> "Settings":
        """Defaults <- profile (SOUP_PROFILE) <- individual SOUP_* variables."""
        profile = _env_str("SOUP_PROFILE", PRODUCTION_PROFILE)
        if profile not in PROFILES:
            raise ValueError(f"SOUP_PROFILE must be one of {sorted(PROFILES)}")
        d = cls(profile=profile, **PROFILES[profile])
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
            profile=profile,
            engine_mode=_env_str("SOUP_ENGINE_MODE", d.engine_mode),
            max_active_adapters=_env_int("SOUP_MAX_ACTIVE_ADAPTERS", d.max_active_adapters),
            fast_extra_slots=_env_int("SOUP_FAST_EXTRA_SLOTS", d.fast_extra_slots),
            shared_token_budget=_env_int("SOUP_SHARED_TOKEN_BUDGET", d.shared_token_budget),
            min_retry_token_budget=_env_int("SOUP_MIN_RETRY_TOKEN_BUDGET", d.min_retry_token_budget),
            max_oom_retries=_env_int("SOUP_MAX_OOM_RETRIES", d.max_oom_retries),
            oom_cooldown_passes=_env_int("SOUP_OOM_COOLDOWN_PASSES", d.oom_cooldown_passes),
            shared_overflow_policy=_env_str("SOUP_SHARED_OVERFLOW_POLICY", d.shared_overflow_policy),
            single_job_fallback=_env_bool("SOUP_SINGLE_JOB_FALLBACK", d.single_job_fallback),
            memory_safety_margin_bytes=_env_int("SOUP_MEMORY_SAFETY_MARGIN_MB", d.memory_safety_margin_bytes // 2**20)
            * 2**20,
            activation_bytes_per_token=_env_int("SOUP_ACTIVATION_BYTES_PER_TOKEN", d.activation_bytes_per_token),
            shared_preemption=_env_bool("SOUP_SHARED_PREEMPTION", d.shared_preemption),
            preempt_min_quantum_s=_env_float("SOUP_PREEMPT_MIN_QUANTUM_S", d.preempt_min_quantum_s),
            max_suspended_jobs=_env_int("SOUP_MAX_SUSPENDED_JOBS", d.max_suspended_jobs),
            balance_margin_s=_env_float("SOUP_BALANCE_MARGIN_S", d.balance_margin_s),
            balance_staleness_s=_env_float("SOUP_BALANCE_STALENESS_S", d.balance_staleness_s),
            throughput_ema_alpha=_env_float("SOUP_THROUGHPUT_EMA_ALPHA", d.throughput_ema_alpha),
            artifact_reserve_bytes=_env_int("SOUP_ARTIFACT_RESERVE_MB", d.artifact_reserve_bytes // 2**20) * 2**20,
            async_export=_env_bool("SOUP_ASYNC_EXPORT", d.async_export),
            export_queue_size=_env_int("SOUP_EXPORT_QUEUE_SIZE", d.export_queue_size),
            startup_mode=_env_str("SOUP_STARTUP_MODE", d.startup_mode),
            startup_retries=_env_int("SOUP_STARTUP_RETRIES", d.startup_retries),
            startup_retry_backoff_s=_env_float("SOUP_STARTUP_RETRY_BACKOFF_S", d.startup_retry_backoff_s),
            startup_deadline_s=_env_float("SOUP_STARTUP_DEADLINE_S", d.startup_deadline_s),
            exit_on_startup_failure=_env_bool("SOUP_EXIT_ON_STARTUP_FAILURE", d.exit_on_startup_failure),
            answer_only_logits=_env_bool("SOUP_ANSWER_ONLY_LOGITS", d.answer_only_logits),
            single_segment_fast_path=_env_bool("SOUP_SINGLE_SEGMENT_FAST_PATH", d.single_segment_fast_path),
            batch_order=_env_str("SOUP_BATCH_ORDER", d.batch_order),
            max_queue_wait_s=_env_float("SOUP_MAX_QUEUE_WAIT_S", d.max_queue_wait_s),
            share_policy=_env_str("SOUP_SHARE_POLICY", d.share_policy),
            share_max_leader_slowdown=_env_float("SOUP_SHARE_MAX_LEADER_SLOWDOWN", d.share_max_leader_slowdown),
            share_max_step_tokens=_env_int("SOUP_SHARE_MAX_STEP_TOKENS", d.share_max_step_tokens),
            pass_overhead_tokens=_env_int("SOUP_PASS_OVERHEAD_TOKENS", d.pass_overhead_tokens),
            pass_cost_learning=_env_bool("SOUP_PASS_COST_LEARNING", d.pass_cost_learning),
            starvation_passes=_env_int("SOUP_STARVATION_PASSES", d.starvation_passes),
            profile_timing=_env_bool("SOUP_PROFILE_TIMING", d.profile_timing),
        ).validate()


ENGINE_MODES = ("single", "shared")
OVERFLOW_POLICIES = ("isolate", "replay")
STARTUP_MODES = ("sequential", "parallel")
BATCH_ORDERS = ("edf", "deadline_count")
SHARE_POLICIES = ("greedy", "adaptive")

# Phase 5 optimizations shared by the optimized candidates (each one also a SOUP_* switch).
_PHASE5_COMMON: dict[str, object] = {"answer_only_logits": True, "batch_order": "deadline_count",
                                     "async_export": True}

# Named starting points for GPU experiments. Individual SOUP_* variables still override
# any value. None of these is measured to be faster than another yet (docs/hypotheses.md).
PROFILES: dict[str, dict[str, object]] = {
    # The GPU-verified Phase 2 engine: one job per GPU, no shared passes.
    "stable": {"engine_mode": "single"},
    # First shared configuration to validate on Kaggle: 2 adapters per GPU (+1 for fast jobs),
    # the Phase 2 token budget (worst-case peak there: 9.44 GiB of 14.56 GiB), no preemption.
    "conservative-shared": {"engine_mode": "shared", "max_active_adapters": 2, "fast_extra_slots": 1,
                            "shared_token_budget": 2048, "shared_preemption": False},
    # Larger pool and tighter balancing. Preemption still needs SOUP_SHARED_PREEMPTION=1.
    "experimental": {"engine_mode": "shared", "max_active_adapters": 4, "fast_extra_slots": 1,
                     "shared_token_budget": 2048, "balance_margin_s": 2.0, "shared_preemption": False},
    # ---- Phase 5 candidates: NOT validated on GPU or by the official harness yet. ----
    # The stable single engine plus answer-only logits, deadline-count batch order, async export.
    "optimized-single": {"engine_mode": "single", **_PHASE5_COMMON},
    # The experimental shared engine (greedy filling) plus the same optimizations and the
    # single-job fast path.
    "optimized-shared": {"engine_mode": "shared", "max_active_adapters": 4, "fast_extra_slots": 1,
                         "shared_token_budget": 2048, "balance_margin_s": 2.0, "shared_preemption": False,
                         "single_segment_fast_path": True, **_PHASE5_COMMON},
    # Shared engine that decides per pass whether sharing pays (cost model) and keeps large
    # batch jobs out of busy pools, so they run like the single engine.
    "adaptive-hybrid": {"engine_mode": "shared", "max_active_adapters": 4, "fast_extra_slots": 1,
                        "shared_token_budget": 2048, "balance_margin_s": 2.0, "shared_preemption": False,
                        "single_segment_fast_path": True, "share_policy": "adaptive", **_PHASE5_COMMON},
}
