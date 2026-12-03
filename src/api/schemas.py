"""Request/response schemas for the public API.

Validation covers the full competition parameter space and nothing narrower.
Unknown extra fields are ignored (forward compatibility with the harness);
wrong types, out-of-range values, and missing required fields are rejected.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, field_validator, model_validator

from src.core.config import (
    ALLOWED_TARGET_MODULES,
    BATCH_SIZE_MAX,
    BATCH_SIZE_MIN,
    EPOCHS_MAX,
    EPOCHS_MIN,
    LORA_RANK_MAX,
    LORA_RANK_MIN,
    LR_MAX,
    LR_MIN,
    MAX_LEN_MAX,
    MAX_LEN_MIN,
    SEED_MAX,
    SEED_MIN,
)
from src.core.jobs import Example, LoraConfig, Tier, TrainConfig

# Tolerance for float representations of the LR bounds (e.g. 2e-4 vs 0.0002).
_LR_EPS = 1e-12

TargetModule = Literal["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
assert set(TargetModule.__args__) == set(ALLOWED_TARGET_MODULES)  # type: ignore[attr-defined]

_Base = ConfigDict(extra="ignore", frozen=True)


class LoraSpec(BaseModel):
    model_config = _Base

    r: Annotated[StrictInt, Field(ge=LORA_RANK_MIN, le=LORA_RANK_MAX)]
    alpha: Union[StrictInt, StrictFloat]
    targets: Annotated[list[TargetModule], Field(min_length=1)]

    @field_validator("targets")
    @classmethod
    def _unique_targets(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError("targets must not contain duplicates")
        return v

    @model_validator(mode="after")
    def _alpha_is_twice_rank(self) -> "LoraSpec":
        if not math.isfinite(self.alpha) or self.alpha != 2 * self.r:
            raise ValueError("alpha must equal 2 * r")
        return self

    def to_domain(self) -> LoraConfig:
        return LoraConfig(r=self.r, alpha=int(self.alpha), targets=tuple(self.targets))


class TrainSpec(BaseModel):
    model_config = _Base

    lr: Union[StrictFloat, StrictInt]
    epochs: Annotated[StrictInt, Field(ge=EPOCHS_MIN, le=EPOCHS_MAX)]
    batch_size: Annotated[StrictInt, Field(ge=BATCH_SIZE_MIN, le=BATCH_SIZE_MAX)]
    max_len: Annotated[StrictInt, Field(ge=MAX_LEN_MIN, le=MAX_LEN_MAX)]
    seed: Annotated[StrictInt, Field(ge=SEED_MIN, le=SEED_MAX)]

    @field_validator("lr")
    @classmethod
    def _lr_range(cls, v: float) -> float:
        v = float(v)
        if not math.isfinite(v) or not (LR_MIN - _LR_EPS <= v <= LR_MAX + _LR_EPS):
            raise ValueError(f"lr must be within [{LR_MIN}, {LR_MAX}]")
        return v

    def to_domain(self) -> TrainConfig:
        return TrainConfig(
            lr=float(self.lr),
            epochs=self.epochs,
            batch_size=self.batch_size,
            max_len=self.max_len,
            seed=self.seed,
        )


class AlpacaRecord(BaseModel):
    model_config = _Base

    instruction: Annotated[StrictStr, Field(min_length=1)]
    input: Optional[StrictStr] = None
    output: Annotated[StrictStr, Field(min_length=1)]

    def to_domain(self) -> Example:
        return Example(instruction=self.instruction, input=self.input or "", output=self.output)


class JobCreateRequest(BaseModel):
    model_config = _Base

    job_id: Annotated[StrictStr, Field(min_length=1, max_length=1024)]
    tier: Tier
    lora: LoraSpec
    train: TrainSpec
    examples: Annotated[list[AlpacaRecord], Field(min_length=1)]

    @field_validator("tier", mode="before")
    @classmethod
    def _tier_is_string(cls, v: object) -> object:
        if not isinstance(v, str):
            raise ValueError("tier must be a string")
        return v


class JobCreateResponse(BaseModel):
    job_id: str
    token: str
    tier: Tier
    deadline: float


class JobStatusResponse(BaseModel):
    status: Literal["queued", "running", "done", "failed"]
    done_steps: int
    total_steps: int
    loss: Optional[float]
    done_at: Optional[float]
