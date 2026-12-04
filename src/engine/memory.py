"""Conservative GPU memory model for shared-engine admission (pure Python).

Estimated peak for one GPU with active adapters a_1..a_k:

    base_bytes                       frozen fp16 model + allocator baseline after warmup
  + sum_i adapter_state_bytes(a_i)   FP32 LoRA params, pass gradient, step accumulator,
                                     AdamW exp_avg and exp_avg_sq  (5 x 4 bytes per param)
  + activation_bytes_per_token * token_budget
                                     activations, full-vocabulary logits, CE temporaries
                                     of one pass at the configured padded-token budget
  + safety_margin_bytes              allocator fragmentation, cuBLAS workspaces, etc.

The activation constant is **uncalibrated** (H13). Its default (4 MiB per padded
token) is derived from the one Phase 2 measurement: the worst case (bs 16,
max_len 1024, r 64, all seven targets, 2048-token microbatches) peaked at
9.44 GiB, of which about 1.1 GiB is the model and about 0.6 GiB the adapter
state, leaving about 3.85 MiB per budget token.

Suspended jobs live on the CPU and are not counted. An empty pool always admits
one job (the single-adapter path that Phase 2 validated), so no valid job is
ever blocked forever by the estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

# (in_features, out_features, number of layers) of each target in Qwen3-0.6B
# (hidden 1024, intermediate 3072, 16 query heads and 8 KV heads of dim 128, 28 layers).
# The runtime measures the real dims from the loaded model; this table is for tests and docs.
QWEN3_0_6B_DIMS: dict[str, tuple[int, int, int]] = {
    "q_proj": (1024, 2048, 28),
    "k_proj": (1024, 1024, 28),
    "v_proj": (1024, 1024, 28),
    "o_proj": (2048, 1024, 28),
    "gate_proj": (1024, 3072, 28),
    "up_proj": (1024, 3072, 28),
    "down_proj": (3072, 1024, 28),
}

FP32_BYTES = 4
# param + pass gradient + step accumulator + AdamW exp_avg + exp_avg_sq
STATE_TENSORS_PER_PARAM = 5

AdapterSpec = tuple[int, tuple[str, ...]]  # (rank, targets)


def lora_param_count(r: int, targets: Iterable[str], dims: Mapping[str, tuple[int, int, int]]) -> int:
    total = 0
    for t in set(targets):
        fan_in, fan_out, layers = dims[t]
        total += layers * r * (fan_in + fan_out)
    return total


@dataclass(frozen=True)
class MemoryModel:
    capacity_bytes: int
    base_bytes: int
    token_budget: int
    activation_bytes_per_token: int
    safety_margin_bytes: int
    dims: Mapping[str, tuple[int, int, int]] = field(default_factory=lambda: dict(QWEN3_0_6B_DIMS))

    def adapter_bytes(self, spec: AdapterSpec) -> int:
        r, targets = spec
        return lora_param_count(r, targets, self.dims) * FP32_BYTES * STATE_TENSORS_PER_PARAM

    def activation_bytes(self) -> int:
        return self.activation_bytes_per_token * self.token_budget

    def required_bytes(self, adapters: Sequence[AdapterSpec]) -> int:
        return (
            self.base_bytes
            + sum(self.adapter_bytes(a) for a in adapters)
            + self.activation_bytes()
            + self.safety_margin_bytes
        )

    def fits(self, active: Sequence[AdapterSpec], new: AdapterSpec) -> bool:
        if not active:
            return True  # single-adapter path: always allowed (validated in Phase 2)
        return self.required_bytes([*active, new]) <= self.capacity_bytes

    def headroom_bytes(self, active: Sequence[AdapterSpec]) -> int:
        return self.capacity_bytes - self.required_bytes(active)
