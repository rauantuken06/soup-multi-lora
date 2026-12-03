"""Per-job LoRA adapters applied to a frozen base model through forward hooks.

Design:

* The base model is never structurally modified. While an adapter is
  attached, each targeted ``nn.Linear`` has a forward hook that adds
  ``scale * B(A(x))`` (PEFT's LoRA forward with dropout 0); detaching removes
  every hook. ``LoraHost.attached`` guarantees removal even on exceptions, so
  a failed job cannot leave the shared model in an adapted state.
* Parameters are FP32 tensors owned by the adapter, not by the model, so they
  can be moved to CPU (pause), discarded (done) or, in Phase 3, applied to
  disjoint rows of a shared batch.
* Initialization matches PEFT's default: ``kaiming_uniform_(A, a=sqrt(5))``,
  i.e. ``U(-1/sqrt(in), 1/sqrt(in))``, and ``B = 0``. It draws from a per-job
  CPU ``torch.Generator`` seeded with the job seed, never the global RNG, so
  concurrent jobs on other GPUs cannot perturb it. (Bit-identical draws to
  PEFT's own init order are not required; the brief fixes the distribution.)

Phase 2 supports exactly one attached adapter per host.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from src.engine.peft_format import TARGET_PARENT, lora_scaling, peft_key


def find_target_modules(model: nn.Module, targets: tuple[str, ...] | list[str]) -> list[tuple[str, nn.Linear]]:
    """Ordered (name, Linear) pairs for the requested projection names."""
    wanted = set(targets)
    found = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in wanted and isinstance(module, nn.Linear):
            parent = name.rsplit(".", 2)[-2] if name.count(".") >= 1 else ""
            if TARGET_PARENT.get(leaf) == parent:
                found.append((name, module))
    if not found:
        raise ValueError(f"no target modules found for {sorted(wanted)}")
    missing = wanted - {n.rsplit(".", 1)[-1] for n, _ in found}
    if missing:
        raise ValueError(f"targets not present in model: {sorted(missing)}")
    return found


class LoraAdapter:
    def __init__(
        self,
        modules: list[tuple[str, nn.Linear]],
        r: int,
        alpha: int,
        seed: int,
        device: torch.device | str,
    ) -> None:
        self.r, self.alpha = r, alpha
        self.scale = lora_scaling(r, alpha)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed % (2**64))
        self.weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, linear in modules:
            a = torch.empty(r, linear.in_features, dtype=torch.float32)
            bound = 1.0 / math.sqrt(linear.in_features)  # kaiming_uniform_(a=sqrt(5))
            a.uniform_(-bound, bound, generator=gen)
            b = torch.zeros(linear.out_features, r, dtype=torch.float32)
            self.weights[name] = (
                a.to(device).requires_grad_(True),
                b.to(device).requires_grad_(True),
            )

    def parameters(self) -> list[torch.Tensor]:
        return [t for pair in self.weights.values() for t in pair]

    def to_(self, device: torch.device | str) -> None:
        """Move weights in place (identity preserved for optimizer re-binding)."""
        for a, b in self.weights.values():
            a.data = a.data.to(device)
            b.data = b.data.to(device)

    def peft_state_dict(self) -> dict[str, torch.Tensor]:
        out = {}
        for name, (a, b) in self.weights.items():
            out[peft_key(name, "A")] = a.detach().to("cpu", torch.float32).contiguous()
            out[peft_key(name, "B")] = b.detach().to("cpu", torch.float32).contiguous()
        return out


class LoraHost:
    """Owns the frozen base model on one device and attaches adapters."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._handles: list = []
        self._attached: LoraAdapter | None = None
        self._modules = dict(model.named_modules())

    @property
    def is_clean(self) -> bool:
        return self._attached is None and not self._handles

    def _hook(self, a: torch.Tensor, b: torch.Tensor, scale: float):
        def hook(_module, args, output):
            x = args[0]
            return output + F.linear(F.linear(x.to(a.dtype), a), b) * scale

        return hook

    def attach(self, adapter: LoraAdapter) -> None:
        if not self.is_clean:
            raise RuntimeError("an adapter is already attached")
        try:
            for name, (a, b) in adapter.weights.items():
                self._handles.append(self._modules[name].register_forward_hook(self._hook(a, b, adapter.scale)))
            self._attached = adapter
        except BaseException:
            self.detach()
            raise

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._attached = None

    @contextmanager
    def attached(self, adapter: LoraAdapter) -> Iterator[None]:
        self.attach(adapter)
        try:
            yield
        finally:
            self.detach()
