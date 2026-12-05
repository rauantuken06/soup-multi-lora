"""Torch backend of the shared multi-adapter engine (one GPU).

Implements ``shared_core.SharedBackend``: it executes a planned physical pass
and manages per-job gradient staging. All correctness decisions (what to
accept, retry, commit) are made by the torch-free ``SharedTrainerCore``.

Per job ("slot"): its ``LoraAdapter`` (FP32 A/B), its own AdamW (the Phase 2
configuration, ``foreach``), an FP32 accumulator ``acc`` holding the unscaled,
finite contributions accepted for the current logical step, and ``staged``,
the contribution of the pass that just ran.

One pass:

1. collate every row of every segment into one right-padded batch (rows of a
   job are contiguous; no sequence ever attends to another row);
2. attach routed LoRA hooks (``LoraHost.attached_routes``; always detached);
3. one forward of the frozen fp16 base under fp16 autocast, computing the
   full-sequence logits once for the whole batch (or, with ``answer_only``, the
   logits of the supervised positions only; ``loss.py``). A pass with a single
   job may use the plain single-adapter hook (``fast_path``);
4. per job: FP32 cross-entropy *sum* over its own shifted supervised positions,
   weighted by ``loss_scale_i * (1 / N_step_i)`` exactly as Phase 2 weights a
   microbatch, summed over jobs, and **one** backward;
5. per job: move ``p.grad`` into ``staged``, unscale by ``1 / loss_scale_i``
   (exact: a power of two), compute its norm; ``p.grad`` is cleared;
6. one host sync for all jobs' loss sums, target counts and norms.

The job objectives touch disjoint parameters and disjoint rows, and every base
operation is row-separable (linear layers, per-token norms, per-sequence
attention), so ``d/dtheta_i`` of the summed objective is exactly job i's own
gradient, and a non-finite value in job i's rows cannot reach job j's.

Commit (``commit``): for each ready job, the accumulator becomes ``p.grad``;
total norm -> ``clip_grads_with_norm_(1.0)`` -> ``AdamW.step()``, i.e. the
Phase 2 sequence, with one host sync for all committing jobs' norms.
"""

from __future__ import annotations

import contextlib
import logging
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from src.engine.lora import LoraAdapter, LoraHost
from src.engine.loss import NO_TIMER, segment_ce
from src.engine.routing import build_routes, layout
from src.engine.shared_core import CommitOutcome, PassInput, PassOutOfMemory, SegmentOutcome
from src.engine.trainer import OptimConfig, collate

log = logging.getLogger(__name__)


@dataclass
class Slot:
    adapter: LoraAdapter
    optimizer: torch.optim.Optimizer
    cfg: OptimConfig
    acc: Optional[list[torch.Tensor]] = None
    staged: Optional[list[torch.Tensor]] = None

    def params(self) -> list[torch.Tensor]:
        return self.adapter.parameters()

    def clear_grads(self) -> None:
        for p in self.params():
            p.grad = None

    def move_to(self, device: torch.device | str) -> None:
        """Move weights and AdamW moments (param identities are preserved)."""
        self.adapter.to_(device)
        for state in self.optimizer.state.values():
            for k, v in list(state.items()):
                if isinstance(v, torch.Tensor) and k != "step":
                    state[k] = v.to(device)


def new_optimizer(adapter: LoraAdapter, cfg: OptimConfig) -> torch.optim.Optimizer:
    # Identical to trainer.new_state (Phase 2).
    return torch.optim.AdamW(
        adapter.parameters(), lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay, foreach=True
    )


def _is_oom(exc: BaseException) -> bool:
    text = str(exc)
    return "out of memory" in text or "CUBLAS_STATUS_ALLOC_FAILED" in text


class TorchSharedBackend:
    def __init__(
        self,
        host: LoraHost,
        device: torch.device,
        pad_id: int,
        amp: bool = True,
        answer_only: bool = False,
        fast_path: bool = False,
        timer=NO_TIMER,
    ) -> None:
        self.host = host
        self.device = device
        self.pad_id = pad_id
        self.amp = amp  # production: True (fp16 autocast); False = fp32 control in diagnostics
        # Same objective, logits only at supervised positions (H3); False = Phase 3 reference.
        self.answer_only = answer_only
        # A pass with a single job uses the plain single-adapter hook (Phase 2 forward).
        self.fast_path = fast_path
        self.timer = timer
        self.slots: dict[str, Slot] = {}
        self._in_pass: list[str] = []
        self.single_hook_passes = 0
        self.routed_passes = 0

    # ---------------------------------------------------------------- slots
    def add_slot(self, key: str, adapter: LoraAdapter, cfg: OptimConfig) -> None:
        if key in self.slots:
            raise ValueError("slot already exists")
        self.slots[key] = Slot(adapter, new_optimizer(adapter, cfg), cfg)

    def release(self, key: str) -> None:
        slot = self.slots.pop(key, None)
        if slot is not None:
            slot.clear_grads()
            slot.acc = slot.staged = None

    def suspend(self, key: str) -> Slot:
        slot = self.slots.pop(key)
        if slot.acc is not None or slot.staged is not None:
            self.slots[key] = slot
            raise RuntimeError("cannot suspend a slot with a partial step")
        slot.clear_grads()
        slot.move_to("cpu")
        return slot

    def resume(self, key: str, slot: Slot) -> None:
        if key in self.slots:
            raise ValueError("slot already exists")
        slot.move_to(self.device)
        self.slots[key] = slot

    def _on_device(self):
        """Make this GPU the calling thread's current CUDA device (worker threads start on cuda:0)."""
        return torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()

    # ---------------------------------------------------------------- one pass
    def run_pass(self, batch: PassInput) -> dict[str, SegmentOutcome]:
        try:
            with self._on_device():
                return self._run_pass(batch)
        except torch.OutOfMemoryError:
            pass
        except RuntimeError as exc:
            if not _is_oom(exc):  # e.g. CUBLAS_STATUS_ALLOC_FAILED is an OOM in disguise
                raise
        # Outside the except block: the failed frames and their tensors are released.
        self.abort_pass()
        raise PassOutOfMemory("CUDA out of memory during a shared pass")

    def _run_pass(self, batch: PassInput) -> dict[str, SegmentOutcome]:
        segs = batch.segments
        keys = [s.key for s in segs]
        self._in_pass = keys
        for k in keys:
            slot = self.slots[k]
            if slot.staged is not None:
                raise RuntimeError("staged gradients leaked from a previous pass")
            slot.clear_grads()  # p.grad is scratch space for this pass only
        rows = [r for s in segs for r in s.rows]
        ids, att, lab = collate(rows, self.pad_id, self.device)
        seg_rows = [len(s.rows) for s in segs]
        adapters = {k: self.slots[k].adapter for k in keys}
        if self.fast_path and len(segs) == 1:
            attach = self.host.attached(adapters[keys[0]])  # exactly the Phase 2 hook
            self.single_hook_passes += 1
        else:
            ranges = layout([(s.key, len(s.rows)) for s in segs])
            routes = build_routes(ranges, {k: list(a.weights) for k, a in adapters.items()})
            attach = self.host.attached_routes(routes, adapters)
            self.routed_passes += 1

        self.host.model.eval()
        with attach:
            losses = segment_ce(self.host.model, ids, att, lab, rows, ids.shape[1], seg_rows,
                                answer_only=self.answer_only, amp=self.amp, timer=self.timer)
            total = None
            loss_sums = []
            for seg, ce in zip(segs, losses.sums):
                loss_sums.append(ce.detach())
                term = ce * ((1.0 / seg.step_targets) * seg.loss_scale)  # Phase 2 weighting
                total = term if total is None else total + term
            del losses.sums[:]
            with self.timer.phase("backward"):
                total.backward()
        norms = []
        with self.timer.phase("unscale_norm"):
            for seg in segs:
                slot = self.slots[seg.key]
                grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in slot.params()]
                torch._foreach_mul_(grads, 1.0 / seg.loss_scale)  # unscale (exact: power of two)
                slot.staged = grads
                slot.clear_grads()
                norms.append(torch.nn.utils.get_total_norm(grads, foreach=True).float())
        n = len(segs)
        host_counts = all(isinstance(c, int) for c in losses.counts)
        if host_counts:  # answer-only: counts are known on the host already
            vals = torch.stack([*loss_sums, *norms]).tolist()  # one host sync
            counts = list(losses.counts)
            norm_vals = vals[n:]
        else:
            vals = torch.stack([*loss_sums, *(c.float() for c in losses.counts), *norms]).tolist()  # one host sync
            counts = [int(v) for v in vals[n : 2 * n]]
            norm_vals = vals[2 * n :]
        if hasattr(self.timer, "flush"):
            self.timer.flush()
        self._in_pass = []
        return {
            seg.key: SegmentOutcome(loss_sum=vals[i], targets=counts[i], grad_finite=math.isfinite(norm_vals[i]))
            for i, seg in enumerate(segs)
        }

    def accept(self, key: str) -> None:
        slot = self.slots[key]
        if slot.staged is None:
            raise RuntimeError("no staged contribution to accept")
        if slot.acc is None:
            slot.acc = slot.staged
        else:
            torch._foreach_add_(slot.acc, slot.staged)
        slot.staged = None

    def discard(self, key: str) -> None:
        slot = self.slots[key]
        slot.staged = None
        slot.clear_grads()

    def abort_pass(self) -> None:
        """Drop every staged contribution and scratch gradient; accumulators stay intact."""
        for slot in self.slots.values():
            slot.staged = None
            slot.clear_grads()
        self._in_pass = []
        if self.device.type == "cuda":
            with self._on_device():
                torch.cuda.empty_cache()

    # ---------------------------------------------------------------- commit
    def commit(self, keys: Sequence[str]) -> dict[str, CommitOutcome]:
        with self._on_device():
            return self._commit(keys)

    def _commit(self, keys: Sequence[str]) -> dict[str, CommitOutcome]:
        ready = []
        for k in keys:
            slot = self.slots[k]
            if slot.acc is None or slot.staged is not None:
                raise RuntimeError("commit without a complete accumulated step")
            for p, g in zip(slot.params(), slot.acc):
                p.grad = g
            ready.append((k, slot, torch.nn.utils.get_total_norm(slot.acc, foreach=True)))
        vals = torch.stack([n.float() for _, _, n in ready]).tolist()  # one host sync
        out: dict[str, CommitOutcome] = {}
        for (k, slot, norm), v in zip(ready, vals):
            slot.acc = None
            if not math.isfinite(v):
                slot.clear_grads()
                out[k] = CommitOutcome(False, error="NonFiniteGradientNorm")
                continue
            failure = None
            try:
                with self.timer.phase("optimizer"):
                    torch.nn.utils.clip_grads_with_norm_(slot.params(), slot.cfg.max_grad_norm, norm, foreach=True)
                    slot.optimizer.step()
            except Exception as exc:  # noqa: BLE001 - fail only this job; its AdamW state may be partially updated
                failure = type(exc).__name__
            slot.optimizer.zero_grad(set_to_none=True)
            if failure is not None and self.device.type == "cuda":
                torch.cuda.empty_cache()  # give the jobs still to step a chance
            out[k] = CommitOutcome(failure is None, grad_norm=v, error=failure)
        if hasattr(self.timer, "flush"):
            self.timer.flush()
        return out

    def stats(self) -> dict:
        return {"single_hook_passes": self.single_hook_passes, "routed_passes": self.routed_passes,
                "timing_ms": self.timer.stats() if hasattr(self.timer, "stats") else None}
