"""Single-adapter training loop (torch).

Numerics (brief §1.4, reference = ``soup train`` with HF Trainer fp16 AMP):

* Frozen FP16 base; FP32 LoRA weights and AdamW states; forward under
  ``torch.autocast("cuda", float16)``.
* Step objective = token-mean cross-entropy over all supervised (shifted)
  tokens in the logical step, accumulated exactly across microbatches
  (``batching.accumulate_token_weighted``). CE is computed in FP32 on the
  selected positions only.
* Dynamic loss scaling as in ``torch.amp.GradScaler`` (init 2**16, backoff
  0.5, growth 2 every 2000 good steps), with one deliberate difference:
  GradScaler *skips* an optimizer step whose gradients overflow; we instead
  recompute the same step at the lower scale, so every one of the
  ``total_steps`` steps is applied. A non-finite *loss* (forward overflow) or
  an overflow at the minimum scale fails the job; nothing is silently skipped.
* Unscale -> clip total grad norm to 1.0 -> AdamW(betas 0.9/0.999, eps 1e-8,
  weight decay 0.01, constant lr). No scheduler, no warmup.
* One host sync per step (loss and grad norm fetched together).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from src.engine.batching import StepPlan, TrainCursor, accumulate_token_weighted, split_microbatches

# Requires torch >= 2.6 (get_total_norm / clip_grads_with_norm_); soup-cli 0.78.0 requires the same.
from src.engine.formatting import IGNORE_INDEX, EncodedExample
from src.engine.lora import LoraAdapter, LoraHost
from src.engine.loss import NO_TIMER, segment_ce


class NonFiniteLossError(RuntimeError):
    pass


class GradientOverflowError(RuntimeError):
    pass


@dataclass(frozen=True)
class OptimConfig:
    lr: float
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    init_loss_scale: float = 2.0**16
    min_loss_scale: float = 1.0
    growth_interval: int = 2000


@dataclass
class JobTrainState:
    """Everything needed to continue a job exactly (adapter, optimizer, cursor)."""

    adapter: LoraAdapter
    optimizer: torch.optim.Optimizer
    plan: StepPlan
    encoded: list[EncodedExample]
    cursor: TrainCursor = field(default_factory=TrainCursor)
    loss_scale: float = 2.0**16
    good_steps: int = 0
    last_loss: Optional[float] = None
    overflow_retries: int = 0

    def move_to(self, device: torch.device | str) -> None:
        """Move adapter weights and optimizer moments (e.g. to CPU on pause)."""
        self.adapter.to_(device)
        for state in self.optimizer.state.values():
            for k, v in list(state.items()):
                if isinstance(v, torch.Tensor) and k != "step":
                    state[k] = v.to(device)


def new_state(
    adapter: LoraAdapter, encoded: list[EncodedExample], batch_size: int, epochs: int, seed: int, cfg: OptimConfig
) -> JobTrainState:
    opt = torch.optim.AdamW(
        adapter.parameters(),
        lr=cfg.lr,
        betas=cfg.betas,
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        foreach=True,
    )
    plan = StepPlan(n=len(encoded), batch_size=batch_size, epochs=epochs, seed=seed)
    return JobTrainState(adapter=adapter, optimizer=opt, plan=plan, encoded=encoded, loss_scale=cfg.init_loss_scale)


def collate(rows: list[EncodedExample], pad_id: int, device: torch.device):
    width = max(r.length for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    att = torch.zeros((len(rows), width), dtype=torch.long)
    lab = torch.full((len(rows), width), IGNORE_INDEX, dtype=torch.long)
    for i, r in enumerate(rows):
        n = r.length
        ids[i, :n] = torch.tensor(r.input_ids, dtype=torch.long)
        att[i, :n] = 1
        lab[i, :n] = torch.tensor(r.labels, dtype=torch.long)
    return ids.to(device, non_blocking=True), att.to(device, non_blocking=True), lab.to(device, non_blocking=True)


@dataclass
class StepGradients:
    """Result of accumulating one logical step (grads left unscaled in ``p.grad``)."""

    loss_sum: torch.Tensor  # sum of token CE over the step (device scalar)
    n_targets: int  # supervised tokens in the whole logical step
    norm: torch.Tensor  # total L2 norm of the unscaled, unclipped gradients
    n_microbatches: int


class Trainer:
    def __init__(
        self,
        host: LoraHost,
        device: torch.device,
        pad_id: int,
        micro_token_budget: int,
        amp: bool = True,
        answer_only: bool = False,
        timer=NO_TIMER,
    ) -> None:
        self.host = host
        self.device = device
        self.pad_id = pad_id
        self.budget = micro_token_budget
        self.amp = amp  # production: always True (fp16 autocast). False = fp32 control for diagnostics.
        # False: the Phase 2 full-logits loss (reference). True: answer-only logits (H3), same objective.
        self.answer_only = answer_only
        self.timer = timer

    def _ce_sum(self, rows: list[EncodedExample]) -> torch.Tensor:
        ids, att, lab = collate(rows, self.pad_id, self.device)
        losses = segment_ce(self.host.model, ids, att, lab, rows, ids.shape[1], [len(rows)],
                            answer_only=self.answer_only, amp=self.amp, timer=self.timer)
        return losses.sums[0]

    def _backward(self, s: torch.Tensor, weight: float) -> None:
        with self.timer.phase("backward"):
            s.backward()

    def microbatches(self, st: JobTrainState, indices: list[int], budget: Optional[int] = None) -> list[list[EncodedExample]]:
        rows = [st.encoded[i] for i in indices]
        split = split_microbatches([r.length for r in rows], budget or self.budget)
        return [[rows[i] for i in g] for g in split]

    def accumulate_gradients(
        self, st: JobTrainState, indices: list[int], budget: Optional[int] = None
    ) -> StepGradients:
        """Forward/backward every microbatch of one logical step at ``st.loss_scale``.

        Leaves the *unscaled, unclipped* gradient of the step's token-mean loss in
        each adapter parameter's ``.grad``. The adapter must be attached.
        """
        groups = self.microbatches(st, indices, budget)
        params = st.adapter.parameters()
        st.optimizer.zero_grad(set_to_none=True)
        scale = st.loss_scale
        total, n_step = accumulate_token_weighted(
            groups,
            targets_of=lambda g: sum(r.n_targets for r in g),
            forward_sum=self._ce_sum,
            backward=lambda s, w: self._backward(s * (w * scale), w),
        )
        grads = [p.grad for p in params if p.grad is not None]
        torch._foreach_mul_(grads, 1.0 / scale)
        norm = torch.nn.utils.get_total_norm(grads, foreach=True)
        return StepGradients(loss_sum=total.detach(), n_targets=n_step, norm=norm, n_microbatches=len(groups))

    def _one_step(self, st: JobTrainState, cfg: OptimConfig, indices: list[int]) -> float:
        params = st.adapter.parameters()
        while True:
            g = self.accumulate_gradients(st, indices)
            loss_val, norm_val = torch.stack([g.loss_sum / g.n_targets, g.norm.float()]).tolist()
            if not math.isfinite(loss_val):
                raise NonFiniteLossError(f"non-finite loss at step {st.cursor.done_steps + 1}")
            if math.isfinite(norm_val):
                break
            # Gradient overflow under loss scaling: retry this step at a lower scale.
            st.overflow_retries += 1
            st.good_steps = 0
            st.loss_scale *= 0.5
            if st.loss_scale < cfg.min_loss_scale:
                raise GradientOverflowError(f"gradients overflow at minimum loss scale (step {st.cursor.done_steps + 1})")
        # Same as clip_grad_norm_(params, max_norm): it computes this norm, then scales.
        with self.timer.phase("optimizer"):
            torch.nn.utils.clip_grads_with_norm_(params, cfg.max_grad_norm, g.norm, foreach=True)
            st.optimizer.step()
        st.optimizer.zero_grad(set_to_none=True)
        flush = getattr(self.timer, "flush", None)
        if flush is not None:
            flush()
        st.good_steps += 1
        if st.good_steps % cfg.growth_interval == 0:
            st.loss_scale *= 2.0
        return loss_val

    def run(
        self,
        st: JobTrainState,
        cfg: OptimConfig,
        report_step: Callable[[int, Optional[float]], None],
        should_yield: Callable[[], bool],
        allow_yield: bool,
    ) -> bool:
        """Train until finished (returns False) or yielded at a step boundary (True)."""
        self.host.model.eval()  # no dropout anywhere; base weights are frozen
        with self.host.attached(st.adapter):
            for cursor, indices in st.plan.remaining(st.cursor):
                loss = self._one_step(st, cfg, indices)
                st.cursor = st.plan.advance(cursor)
                st.last_loss = loss
                report_step(st.cursor.done_steps, loss)
                if allow_yield and not st.plan.is_finished(st.cursor) and should_yield():
                    return True
        return False
