"""Per-segment causal-LM cross-entropy for a padded batch (torch).

Two implementations of the *same* objective:

* ``full`` (reference; Phases 2-4 production): ``model(...)`` computes logits for
  every padded position (``rows x width x vocab``); each segment then selects
  its shifted supervised positions with a boolean mask and upcasts them to
  FP32. This code is unchanged from Phases 2-4 and stays the default.
* ``answer_only`` (H3, ``SOUP_ANSWER_ONLY_LOGITS``): the decoder computes hidden
  states; only the hidden states at the supervised positions
  (``supervision.batch_supervision``, same positions and order as the mask) go
  through ``lm_head``; FP32 cross-entropy per token, summed per segment.

Both run under fp16 autocast exactly like the reference: ``lm_head`` sees the
same fp16 hidden states and produces the same fp16 logits for those positions
(up to GEMM tiling, i.e. ULP-level differences), which are upcast to FP32 before
the cross-entropy. Gradients reach the hidden states only at supervised
positions in both cases (the reference's other logits get zero gradient). The
vocabulary projection is the frozen ``lm_head``; no adapter targets it.

Both return one FP32 CE *sum* per segment plus the segment's supervised-token
count; callers weight each sum by ``loss_scale / N_step`` exactly as before.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

from src.engine.formatting import IGNORE_INDEX, EncodedExample
from src.engine.supervision import batch_supervision


@dataclass
class SegmentLosses:
    sums: list[torch.Tensor]  # FP32 CE sum per segment (differentiable)
    counts: list[torch.Tensor] | list[int]  # supervised tokens per segment (device tensors or host ints)


class _NoTimer:
    def phase(self, _name: str):
        return contextlib.nullcontext()


NO_TIMER = _NoTimer()


def full_logits_ce(
    model, ids: torch.Tensor, att: torch.Tensor, lab: torch.Tensor, segment_rows: Sequence[int],
    amp: bool = True, timer=NO_TIMER,
) -> SegmentLosses:
    """Reference implementation: full-vocabulary logits, boolean-mask selection per segment."""
    with timer.phase("forward"):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    with timer.phase("lm_head_ce"):
        shift = lab[:, 1:]
        sums: list[torch.Tensor] = []
        counts: list[torch.Tensor] = []
        start = 0
        for n in segment_rows:
            sl = shift[start : start + n]
            mask = sl != IGNORE_INDEX
            selected = logits[start : start + n, :-1][mask].float()
            sums.append(F.cross_entropy(selected, sl[mask], reduction="sum"))
            counts.append(mask.sum())
            start += n
        del logits
    return SegmentLosses(sums, counts)


def decoder_and_head(model):
    """(decoder, lm_head) of a causal LM such as ``Qwen3ForCausalLM``."""
    decoder = getattr(model, "model", None)
    if decoder is None:
        decoder = model.get_decoder()
    head = model.get_output_embeddings()
    if decoder is None or head is None:
        raise RuntimeError("model does not expose a decoder and an output projection")
    return decoder, head


def answer_only_ce(
    model, ids: torch.Tensor, att: torch.Tensor, rows: Sequence[EncodedExample], width: int,
    segment_rows: Sequence[int], amp: bool = True, timer=NO_TIMER,
    supervision=None,
) -> SegmentLosses:
    """Vocabulary projection and CE at supervised positions only (same objective as ``full_logits_ce``)."""
    sup = supervision if supervision is not None else batch_supervision(rows, width, segment_rows)
    device = ids.device
    idx = torch.tensor(sup.positions, dtype=torch.long).to(device, non_blocking=True)
    tgt = torch.tensor(sup.targets, dtype=torch.long).to(device, non_blocking=True)
    decoder, head = decoder_and_head(model)
    with timer.phase("forward"):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            hidden = decoder(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    with timer.phase("lm_head_ce"):
        flat = hidden.reshape(-1, hidden.shape[-1])
        picked = flat.index_select(0, idx)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = head(picked)
        tok = F.cross_entropy(logits.float(), tgt, reduction="none")
        sums = [part.sum() for part in tok.split(list(sup.segment_counts))]
    return SegmentLosses(sums, list(sup.segment_counts))


def segment_ce(
    model, ids, att, lab, rows: Sequence[EncodedExample], width: int, segment_rows: Sequence[int],
    *, answer_only: bool, amp: bool = True, timer=NO_TIMER,
) -> SegmentLosses:
    if answer_only:
        return answer_only_ce(model, ids, att, rows, width, segment_rows, amp=amp, timer=timer)
    return full_logits_ce(model, ids, att, lab, segment_rows, amp=amp, timer=timer)


class PhaseTimer:
    """CUDA-event timing of named phases (development only: ``flush`` synchronizes).

    Disabled timers are free: ``phase`` returns a null context and nothing is recorded.
    """

    def __init__(self, device: torch.device, enabled: bool) -> None:
        self.device = device
        self.enabled = enabled and device.type == "cuda"
        self._open: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self.ms: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    @contextlib.contextmanager
    def _record(self, name: str):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self._open.append((name, start, end))

    def phase(self, name: str):
        return self._record(name) if self.enabled else contextlib.nullcontext()

    def flush(self) -> None:
        if not self._open:
            return
        torch.cuda.synchronize(self.device)
        for name, s, e in self._open:
            self.ms[name] = self.ms.get(name, 0.0) + s.elapsed_time(e)
            self.counts[name] = self.counts.get(name, 0) + 1
        self._open.clear()

    def stats(self) -> Optional[dict]:
        if not self.enabled:
            return None
        return {name: {"ms_total": round(v, 3), "count": self.counts[name]} for name, v in sorted(self.ms.items())}
