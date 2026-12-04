"""Supervised next-token positions of a padded batch (pure Python, no torch).

The reference loss (``trainer.Trainer._ce_sum`` and the shared backend with
``answer_only_logits`` off) computes full-vocabulary logits for every padded
position and then selects, in row-major order,

    shift_labels = labels[:, 1:]            # token t is predicted at position t-1
    mask = shift_labels != IGNORE_INDEX     # padding is IGNORE_INDEX
    selected = logits[:, :-1][mask]

``batch_supervision`` returns exactly those positions, in the same order, as
flat indices into the *unshifted* ``(rows x width)`` grid of hidden states
(``row * width + t - 1``), together with the target token of each position and
the number of positions per segment (a segment is a contiguous block of rows,
one per job). Applying the vocabulary projection only to the hidden states at
these indices gives the same logits for the same tokens: the objective is
unchanged, only the logits nobody uses are skipped (hypothesis H3).

Semantics preserved by construction (see the CPU tests against a direct
transcription of the mask):

* causal shift: position ``t - 1`` predicts ``labels[t]``;
* assistant-only masking, EOS supervision and truncation: whatever the encoder
  put in ``labels`` (soup-cli's own labels), unchanged;
* padding: positions at or beyond a row's length are never selected;
* empty supervision: a row with no target contributes no position (the encoder
  already rejects such rows; this module does not need to).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.engine.formatting import IGNORE_INDEX, EncodedExample


@dataclass(frozen=True)
class BatchSupervision:
    positions: tuple[int, ...]  # flat indices into the (rows x width) hidden-state grid
    targets: tuple[int, ...]  # label (token id) to predict at each position
    segment_counts: tuple[int, ...]  # supervised positions per segment, in order

    @property
    def total(self) -> int:
        return len(self.positions)


def batch_supervision(
    rows: Sequence[EncodedExample], width: int, segment_rows: Sequence[int] | None = None
) -> BatchSupervision:
    """Supervised positions of ``rows`` right-padded to ``width``; segments split ``rows`` in order."""
    if segment_rows is None:
        segment_rows = (len(rows),)
    if sum(segment_rows) != len(rows) or any(n <= 0 for n in segment_rows):
        raise ValueError("segment_rows must partition the rows")
    positions: list[int] = []
    targets: list[int] = []
    counts: list[int] = []
    r = 0
    for n in segment_rows:
        before = len(positions)
        for _ in range(n):
            row = rows[r]
            if row.length > width:
                raise ValueError("row longer than the batch width")
            base = r * width - 1
            labels = row.labels
            for t in range(1, row.length):
                lab = labels[t]
                if lab != IGNORE_INDEX:
                    positions.append(base + t)
                    targets.append(lab)
            r += 1
        counts.append(len(positions) - before)
    return BatchSupervision(tuple(positions), tuple(targets), tuple(counts))


def segment_weights(counts: Sequence[int], weights: Sequence[float]) -> list[float]:
    """Per-position objective weight: segment i's weight repeated ``counts[i]`` times."""
    if len(counts) != len(weights):
        raise ValueError("one weight per segment")
    out: list[float] = []
    for c, w in zip(counts, weights):
        out.extend([w] * c)
    return out
