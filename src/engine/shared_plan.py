"""Physical batch planner for shared multi-adapter passes (pure Python).

Each active job exposes the *pending rows of its current logical step only*:
rows of step k+1 depend on the parameters after step k, so they can never be
in the same pass. The planner packs pending rows of several jobs into one
padded physical batch:

* cost = ``rows * width`` where ``width`` is the longest row in the batch (the
  real padded shape, not the sum of unpadded lengths); cost <= ``budget``;
* jobs are visited in the given priority order, and each job's rows are taken
  longest first (the order Phase 2 uses for microbatches), skipping rows that
  would push the cost over budget;
* each job's rows form one contiguous segment (see ``routing.py``);
* forward progress: the first row of the first job is always taken, even if it
  alone exceeds the budget, so a valid job can always run on its own.

With a single job this produces exactly the microbatches of
``batching.split_microbatches`` (one per pass), so a lone job in the shared
engine follows the Phase 2 split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence


@dataclass(frozen=True)
class PendingRow:
    pos: int  # position within the job's current logical step
    length: int  # tokens (unpadded)


@dataclass(frozen=True)
class Candidate:
    key: str
    rows: tuple[PendingRow, ...]  # pending rows of the current logical step


@dataclass(frozen=True)
class PlannedSegment:
    key: str
    positions: tuple[int, ...]
    lengths: tuple[int, ...]

    @property
    def rows(self) -> int:
        return len(self.positions)


@dataclass(frozen=True)
class BatchPlan:
    segments: tuple[PlannedSegment, ...]
    width: int

    @property
    def rows(self) -> int:
        return sum(s.rows for s in self.segments)

    @property
    def padded_tokens(self) -> int:
        return self.rows * self.width

    @property
    def real_tokens(self) -> int:
        return sum(sum(s.lengths) for s in self.segments)

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(s.key for s in self.segments)

    def segment(self, key: str) -> PlannedSegment:
        for s in self.segments:
            if s.key == key:
                return s
        raise KeyError(key)


def plan_batch(
    candidates: Sequence[Candidate],
    budget: int,
    max_segments: Optional[int] = None,
) -> Optional[BatchPlan]:
    """Pack one physical batch; ``None`` only if no candidate has a pending row."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    if max_segments is not None and max_segments < 1:
        raise ValueError("max_segments must be >= 1")
    seen: set[str] = set()
    segments: list[PlannedSegment] = []
    width = 0
    total_rows = 0
    for cand in candidates:
        if cand.key in seen:
            raise ValueError("duplicate candidate")
        seen.add(cand.key)
        if not cand.rows:
            continue
        if max_segments is not None and len(segments) >= max_segments:
            break
        taken: list[PendingRow] = []
        for row in sorted(cand.rows, key=lambda r: (-r.length, r.pos)):
            if row.length <= 0:
                raise ValueError("row length must be positive")
            new_width = max(width, row.length)
            forced = total_rows == 0 and not taken  # forward-progress guarantee
            if forced or (total_rows + len(taken) + 1) * new_width <= budget:
                taken.append(row)
                width = new_width
        if taken:
            segments.append(
                PlannedSegment(cand.key, tuple(r.pos for r in taken), tuple(r.length for r in taken))
            )
            total_rows += len(taken)
    if not segments:
        return None
    return BatchPlan(tuple(segments), width)
