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
class SharePolicy:
    """Adaptive sharing (Phase 5): add other jobs' rows only while sharing pays.

    The cost of a pass is modelled as ``overhead_tokens + rows * width`` (padded-token
    units; ``overhead_tokens`` is the fixed per-pass cost, measured online by
    ``PassCostModel``). The leader (first job with pending rows, i.e. the most urgent)
    takes its rows as in the greedy planner. A row of another job is added only if the
    predicted pass cost stays within ``(1 + max_leader_slowdown)`` times the leader's
    own pass cost. Small, overhead-dominated passes are therefore shared (the fixed cost
    is amortized, which is where the Tiny gain came from), while large passes, or rows
    that would widen the padding of everyone, are not (they would only delay the leader).
    """

    overhead_tokens: float
    max_leader_slowdown: float

    def limit(self, leader_padded_tokens: int) -> float:
        return (1.0 + self.max_leader_slowdown) * (self.overhead_tokens + leader_padded_tokens) - self.overhead_tokens


@dataclass(frozen=True)
class BatchPlan:
    segments: tuple[PlannedSegment, ...]
    width: int
    share_rejected_rows: int = 0  # rows within the budget left out by the share policy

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
    share: Optional[SharePolicy] = None,
) -> Optional[BatchPlan]:
    """Pack one physical batch; ``None`` only if no candidate has a pending row.

    ``share=None`` is the Phase 3 greedy planner. With a ``SharePolicy`` the leader is
    planned identically and followers are limited by the policy (see ``SharePolicy``).
    """
    if budget <= 0:
        raise ValueError("budget must be positive")
    if max_segments is not None and max_segments < 1:
        raise ValueError("max_segments must be >= 1")
    seen: set[str] = set()
    segments: list[PlannedSegment] = []
    width = 0
    total_rows = 0
    limit: float = float(budget)
    rejected = 0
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
            cost = (total_rows + len(taken) + 1) * new_width
            if forced or cost <= min(budget, limit):
                taken.append(row)
                width = new_width
            elif cost <= budget:
                rejected += 1  # would fit the budget, but sharing would not pay
        if taken:
            segments.append(
                PlannedSegment(cand.key, tuple(r.pos for r in taken), tuple(r.length for r in taken))
            )
            total_rows += len(taken)
            if share is not None and len(segments) == 1:
                limit = min(float(budget), share.limit(total_rows * width))
    if not segments:
        return None
    return BatchPlan(tuple(segments), width, rejected)


class PassCostModel:
    """Online fit of ``seconds = a + b * padded_tokens`` over recent passes (pure Python).

    Exponentially weighted least squares (``decay`` per observation). ``overhead_tokens``
    is ``a / b``: the fixed cost of one pass expressed in padded tokens. Until enough
    spread-out samples exist (or if the fit is degenerate) the prior is returned, so a
    decision is always defined. Bounds keep one noisy fit from flipping the policy.
    """

    def __init__(self, prior_overhead_tokens: float, decay: float = 0.98, min_samples: float = 8.0,
                 max_overhead_tokens: float = 16384.0) -> None:
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        self.prior = float(prior_overhead_tokens)
        self.decay = decay
        self.min_samples = min_samples
        self.max_overhead = max_overhead_tokens
        self._n = self._sx = self._sy = self._sxx = self._sxy = 0.0
        self.samples = 0

    def observe(self, padded_tokens: int, seconds: float) -> None:
        if padded_tokens <= 0 or not seconds > 0.0:
            return
        d = self.decay
        x, y = float(padded_tokens), float(seconds)
        self._n = d * self._n + 1.0
        self._sx = d * self._sx + x
        self._sy = d * self._sy + y
        self._sxx = d * self._sxx + x * x
        self._sxy = d * self._sxy + x * y
        self.samples += 1

    def coefficients(self) -> Optional[tuple[float, float]]:
        n = self._n
        if n < self.min_samples:
            return None
        var = self._sxx - self._sx * self._sx / n
        if var <= 1e-9 * max(1.0, self._sxx):
            return None  # every pass had the same size: the intercept is not identifiable
        b = (self._sxy - self._sx * self._sy / n) / var
        a = (self._sy - b * self._sx) / n
        if b <= 0.0:
            return None
        return a, b

    def overhead_tokens(self) -> float:
        coef = self.coefficients()
        if coef is None:
            return self.prior
        a, b = coef
        return min(self.max_overhead, max(0.0, a / b))
