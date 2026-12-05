"""Queue orderings that maximize on-time completions (pure Python, deterministic).

``deadline_count_order`` implements the Moore-Hodgson rule, extended to
``machines`` identical GPUs with a conservative completion estimate:

1. Visit jobs in EDF order (deadline, then shortest estimated work, then the
   caller's tie-break, e.g. arrival sequence).
2. Keep a tentative on-time set. Job k's completion is estimated as
   ``start + (work before k) / machines + work_k``: the work queued before it
   is shared by all GPUs, its own work runs on one.
3. If the job just added would finish after its deadline, drop the job with
   the most work from the on-time set (it is the one that frees the most time;
   on one machine this is exactly Moore-Hodgson, which maximizes the number of
   jobs that meet their deadlines).
4. Result: the on-time set in EDF order, then the dropped jobs in EDF order.
   Dropped jobs still run (nothing is skipped); they just stop delaying jobs
   that can still make it.

With equal deadlines (a burst of batch jobs) this runs the shortest jobs first,
which completes the most jobs by the common deadline. With distinct deadlines
it is EDF until EDF would miss.

Starvation guard: jobs that have waited longer than ``max_wait_s`` come first,
oldest first, regardless of the rule above, so a job that keeps being dropped
under sustained overload still runs.

Inputs are only the service's own estimates (``WorkEstimator``) and the
deadlines it computed; nothing depends on workload names or harness data.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Generic, Hashable, Sequence, TypeVar

K = TypeVar("K", bound=Hashable)


@dataclass(frozen=True)
class OrderItem(Generic[K]):
    key: K
    deadline: float
    work_s: float  # estimated remaining processing time on one GPU
    arrival: float
    tiebreak: int  # deterministic final tie-break (admission sequence)


def deadline_count_order(
    items: Sequence[OrderItem[K]], start: float, machines: int = 1, now: float | None = None,
    max_wait_s: float | None = None,
) -> list[K]:
    if machines < 1:
        raise ValueError("machines must be >= 1")
    aged: list[OrderItem[K]] = []
    rest: list[OrderItem[K]] = []
    for it in items:
        if max_wait_s is not None and now is not None and now - it.arrival > max_wait_s:
            aged.append(it)
        else:
            rest.append(it)
    aged.sort(key=lambda i: (i.arrival, i.tiebreak))
    edf = sorted(rest, key=lambda i: (i.deadline, i.work_s, i.tiebreak))
    # Work of the aged jobs runs first and delays everything else.
    queued = sum(max(0.0, i.work_s) for i in aged)
    on_time: dict[int, OrderItem[K]] = {}
    heap: list[tuple[float, int, int]] = []  # (-work, -tiebreak, index): max work first, latest seq on ties
    for idx, it in enumerate(edf):
        w = max(0.0, it.work_s)
        on_time[idx] = it
        heapq.heappush(heap, (-w, -it.tiebreak, idx))
        if start + queued / machines + w > it.deadline:
            neg_w, _, drop = heapq.heappop(heap)
            del on_time[drop]
            if drop != idx:  # an earlier, longer job made room; the new job stays on time
                queued += w - (-neg_w)
        else:
            queued += w
    late = [it for idx, it in enumerate(edf) if idx not in on_time]
    return [i.key for i in aged] + [on_time[i].key for i in sorted(on_time)] + [i.key for i in late]
