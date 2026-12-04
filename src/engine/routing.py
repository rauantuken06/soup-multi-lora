"""Row routing for shared multi-adapter passes (pure Python, no torch).

A physical batch is a stack of padded rows. Rows are grouped into contiguous,
non-overlapping *segments*, one per participating job, in batch order. For a
target module (e.g. ``model.layers.3.self_attn.q_proj``), only the segments of
jobs whose adapter targets that module receive a LoRA contribution; every other
row passes through with the frozen base output unchanged.

This module builds and validates that table. The torch hook in ``lora.py`` only
reads it, so the row-ownership rules are CPU-testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


class RoutingError(ValueError):
    pass


@dataclass(frozen=True)
class RowRange:
    """Rows ``[start, end)`` of the physical batch owned by job ``key``."""

    key: str
    start: int
    end: int

    @property
    def rows(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class ModuleRoute:
    """For one module: the row ranges that get an adapter, plus pass-through gaps.

    ``pieces`` partitions ``[0, total_rows)`` in order. Each piece is either a
    ``RowRange`` (adapter of ``key`` applies) or a pass-through ``(start, end)`` tuple.
    """

    module: str
    total_rows: int
    pieces: tuple[RowRange | tuple[int, int], ...]

    @property
    def adapted(self) -> tuple[RowRange, ...]:
        return tuple(p for p in self.pieces if isinstance(p, RowRange))


def layout(segment_rows: Sequence[tuple[str, int]]) -> tuple[RowRange, ...]:
    """Contiguous row ranges for ``[(key, n_rows), ...]`` in the given order."""
    out, start, seen = [], 0, set()
    for key, n in segment_rows:
        if n <= 0:
            raise RoutingError("a segment must have at least one row")
        if key in seen:
            raise RoutingError("a job may own only one contiguous segment per pass")
        seen.add(key)
        out.append(RowRange(key, start, start + n))
        start += n
    if not out:
        raise RoutingError("empty batch")
    return tuple(out)


def validate_ranges(ranges: Sequence[RowRange], total_rows: int) -> None:
    """Ranges must be ordered, contiguous, non-empty and cover exactly ``total_rows``."""
    pos = 0
    for r in ranges:
        if r.start != pos or r.end <= r.start:
            raise RoutingError("row ranges must be contiguous, ordered and non-empty")
        pos = r.end
    if pos != total_rows:
        raise RoutingError("row ranges must cover the whole batch")


def build_routes(
    ranges: Sequence[RowRange],
    modules_of: Mapping[str, Iterable[str]],
) -> dict[str, ModuleRoute]:
    """Per-module routes. ``modules_of[key]`` lists the module paths job ``key`` adapts."""
    total = ranges[-1].end if ranges else 0
    validate_ranges(ranges, total)
    owners: dict[str, set[str]] = {}
    for r in ranges:
        if r.key not in modules_of:
            raise RoutingError("segment without a registered adapter")
        for m in modules_of[r.key]:
            owners.setdefault(m, set()).add(r.key)
    routes = {}
    for module, keys in owners.items():
        pieces: list[RowRange | tuple[int, int]] = []
        gap_start = None
        for r in ranges:
            if r.key in keys:
                if gap_start is not None:
                    pieces.append((gap_start, r.start))
                    gap_start = None
                pieces.append(r)
            elif gap_start is None:
                gap_start = r.start
        if gap_start is not None:
            pieces.append((gap_start, total))
        routes[module] = ModuleRoute(module, total, tuple(pieces))
    return routes
