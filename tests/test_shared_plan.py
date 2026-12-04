"""Shared physical batch planner and row routing (pure Python)."""

from __future__ import annotations

import random

import pytest

from src.engine.batching import split_microbatches
from src.engine.routing import RoutingError, RowRange, build_routes, layout, validate_ranges
from src.engine.shared_plan import Candidate, PendingRow, plan_batch


def cand(key: str, lengths: list[int], positions: list[int] | None = None) -> Candidate:
    positions = positions if positions is not None else list(range(len(lengths)))
    return Candidate(key, tuple(PendingRow(p, n) for p, n in zip(positions, lengths)))


def drain_single(lengths: list[int], budget: int) -> list[list[int]]:
    """Repeatedly plan one job until no row is pending (as the core does)."""
    pending = dict(enumerate(lengths))
    groups = []
    while pending:
        plan = plan_batch([cand("a", list(pending.values()), list(pending))], budget)
        groups.append(list(plan.segments[0].positions))
        for p in plan.segments[0].positions:
            del pending[p]
    return groups


# Single job: identical to the Phase 2 microbatch split ----------------------------------
@pytest.mark.parametrize("budget", [64, 300, 1000, 2048, 10**6])
@pytest.mark.parametrize("seed", range(6))
def test_single_job_reproduces_phase2_microbatches(budget, seed):
    rng = random.Random(seed)
    lengths = [rng.randint(5, 400) for _ in range(rng.randint(1, 16))]
    assert drain_single(lengths, budget) == split_microbatches(lengths, budget)


# Real padded shape ----------------------------------------------------------------------
def test_cost_uses_padded_width_not_sum_of_lengths():
    # Sum of lengths = 100 + 4*10 = 140 <= 200, but padded cost would be 5*100 = 500.
    plan = plan_batch([cand("a", [100]), cand("b", [10, 10, 10, 10])], budget=200)
    assert plan.width == 100 and plan.rows == 2 and plan.padded_tokens == 200
    assert plan.real_tokens == 110


def test_short_rows_of_a_later_job_fill_remaining_budget():
    plan = plan_batch([cand("a", [50, 50]), cand("b", [40, 40, 40, 30])], budget=300)
    assert plan.keys == ("a", "b")
    assert plan.segment("a").rows == 2 and plan.segment("b").rows == 4
    assert plan.padded_tokens == 300


def test_longer_row_of_a_later_job_is_skipped_but_shorter_taken():
    plan = plan_batch([cand("a", [20, 20]), cand("b", [200, 20])], budget=100)
    assert plan.segment("b").positions == (1,)
    assert plan.width == 20 and plan.padded_tokens == 60


def test_oversized_first_row_still_runs_alone():
    plan = plan_batch([cand("a", [900, 5]), cand("b", [5])], budget=128)
    assert plan.keys == ("a",) and plan.rows == 1 and plan.width == 900


def test_priority_order_and_max_segments():
    plan = plan_batch([cand("x", [10]), cand("y", [10]), cand("z", [10])], budget=1000, max_segments=2)
    assert plan.keys == ("x", "y")


def test_empty_candidates_and_validation():
    assert plan_batch([], 10) is None
    assert plan_batch([Candidate("a", ())], 10) is None
    with pytest.raises(ValueError):
        plan_batch([cand("a", [1]), cand("a", [1])], 10)
    with pytest.raises(ValueError):
        plan_batch([cand("a", [1])], 0)
    with pytest.raises(ValueError):
        plan_batch([cand("a", [0])], 10)


@pytest.mark.parametrize("seed", range(40))
def test_random_plans_respect_budget_and_ownership(seed):
    rng = random.Random(seed)
    budget = rng.choice([64, 256, 1024, 2048])
    cands = []
    for j in range(rng.randint(1, 5)):
        n = rng.randint(0, 8)
        positions = rng.sample(range(16), n)
        cands.append(cand(f"j{j}", [rng.randint(1, 600) for _ in range(n)], positions))
    plan = plan_batch(cands, budget)
    if plan is None:
        assert all(not c.rows for c in cands)
        return
    assert plan.rows == 1 or plan.padded_tokens <= budget
    assert plan.width == max(n for s in plan.segments for n in s.lengths)
    by_key = {c.key: c for c in cands}
    order = [c.key for c in cands]
    assert list(plan.keys) == sorted(plan.keys, key=order.index)  # priority order kept
    for seg in plan.segments:
        pending = {r.pos: r.length for r in by_key[seg.key].rows}
        assert len(set(seg.positions)) == seg.rows  # no duplicated row
        assert all(pending[p] == n for p, n in zip(seg.positions, seg.lengths))  # only pending rows
    first = next(c for c in cands if c.rows)
    assert plan.keys[0] == first.key  # forward progress for the top job


# Routing -------------------------------------------------------------------------------
def test_layout_is_contiguous_in_order():
    rr = layout([("a", 2), ("b", 3), ("c", 1)])
    assert rr == (RowRange("a", 0, 2), RowRange("b", 2, 5), RowRange("c", 5, 6))
    validate_ranges(rr, 6)


def test_layout_rejects_bad_input():
    with pytest.raises(RoutingError):
        layout([])
    with pytest.raises(RoutingError):
        layout([("a", 0)])
    with pytest.raises(RoutingError):
        layout([("a", 1), ("a", 1)])
    with pytest.raises(RoutingError):
        validate_ranges([RowRange("a", 0, 2), RowRange("b", 3, 4)], 4)
    with pytest.raises(RoutingError):
        validate_ranges([RowRange("a", 0, 2)], 3)


def test_routes_for_heterogeneous_targets_and_untargeted_rows():
    rr = layout([("a", 2), ("b", 3), ("c", 1)])
    routes = build_routes(rr, {"a": ["q", "v"], "b": ["v", "down"], "c": ["q"]})
    assert set(routes) == {"q", "v", "down"}
    q = routes["q"]
    assert q.pieces == (RowRange("a", 0, 2), (2, 5), RowRange("c", 5, 6))
    assert [r.key for r in q.adapted] == ["a", "c"]
    assert routes["v"].pieces == (RowRange("a", 0, 2), RowRange("b", 2, 5), (5, 6))
    assert routes["down"].pieces == ((0, 2), RowRange("b", 2, 5), (5, 6))
    for route in routes.values():  # pieces always partition all rows, in order
        pos = 0
        for p in route.pieces:
            s, e = (p.start, p.end) if isinstance(p, RowRange) else p
            assert s == pos and e > s
            pos = e
        assert pos == route.total_rows == 6


def test_routes_need_registered_adapters():
    with pytest.raises(RoutingError):
        build_routes(layout([("a", 1)]), {})


def test_shared_engine_orchestration_modules_are_torch_free():
    """AGENTS.md: planning, routing, core, session, memory and engine stay CPU-testable."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src" / "engine"
    for name in ("shared_plan", "routing", "shared_core", "shared_session", "memory", "shared_engine"):
        tree = ast.parse((root / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            for m in mods:
                top = m.split(".")[0]
                assert top not in ("torch", "transformers", "peft"), f"{name} imports {m}"
                assert m not in ("src.engine.shared_backend", "src.engine.runtime", "src.engine.lora",
                                 "src.engine.trainer"), f"{name} imports torch-backed {m}"
