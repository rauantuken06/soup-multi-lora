"""Shared multi-adapter training orchestrator (pure Python, no torch).

One ``SharedTrainerCore`` drives one GPU. Every physical pass trains rows of
several jobs at once through a ``SharedBackend`` (``shared_backend.py`` on GPU,
a numeric fake in the CPU tests). This module owns everything that decides
*correctness*; the backend only executes.

Per-job state (``JobProgress``): step plan and cursor (seeded order, Phase 2
``StepPlan``), the pending rows of the current logical step, the step's
supervised-token denominator ``N_step``, the partial step loss, the job's own
dynamic loss scale and growth counter, and its overflow count.

Transaction boundaries of one pass
----------------------------------
1. **Before**: committed state = adapter weights + AdamW state (changed only at
   commit) and, per job, an FP32 accumulator holding the unscaled sum of the
   contributions already accepted for the current logical step.
2. **During** ``backend.run_pass``: the backend stages each job's contribution
   of this pass (``p.grad`` is scratch space for exactly one pass); accumulators
   and optimizer state are untouched.
3. **After**, per job: a non-finite loss fails that job; a non-finite
   contribution (fp16 overflow under loss scaling) is discarded, the job halves
   its own scale and its rows stay pending; otherwise the contribution is
   accepted into the accumulator and its rows leave the pending set.
   Policy ``replay`` instead discards the whole pass whenever any job
   overflows, keeping all rows pending.
4. **Abort** (``PassOutOfMemory`` or any other exception): every staged
   contribution is dropped, nothing else changed; OOM retries with a smaller
   budget, other errors retry each participant alone (single-adapter fallback)
   and fail only the job that still fails alone.
5. **Commit**: a job whose step has no pending rows is committed (clip, AdamW)
   by ``backend.commit``. Only after a successful commit do the cursor and
   ``done_steps`` advance and the step is reported. A failed commit fails the
   job, since its optimizer state may be partially updated.

A job never receives rows of step k+1 before step k is committed: the planner
only sees the pending rows of the current step.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Protocol, Sequence

from src.engine.batching import StepPlan, TrainCursor
from src.engine.formatting import EncodedExample
from src.engine.shared_plan import BatchPlan, Candidate, PassCostModel, PendingRow, SharePolicy, plan_batch

log = logging.getLogger(__name__)

ReportFn = Callable[[int, Optional[float]], None]


# ----------------------------------------------------------------- backend contract
class PassOutOfMemory(RuntimeError):
    """The device ran out of memory during a pass (before any commit)."""


@dataclass(frozen=True)
class SegmentInput:
    key: str
    rows: tuple[EncodedExample, ...]
    loss_scale: float
    step_targets: int  # N_step: supervised tokens of the job's whole logical step


@dataclass(frozen=True)
class PassInput:
    segments: tuple[SegmentInput, ...]
    width: int


@dataclass(frozen=True)
class SegmentOutcome:
    loss_sum: float  # sum of token cross-entropy over the segment (unscaled)
    targets: int  # supervised tokens the backend counted in the segment
    grad_finite: bool  # the unscaled contribution is finite everywhere


@dataclass(frozen=True)
class CommitOutcome:
    ok: bool
    grad_norm: Optional[float] = None
    error: Optional[str] = None


class SharedBackend(Protocol):
    def run_pass(self, batch: PassInput) -> dict[str, SegmentOutcome]: ...

    def accept(self, key: str) -> None: ...

    def discard(self, key: str) -> None: ...

    def abort_pass(self) -> None: ...

    def commit(self, keys: Sequence[str]) -> dict[str, CommitOutcome]: ...

    def release(self, key: str) -> None: ...


# ----------------------------------------------------------------- job progress
class GradientOverflowError(RuntimeError):
    pass


class NonFiniteLossError(RuntimeError):
    pass


@dataclass
class ProgressState:
    """Pure-Python part of a job's resumable state (at a committed step boundary)."""

    plan: StepPlan
    cursor: TrainCursor
    loss_scale: float
    good_steps: int = 0
    last_loss: Optional[float] = None


@dataclass
class JobProgress:
    key: str
    encoded: list[EncodedExample]
    state: ProgressState
    report: ReportFn
    min_loss_scale: float
    growth_interval: int
    step_idx: list[int] = field(default_factory=list)
    pending: set[int] = field(default_factory=set)
    step_targets: int = 0
    step_loss_sum: float = 0.0
    accepted_targets: int = 0
    overflow_retries: int = 0
    finished: bool = False
    idle_passes: int = 0  # consecutive passes with pending rows but no row planned

    def start_step(self) -> None:
        st = self.state
        self.step_idx = st.plan.step_indices(st.cursor)
        self.pending = set(range(len(self.step_idx)))
        self.step_targets = sum(self.encoded[i].n_targets for i in self.step_idx)
        if self.step_targets <= 0:
            raise ValueError("logical step has no supervised tokens")
        self.step_loss_sum = 0.0
        self.accepted_targets = 0

    @property
    def has_partial(self) -> bool:
        """True if some, but not all, rows of the current step were accepted."""
        return 0 < len(self.pending) < len(self.step_idx) or self.accepted_targets > 0

    def candidate(self) -> Candidate:
        rows = tuple(PendingRow(p, self.encoded[self.step_idx[p]].length) for p in sorted(self.pending))
        return Candidate(self.key, rows if not self.finished else ())

    def rows_for(self, positions: Iterable[int]) -> tuple[EncodedExample, ...]:
        return tuple(self.encoded[self.step_idx[p]] for p in positions)

    def remaining_tokens(self) -> int:
        """Unpadded tokens still to train (current step's pending rows + future steps)."""
        st = self.state
        if self.finished:
            return 0
        per_epoch = sum(e.length for e in self.encoded)
        pending_now = sum(self.encoded[self.step_idx[p]].length for p in self.pending)
        steps_after = st.plan.total_steps - st.cursor.done_steps - 1
        return pending_now + int(per_epoch * steps_after / max(1, st.plan.steps_per_epoch))


# ----------------------------------------------------------------- reports and stats
@dataclass
class PassReport:
    finished: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    committed: list[str] = field(default_factory=list)
    overflowed: list[str] = field(default_factory=list)
    plans: list[BatchPlan] = field(default_factory=list)  # successful physical passes
    oom_retries: int = 0
    fallback: bool = False
    seconds: float = 0.0

    @property
    def real_tokens(self) -> int:
        return sum(p.real_tokens for p in self.plans)

    @property
    def padded_tokens(self) -> int:
        return sum(p.padded_tokens for p in self.plans)


@dataclass
class CoreStats:
    forward_passes: int = 0  # physical passes started on the backend
    backward_passes: int = 0  # physical passes that completed forward and backward
    multi_job_passes: int = 0  # completed passes with rows of >= 2 jobs
    segments: int = 0  # sum over completed passes of jobs per pass
    max_jobs_per_pass: int = 0
    rows: int = 0
    real_tokens: int = 0
    padded_tokens: int = 0
    supervised_tokens: int = 0  # accepted supervised tokens
    logical_steps: int = 0
    overflow_events: int = 0
    replayed_passes: int = 0
    oom_events: int = 0
    error_events: int = 0
    fallback_events: int = 0
    commit_failures: int = 0
    jobs_failed: int = 0
    jobs_finished: int = 0
    pass_seconds: float = 0.0
    # Phase 5 adaptive sharing and fairness
    share_rejected_rows: int = 0  # rows that fit the budget but were left out (sharing would not pay)
    starvation_promotions: int = 0  # passes led by a job promoted for having been idle too long

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        done = max(1, self.backward_passes)
        d["mean_jobs_per_pass"] = round(self.segments / done, 4)
        d["mean_rows_per_pass"] = round(self.rows / done, 4)
        d["padding_ratio"] = round(1.0 - self.real_tokens / self.padded_tokens, 4) if self.padded_tokens else 0.0
        d["padding_amplification"] = round(self.padded_tokens / self.real_tokens, 4) if self.real_tokens else 0.0
        d["single_job_passes"] = self.backward_passes - self.multi_job_passes
        d["pass_seconds"] = round(self.pass_seconds, 4)
        return d


# ----------------------------------------------------------------- the orchestrator
@dataclass(frozen=True)
class CoreConfig:
    token_budget: int = 2048
    min_retry_budget: int = 256
    max_oom_retries: int = 4
    oom_cooldown_passes: int = 50
    overflow_policy: str = "isolate"  # or "replay"
    single_job_fallback: bool = True
    # Phase 5: "greedy" (Phase 3 planner) or "adaptive" (shared_plan.SharePolicy).
    share_policy: str = "greedy"
    max_leader_slowdown: float = 0.5
    overhead_tokens: float = 1024.0  # prior for the fixed per-pass cost (padded tokens)
    cost_learning: bool = True  # re-estimate overhead_tokens from measured pass times
    starvation_passes: int = 0  # 0 = off; else a job idle this many passes leads the next one

    def __post_init__(self) -> None:
        if self.overflow_policy not in ("isolate", "replay"):
            raise ValueError("overflow_policy must be 'isolate' or 'replay'")
        if self.share_policy not in ("greedy", "adaptive"):
            raise ValueError("share_policy must be 'greedy' or 'adaptive'")
        if self.max_leader_slowdown < 0 or self.overhead_tokens < 0 or self.starvation_passes < 0:
            raise ValueError("share parameters must be >= 0")
        if self.token_budget < 1 or not 1 <= self.min_retry_budget <= self.token_budget:
            raise ValueError("invalid token budgets")
        if self.max_oom_retries < 0 or self.oom_cooldown_passes < 0:
            raise ValueError("retry limits must be >= 0")


class SharedTrainerCore:
    def __init__(
        self,
        backend: SharedBackend,
        config: CoreConfig = CoreConfig(),
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.backend = backend
        self.cfg = config
        self._clock = clock
        self._jobs: dict[str, JobProgress] = {}
        self._reduced_budget: Optional[int] = None
        self._cooldown = 0
        self.stats = CoreStats()
        self.cost = PassCostModel(config.overhead_tokens)

    # ------------------------------------------------------------ pool management
    def add_job(
        self,
        key: str,
        encoded: list[EncodedExample],
        state: ProgressState,
        report: ReportFn,
        *,
        min_loss_scale: float = 1.0,
        growth_interval: int = 2000,
    ) -> None:
        if key in self._jobs:
            raise ValueError("job already active")
        if state.plan.n != len(encoded):
            raise ValueError("plan does not match the encoded examples")
        if state.plan.is_finished(state.cursor):
            raise ValueError("job has no remaining steps")
        job = JobProgress(key, encoded, state, report, min_loss_scale, growth_interval)
        job.start_step()
        self._jobs[key] = job

    def keys(self) -> list[str]:
        return list(self._jobs)

    def __contains__(self, key: str) -> bool:
        return key in self._jobs

    def __len__(self) -> int:
        return len(self._jobs)

    def job(self, key: str) -> JobProgress:
        return self._jobs[key]

    def can_suspend(self, key: str) -> bool:
        job = self._jobs.get(key)
        return job is not None and not job.finished and not job.has_partial

    def detach(self, key: str) -> ProgressState:
        """Remove a job at a committed step boundary, returning its progress (for suspension)."""
        if not self.can_suspend(key):
            raise RuntimeError("job can only be detached at a committed step boundary")
        return self._jobs.pop(key).state

    def remove(self, key: str) -> None:
        """Forget a job and release its backend slot (finished, failed or abandoned)."""
        self._jobs.pop(key, None)
        self.backend.release(key)

    def effective_budget(self) -> int:
        return self._reduced_budget if self._reduced_budget is not None else self.cfg.token_budget

    # ------------------------------------------------------------ one physical pass
    def run_pass(self, order: Sequence[str] = (), commit: bool = True) -> PassReport:
        """Run one physical pass (plus bounded retries) and commit completed steps.

        ``commit=False`` is for diagnostics only: completed steps stay accumulated
        (uncommitted), so their gradients can be inspected before the optimizer step.
        """
        report = PassReport()
        t0 = self._clock()
        keys = [k for k in dict.fromkeys(order) if k in self._jobs]
        keys += [k for k in self._jobs if k not in keys]
        if self.cfg.starvation_passes > 0:  # fairness: a job left out too long leads this pass
            starved = [k for k in keys if self._jobs[k].idle_passes >= self.cfg.starvation_passes]
            if starved:
                starved.sort(key=lambda k: -self._jobs[k].idle_passes)
                if self._live(keys)[:1] != starved[:1]:
                    self.stats.starvation_promotions += 1
                keys = starved + [k for k in keys if k not in starved]
        if self._cooldown > 0:
            self._cooldown -= 1
            if self._cooldown == 0:
                self._reduced_budget = None
        self._attempt(keys, self.effective_budget(), report, allow_fallback=True)
        planned = {k for plan in report.plans for k in plan.keys}
        for k in keys:
            job = self._jobs.get(k)
            if job is not None and not job.finished:
                job.idle_passes = 0 if k in planned or not job.pending else job.idle_passes + 1
        if commit:
            self._commit_ready(report)
        report.seconds = self._clock() - t0
        self.stats.pass_seconds += report.seconds
        return report

    def _live(self, keys: Sequence[str]) -> list[str]:
        return [k for k in keys if k in self._jobs and not self._jobs[k].finished]

    def _pass_input(self, plan: BatchPlan) -> PassInput:
        segs = []
        for seg in plan.segments:
            job = self._jobs[seg.key]
            segs.append(SegmentInput(seg.key, job.rows_for(seg.positions), job.state.loss_scale, job.step_targets))
        return PassInput(tuple(segs), plan.width)

    def _attempt(self, keys: Sequence[str], budget: int, report: PassReport, allow_fallback: bool) -> None:
        oom = 0
        while True:
            live = self._live(keys)
            plan = plan_batch([self._jobs[k].candidate() for k in live], budget, share=self.share_policy())
            if plan is None:
                return
            self.stats.forward_passes += 1
            failure: Optional[str] = None
            try:
                t0 = self._clock()
                outcomes = self.backend.run_pass(self._pass_input(plan))
                self._check_outcomes(plan, outcomes)
                if self.cfg.cost_learning:
                    self.cost.observe(plan.padded_tokens, self._clock() - t0)
            except PassOutOfMemory:
                failure = "oom"
            except Exception as exc:  # unexpected: nothing from this pass may be kept
                # No exc_info: a retained traceback would keep the failed pass's tensors alive.
                log.warning("shared pass failed (%s); aborting it", type(exc).__name__)
                failure = type(exc).__name__
            # Recovery runs outside the except blocks, so the failed pass's traceback
            # (and every tensor its frames reference) is already released.
            if failure == "oom":
                self.backend.abort_pass()
                self.stats.oom_events += 1
                report.oom_retries += 1
                oom += 1
                if plan.rows == 1:
                    self._fail(plan.segments[0].key, "OutOfMemoryError", report)
                    return
                if oom > self.cfg.max_oom_retries:
                    budget = 1  # last resort: a single row (planner forces one)
                else:
                    budget = max(self.cfg.min_retry_budget, min(budget, plan.padded_tokens) // 2)
                    if budget >= plan.padded_tokens:
                        budget = 1
                self._reduced_budget = max(self.cfg.min_retry_budget, min(budget, self.cfg.token_budget))
                self._cooldown = self.cfg.oom_cooldown_passes
                continue
            if failure is not None:
                self.backend.abort_pass()
                self.stats.error_events += 1
                if allow_fallback and self.cfg.single_job_fallback and len(plan.segments) > 1:
                    self.stats.fallback_events += 1
                    report.fallback = True
                    for seg in plan.segments:
                        self._attempt([seg.key], budget, report, allow_fallback=False)
                    return
                for seg in plan.segments:
                    self._fail(seg.key, failure, report)
                return
            self._apply(plan, outcomes, report)
            return

    def share_policy(self) -> Optional[SharePolicy]:
        if self.cfg.share_policy != "adaptive":
            return None
        overhead = self.cost.overhead_tokens() if self.cfg.cost_learning else self.cfg.overhead_tokens
        return SharePolicy(overhead, self.cfg.max_leader_slowdown)

    def share_stats(self) -> dict:
        pol = self.share_policy()
        return {"share_policy": self.cfg.share_policy,
                "overhead_tokens_estimate": round(pol.overhead_tokens, 1) if pol is not None else None,
                "cost_samples": self.cost.samples}

    def _check_outcomes(self, plan: BatchPlan, outcomes: dict[str, SegmentOutcome]) -> None:
        if set(outcomes) != set(plan.keys):
            raise RuntimeError("backend returned outcomes for a different set of jobs")
        for seg in plan.segments:
            expected = sum(r.n_targets for r in self._jobs[seg.key].rows_for(seg.positions))
            if outcomes[seg.key].targets != expected:
                raise RuntimeError("backend counted a different number of supervised tokens")

    def _apply(self, plan: BatchPlan, outcomes: dict[str, SegmentOutcome], report: PassReport) -> None:
        s = self.stats
        s.backward_passes += 1
        s.segments += len(plan.segments)
        s.max_jobs_per_pass = max(s.max_jobs_per_pass, len(plan.segments))
        s.multi_job_passes += len(plan.segments) > 1
        s.rows += plan.rows
        s.real_tokens += plan.real_tokens
        s.padded_tokens += plan.padded_tokens
        s.share_rejected_rows += plan.share_rejected_rows
        report.plans.append(plan)

        bad_loss = [g.key for g in plan.segments if not math.isfinite(outcomes[g.key].loss_sum)]
        overflow = [g.key for g in plan.segments if g.key not in bad_loss and not outcomes[g.key].grad_finite]
        replay = self.cfg.overflow_policy == "replay" and (bad_loss or overflow)
        if replay:
            s.replayed_passes += 1
        for seg in plan.segments:
            key, out = seg.key, outcomes[seg.key]
            job = self._jobs[key]
            if key in bad_loss:
                self.backend.discard(key)
                self._fail(key, NonFiniteLossError.__name__, report)
            elif key in overflow:
                self.backend.discard(key)
                self._overflow(job, report)
            elif replay:
                self.backend.discard(key)  # rows stay pending; recomputed next pass
            else:
                self.backend.accept(key)
                job.pending.difference_update(seg.positions)
                job.step_loss_sum += out.loss_sum
                job.accepted_targets += out.targets
                s.supervised_tokens += out.targets

    def _overflow(self, job: JobProgress, report: PassReport) -> None:
        self.stats.overflow_events += 1
        report.overflowed.append(job.key)
        job.overflow_retries += 1
        st = job.state
        st.good_steps = 0
        st.loss_scale *= 0.5
        if st.loss_scale < job.min_loss_scale:
            self._fail(job.key, GradientOverflowError.__name__, report)

    def _commit_ready(self, report: PassReport) -> None:
        ready = [k for k, j in self._jobs.items() if not j.finished and not j.pending]
        if not ready:
            return
        for k in list(ready):
            job = self._jobs[k]
            if job.accepted_targets != job.step_targets:  # accounting invariant
                self._fail(k, "AccountingError", report)
                ready.remove(k)
        if not ready:
            return
        try:
            results = self.backend.commit(ready)
        except Exception as exc:  # cannot tell which optimizer states changed: fail them all
            self.stats.commit_failures += len(ready)
            for k in ready:
                self._fail(k, type(exc).__name__, report)
            return
        for k in ready:
            res = results.get(k, CommitOutcome(False, error="MissingCommitResult"))
            if not res.ok:
                self.stats.commit_failures += 1
                self._fail(k, res.error or "CommitError", report)
                continue
            job = self._jobs[k]
            st = job.state
            st.cursor = st.plan.advance(st.cursor)
            st.good_steps += 1
            if st.good_steps % job.growth_interval == 0:
                st.loss_scale *= 2.0
            loss = job.step_loss_sum / job.step_targets
            st.last_loss = loss
            self.stats.logical_steps += 1
            report.committed.append(k)
            try:
                job.report(st.cursor.done_steps, loss)
            except Exception as exc:
                self._fail(k, type(exc).__name__, report)
                continue
            if st.plan.is_finished(st.cursor):
                job.finished = True
                job.pending = set()
                self.stats.jobs_finished += 1
                report.finished.append(k)
            else:
                job.start_step()

    def _fail(self, key: str, reason: str, report: PassReport) -> None:
        if key not in self._jobs:
            return
        self.stats.jobs_failed += 1
        report.failed.append((key, reason))
        self.remove(key)
