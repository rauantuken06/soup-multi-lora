"""TEST-ONLY numeric fake of the shared-engine backend (pure Python, exact arithmetic).

The fake mirrors the torch backend's contract (``src.engine.shared_core.SharedBackend``)
with exact rational arithmetic, so CPU tests can demand *exact* equality between
what the orchestrator commits and a direct per-job reference computation:

* each job owns a parameter vector ``theta`` (Fractions);
* a row's gradient of its *summed* token loss is ``g(row, theta)``; a segment's
  staged contribution is ``scale * sum_rows g / N_step`` and is unscaled
  (divided by ``scale``) before it may be accepted, exactly like the GPU backend;
* commit applies ``theta -= lr * grad`` for the accumulated step gradient.

Faults are injectable per pass (overflow, non-finite loss, OOM, unexpected
errors, commit failures), and every accepted row is recorded, so duplicated or
dropped rows are detectable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Optional, Sequence

from src.engine.batching import StepPlan
from src.engine.formatting import IGNORE_INDEX, EncodedExample
from src.engine.shared_core import CommitOutcome, PassInput, PassOutOfMemory, SegmentOutcome

DIM = 3
LR = Fraction(1, 64)


def token_weights(row: EncodedExample) -> list[int]:
    """Per supervised (shifted) token weight; the fake 'loss' of each token."""
    out = []
    for tok, lab in zip(row.input_ids[1:], row.labels[1:]):
        if lab != IGNORE_INDEX:
            out.append(tok % 5 + 1)
    return out


def row_grad(row: EncodedExample, theta: Sequence[Fraction]) -> list[Fraction]:
    w = sum(token_weights(row))
    return [Fraction(w) * (theta[d] + d + 1) for d in range(DIM)]


def row_loss(row: EncodedExample) -> Fraction:
    return Fraction(sum(token_weights(row)), 10)


def initial_theta(seed: int) -> list[Fraction]:
    return [Fraction((seed * 7 + d * 3) % 11, 13) for d in range(DIM)]


def reference_trajectory(encoded: list[EncodedExample], batch_size: int, epochs: int, seed: int):
    """Exact solo training: (final theta, per-step losses, per-step grads)."""
    theta = initial_theta(seed)
    plan = StepPlan(len(encoded), batch_size, epochs, seed)
    losses, grads = [], []
    for _, idx in plan.remaining(plan_cursor()):
        n = sum(encoded[i].n_targets for i in idx)
        g = [Fraction(0)] * DIM
        loss = Fraction(0)
        for i in idx:
            rg = row_grad(encoded[i], theta)
            g = [a + b / n for a, b in zip(g, rg)]
            loss += row_loss(encoded[i])
        theta = [t - LR * x for t, x in zip(theta, g)]
        losses.append(float(loss / n))
        grads.append(g)
    return theta, losses, grads


def plan_cursor():
    from src.engine.batching import TrainCursor

    return TrainCursor()


@dataclass
class Slot:
    theta: list[Fraction]
    acc: Optional[list[Fraction]] = None
    acc_rows: list[tuple[int, ...]] = field(default_factory=list)
    staged: Optional[list[Fraction]] = None
    staged_rows: list[tuple[int, ...]] = field(default_factory=list)
    commits: list[list[Fraction]] = field(default_factory=list)  # committed step gradients
    committed_rows: list[list[tuple[int, ...]]] = field(default_factory=list)


Fault = Callable[[int, str, PassInput], bool]  # (pass_no, key, batch) -> inject?


class FakeSharedBackend:
    """Implements ``SharedBackend``; see module docstring."""

    def __init__(self) -> None:
        self.slots: dict[str, Slot] = {}
        self.pass_no = 0
        self.passes: list[PassInput] = []
        self.aborts = 0
        self.released: list[str] = []
        # fault injection
        self.overflow: Optional[Fault] = None
        self.nan_loss: Optional[Fault] = None
        self.oom: Optional[Callable[[int, PassInput], bool]] = None
        self.error: Optional[Callable[[int, PassInput], bool]] = None
        self.commit_error: set[str] = set()
        self.commit_raises = False
        self.miscount_targets: set[str] = set()

    # slots -------------------------------------------------------------
    def create(self, key: str, seed: int) -> None:
        if key in self.slots:
            raise ValueError("slot exists")
        self.slots[key] = Slot(initial_theta(seed))

    def release(self, key: str) -> None:
        self.slots.pop(key, None)
        self.released.append(key)

    # contract ----------------------------------------------------------
    def run_pass(self, batch: PassInput) -> dict[str, SegmentOutcome]:
        self.pass_no += 1
        self.passes.append(batch)
        if any(s.staged is not None for s in self.slots.values()):
            raise AssertionError("staged state leaked from a previous pass")
        if self.oom is not None and self.oom(self.pass_no, batch):
            # Partially staged state before the failure: the core must abort it.
            first = batch.segments[0]
            self.slots[first.key].staged = [Fraction(999)] * DIM
            raise PassOutOfMemory("injected OOM")
        if self.error is not None and self.error(self.pass_no, batch):
            self.slots[batch.segments[0].key].staged = [Fraction(-1)] * DIM
            raise RuntimeError("injected backend error")
        out = {}
        for seg in batch.segments:
            slot = self.slots[seg.key]
            n = seg.step_targets
            scaled = [Fraction(0)] * DIM
            for row in seg.rows:
                scaled = [a + Fraction(seg.loss_scale) * b / n for a, b in zip(scaled, row_grad(row, slot.theta))]
            finite = not (self.overflow and self.overflow(self.pass_no, seg.key, batch))
            slot.staged = [x / Fraction(seg.loss_scale) for x in scaled]  # unscale (exact)
            slot.staged_rows = [r.input_ids for r in seg.rows]
            loss = float(sum((row_loss(r) for r in seg.rows), Fraction(0)))
            if self.nan_loss and self.nan_loss(self.pass_no, seg.key, batch):
                loss = float("nan")
            targets = sum(r.n_targets for r in seg.rows) + (1 if seg.key in self.miscount_targets else 0)
            out[seg.key] = SegmentOutcome(loss_sum=loss, targets=targets, grad_finite=finite)
        return out

    def accept(self, key: str) -> None:
        slot = self.slots[key]
        assert slot.staged is not None, "accept without a staged contribution"
        slot.acc = slot.staged if slot.acc is None else [a + b for a, b in zip(slot.acc, slot.staged)]
        slot.acc_rows.extend(slot.staged_rows)
        slot.staged, slot.staged_rows = None, []

    def discard(self, key: str) -> None:
        slot = self.slots[key]
        slot.staged, slot.staged_rows = None, []

    def abort_pass(self) -> None:
        self.aborts += 1
        for slot in self.slots.values():
            slot.staged, slot.staged_rows = None, []

    def commit(self, keys: Sequence[str]) -> dict[str, CommitOutcome]:
        if self.commit_raises:
            raise RuntimeError("injected commit crash")
        res = {}
        for k in keys:
            slot = self.slots[k]
            assert slot.acc is not None and slot.staged is None
            if k in self.commit_error:
                slot.theta = [Fraction(12345)] * DIM  # partially applied update
                res[k] = CommitOutcome(False, error="OutOfMemoryError")
                continue
            slot.theta = [t - LR * g for t, g in zip(slot.theta, slot.acc)]
            slot.commits.append(slot.acc)
            slot.committed_rows.append(sorted(slot.acc_rows))
            norm = sum(float(g) ** 2 for g in slot.acc) ** 0.5
            slot.acc, slot.acc_rows = None, []
            res[k] = CommitOutcome(True, grad_norm=norm)
        return res


def encoded_rows(n: int, *, start_id: int = 1, lengths: Optional[Sequence[int]] = None,
                 prompt: int = 3) -> list[EncodedExample]:
    """Unique rows: the first token is a unique id; ``prompt`` leading labels are ignored."""
    out = []
    for i in range(n):
        length = lengths[i % len(lengths)] if lengths else 6 + (i * 7) % 23
        uid = start_id + i
        ids = (uid,) + tuple((uid * 31 + t * 17) % 97 + 1 for t in range(1, length))
        p = min(prompt, length - 2)
        labels = (IGNORE_INDEX,) * p + ids[p:]
        out.append(EncodedExample(ids, labels))
    return out


# --------------------------------------------------------------------------- engine-level fakes
import threading  # noqa: E402
from pathlib import Path  # noqa: E402

from src.core.jobs import Job  # noqa: E402
from src.engine.formatting import FormattingError  # noqa: E402
from src.engine.interfaces import EngineUnavailable, TrainingEngine, TrainOutcome  # noqa: E402
from src.engine.memory import MemoryModel  # noqa: E402
from src.engine.shared_core import CoreConfig  # noqa: E402
from src.engine.shared_session import SharedSession  # noqa: E402


class FakeEncoder:
    """Deterministic stand-in for SoupEncoder: tokens derived from the text."""

    def encode_all(self, examples, max_len):
        out = []
        for i, ex in enumerate(examples):
            if ex.output == "FAIL_ENCODE":
                raise FormattingError(f"example {i}: injected")
            text = f"{ex.instruction}|{ex.input}|{ex.output}"
            length = min(max_len, 6 + len(text) % 50)
            ids = tuple((sum(map(ord, text)) * 31 + t * 7 + i) % 997 + 1 for t in range(length))
            stable = sum((k + 1) * ord(c) for k, c in enumerate(text))
            ids = (stable % 10_000 + 1000 + 10_000 * i,) + ids[1:]  # unique first token per row
            labels = (IGNORE_INDEX,) * 3 + ids[3:]
            out.append(EncodedExample(ids, labels))
        return out


class FakeSlotManager:
    def __init__(self, engine: "FakeSharedEngine", device: str) -> None:
        self.engine = engine
        self.device = device
        self.backend = FakeSharedBackend()
        inner = self.backend.run_pass

        def run_pass(batch):
            engine.on_pass(device, batch)
            return inner(batch)

        self.backend.run_pass = run_pass  # type: ignore[method-assign]

    def create(self, key: str, job: Job) -> None:
        self.backend.create(key, job.train.seed)

    def export(self, key: str, job: Job, out_dir: Path) -> None:
        from tests.fakes import write_fake_adapter

        slot = self.backend.slots[key]
        with self.engine.lock:
            self.engine.final_theta[key] = list(slot.theta)
            self.engine.commit_counts[key] = len(slot.commits)
            self.engine.export_devices.setdefault(key, []).append(self.device)
        write_fake_adapter(out_dir, job)

    def suspend(self, key: str):
        return self.backend.slots.pop(key)

    def resume(self, key: str, handle) -> None:
        if key in self.backend.slots:
            raise ValueError("slot exists")
        self.backend.slots[key] = handle


class FakeSharedEngine(TrainingEngine):
    """TEST-ONLY shared engine: real SharedSession/SharedTrainerCore over the numeric fake backend."""

    name = "test-fake-shared"
    supports_sessions = True

    def __init__(self, *, core: CoreConfig = CoreConfig(), memory: Optional[MemoryModel] = None,
                 pass_delay: float = 0.0, gate: Optional[threading.Event] = None,
                 configure: Optional[Callable[[str, FakeSharedBackend], None]] = None) -> None:
        self.core_cfg = core
        self.memory = memory
        self.pass_delay = pass_delay
        self.gate = gate
        self.configure = configure
        self.lock = threading.Lock()
        self.sessions: dict[str, SharedSession] = {}
        self.final_theta: dict[str, list] = {}
        self.commit_counts: dict[str, int] = {}
        self.export_devices: dict[str, list[str]] = {}
        self.pass_log: list[tuple[str, tuple[str, ...]]] = []
        self._suspended: dict[str, object] = {}
        self.closed_sessions: list[str] = []

    def is_ready(self) -> bool:
        return True

    def train(self, job, ctx) -> TrainOutcome:
        raise EngineUnavailable("the shared fake only trains through sessions")

    def on_pass(self, device: str, batch) -> None:
        if self.gate is not None and not self.gate.wait(timeout=10):
            raise TimeoutError("test gate never opened")
        with self.lock:
            self.pass_log.append((device, tuple(s.key for s in batch.segments)))
        if self.pass_delay:
            import time

            time.sleep(self.pass_delay)

    def open_session(self, device: str) -> SharedSession:
        with self.lock:
            if device not in self.sessions:
                slots = FakeSlotManager(self, device)
                if self.configure is not None:
                    self.configure(device, slots.backend)
                self.sessions[device] = SharedSession(device, slots, FakeEncoder(), self.core_cfg, self.memory)
            return self.sessions[device]

    def close_session(self, device: str) -> None:
        with self.lock:
            session = self.sessions.pop(device, None)
            self.closed_sessions.append(device)
        if session is not None:
            session.close()

    def put_suspended(self, job_id: str, state) -> None:
        with self.lock:
            self._suspended[job_id] = state

    def take_suspended(self, job_id: str):
        with self.lock:
            return self._suspended.pop(job_id, None)

    def drop_suspended(self, job_id: str) -> None:
        with self.lock:
            self._suspended.pop(job_id, None)

    def suspended_jobs(self) -> int:
        with self.lock:
            return len(self._suspended)

    def stats(self) -> dict:
        with self.lock:
            sessions = dict(self.sessions)
        return {"shared": {d: s.stats() for d, s in sessions.items()}}
