"""TEST-ONLY fake training engine.

This module lives under ``tests/`` on purpose and must never be imported by
``src``. It performs no training: it reports synthetic steps and writes
structurally valid (but meaningless) adapter files so the API, worker and
packaging paths can be exercised on CPU.
"""

from __future__ import annotations

import json
import struct
import threading
from pathlib import Path
from typing import Optional

from src.core.jobs import Job
from src.engine.interfaces import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    TrainContext,
    TrainingEngine,
    TrainOutcome,
)


def safetensors_bytes(tensors: dict[str, list[int]], metadata: Optional[dict] = None) -> bytes:
    """A valid safetensors blob of zero-filled F32 tensors (name -> shape), built by hand."""
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for name, shape in tensors.items():
        n = 4
        for d in shape:
            n *= d
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    return struct.pack("<Q", len(raw)) + raw + bytes(offset)


def write_minimal_safetensors(path: Path, r: int = 8, fan: int = 2) -> None:
    """A structurally complete LoRA safetensors file: one lora_A (r, fan) / lora_B (fan, r) pair."""
    path.write_bytes(safetensors_bytes(
        {"base_model.model.fake.lora_A.weight": [r, fan], "base_model.model.fake.lora_B.weight": [fan, r]},
        metadata={"format": "pt"},
    ))


def write_fake_adapter(out_dir: Path, job: Job) -> None:
    cfg = {
        "peft_type": "LORA",
        "r": job.lora.r,
        "lora_alpha": job.lora.alpha,
        "target_modules": list(job.lora.targets),
        "lora_dropout": 0.0,
        "_test_only_fake": True,
    }
    (out_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg))
    write_minimal_safetensors(out_dir / ADAPTER_WEIGHTS_NAME, r=job.lora.r)


class FakeRuntime:
    """TEST-ONLY stand-in for ``TorchDeviceRuntime`` (no torch, no GPU).

    State is a plain dict so tests can see which device trained what and
    whether a resumed job received its own earlier state.
    """

    def __init__(self, device: str, *, fail_load: bool = False, pause_every: int = 0, fail_train: bool = False):
        self.device = device
        self.fail_load = fail_load
        self.pause_every = pause_every
        self.fail_train = fail_train
        self.loaded = self.warmed = False
        self.calls: list[tuple[str, Optional[dict]]] = []

    def load(self) -> None:
        if self.fail_load:
            raise RuntimeError(f"cannot load model on {self.device}")
        self.loaded = True

    def warmup(self) -> None:
        self.warmed = True

    def train(self, job: Job, ctx: TrainContext, resume):
        assert ctx.device == self.device, "runtime used for the wrong device"
        self.calls.append((job.id, resume))
        if self.fail_train:
            raise RuntimeError("fake training failure")
        state = resume if resume is not None else {"job": job.id, "devices": [], "steps": 0}
        assert state["job"] == job.id, "state of another job leaked in"
        state["devices"].append(self.device)
        while state["steps"] < job.total_steps:
            state["steps"] += 1
            ctx.report_step(state["steps"], 1.0 / state["steps"])
            if self.pause_every and state["steps"] % self.pause_every == 0 and state["steps"] < job.total_steps:
                return TrainOutcome(paused=True), state
        write_fake_adapter(ctx.output_dir, job)
        return TrainOutcome(), None

    def stats(self) -> dict:
        return {"jobs": len(self.calls)}


class FakeEngine(TrainingEngine):
    name = "test-fake"

    def __init__(
        self,
        *,
        ready: bool = True,
        gate: Optional[threading.Event] = None,
        fail: bool = False,
        honor_yield: bool = False,
        extra_file: bool = False,
    ) -> None:
        self._ready = ready
        self.gate = gate
        self.fail = fail
        self.honor_yield = honor_yield
        self.extra_file = extra_file
        self.trained: list[str] = []
        self._lock = threading.Lock()

    def is_ready(self) -> bool:
        return self._ready

    def train(self, job: Job, ctx: TrainContext) -> TrainOutcome:
        if self.gate is not None and not self.gate.wait(timeout=10):
            raise TimeoutError("test gate never opened")
        if self.fail:
            raise RuntimeError("fake failure")
        for step in range(job.done_steps + 1, job.total_steps + 1):
            ctx.report_step(step, 1.0 / step)
            if self.honor_yield and step < job.total_steps and ctx.should_yield():
                return TrainOutcome(paused=True)
        write_fake_adapter(ctx.output_dir, job)
        if self.extra_file:
            (ctx.output_dir / "README.md").write_text("nope")
        with self._lock:
            self.trained.append(job.id)
        return TrainOutcome()
