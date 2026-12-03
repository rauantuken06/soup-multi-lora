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


def write_minimal_safetensors(path: Path) -> None:
    """A valid safetensors file with one tiny F32 tensor, built by hand."""
    data = struct.pack("<4f", 0.0, 0.0, 0.0, 0.0)
    header = {"fake.lora_A.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, len(data)]}}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)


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
    write_minimal_safetensors(out_dir / ADAPTER_WEIGHTS_NAME)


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
