"""One GPU's persistent runtime: frozen base model, tokenizer, trainer, export.

Each worker thread owns exactly one runtime, and each runtime uses exactly one
explicit device. Nothing here touches global RNG state; see ``lora.py``.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional

import torch

from src.core.config import Settings
from src.core.jobs import Example, Job
from src.engine.formatting import SoupEncoder
from src.engine.interfaces import ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME, TrainContext, TrainOutcome
from src.engine.lora import LoraAdapter, LoraHost, find_target_modules
from src.engine.peft_format import adapter_config
from src.engine.trainer import JobTrainState, OptimConfig, Trainer, new_state

log = logging.getLogger(__name__)

_WARMUP_EXAMPLES = (
    Example("Name a primary color.", "", "Red."),
    Example("Add the numbers.", "2 and 3", "2 + 3 = 5."),
)


def model_source(settings: Settings) -> str:
    return settings.model_path or settings.model_id


class TorchDeviceRuntime:
    def __init__(self, device: str, settings: Settings) -> None:
        self.device_name = device
        self.device = torch.device(device)
        self.settings = settings
        self.host: Optional[LoraHost] = None
        self.encoder: Optional[SoupEncoder] = None
        self.trainer: Optional[Trainer] = None
        self._lock = threading.Lock()  # one job at a time per device
        self._stats = {"jobs_trained": 0, "jobs_paused": 0, "overflow_retries": 0, "last_job_peak_bytes": 0}
        self.base_fingerprint_at_load: Optional[float] = None

    # ----------------------------------------------------------------- startup
    def load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.device.type != "cuda":
            raise RuntimeError(f"{self.device_name} is not a CUDA device")
        torch.cuda.set_device(self.device)  # per-thread current device
        src = model_source(self.settings)
        local_only = bool(self.settings.model_path)
        # One tokenizer per device: fast tokenizers are not safe to share across threads.
        tok = AutoTokenizer.from_pretrained(src, local_files_only=local_only)
        model = AutoModelForCausalLM.from_pretrained(
            src,
            dtype=torch.float16,
            attn_implementation=self.settings.attn_implementation,
            local_files_only=local_only,
        )
        model.to(self.device)  # explicit placement; never device_map="auto"
        model.requires_grad_(False)
        model.config.use_cache = False
        model.eval()
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.host = LoraHost(model)
        self.encoder = SoupEncoder(tok)
        self.trainer = Trainer(self.host, self.device, pad_id, self.settings.micro_token_budget)
        self.base_fingerprint_at_load = self.base_fingerprint()
        log.info("loaded %s on %s", src, self.device_name)

    def warmup(self) -> None:
        """Run real optimizer steps on a throwaway adapter before readiness."""
        assert self.host is not None and self.trainer is not None and self.encoder is not None
        encoded = self.encoder.encode_all(list(_WARMUP_EXAMPLES), 128)
        adapter = LoraAdapter(find_target_modules(self.host.model, ["q_proj", "v_proj"]), 4, 8, 0, self.device)
        st = new_state(adapter, encoded, batch_size=2, epochs=2, seed=0, cfg=self._optim(1e-4))
        self.trainer.run(st, self._optim(1e-4), lambda *_: None, lambda: False, allow_yield=False)
        if not self.host.is_clean:
            raise RuntimeError("adapter still attached after warmup")
        del st, adapter
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    # ------------------------------------------------------------------ helpers
    def _optim(self, lr: float) -> OptimConfig:
        s = self.settings
        return OptimConfig(
            lr=lr,
            init_loss_scale=s.init_loss_scale,
            min_loss_scale=s.min_loss_scale,
            growth_interval=s.loss_scale_growth_interval,
        )

    @torch.no_grad()
    def base_fingerprint(self) -> float:
        """Order-sensitive checksum of all base weights (detects any mutation)."""
        assert self.host is not None
        acc = torch.zeros((), dtype=torch.float64, device=self.device)
        for i, p in enumerate(self.host.model.parameters()):
            acc += p.double().sum() * (i + 1)
        return float(acc.item())

    def stats(self) -> dict:
        out = dict(self._stats)
        if self.device.type == "cuda" and torch.cuda.is_available():
            out["allocated_bytes"] = int(torch.cuda.memory_allocated(self.device))
            out["max_allocated_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
        return out

    # ----------------------------------------------------------------- training
    def new_job_state(self, job: Job) -> JobTrainState:
        assert self.host is not None and self.encoder is not None
        encoded = self.encoder.encode_all(job.examples, job.train.max_len)
        modules = find_target_modules(self.host.model, job.lora.targets)
        adapter = LoraAdapter(modules, job.lora.r, job.lora.alpha, job.train.seed, self.device)
        return new_state(adapter, encoded, job.train.batch_size, job.train.epochs, job.train.seed, self._optim(job.train.lr))

    def train(self, job: Job, ctx: TrainContext, resume: Optional[JobTrainState]) -> tuple[TrainOutcome, Optional[JobTrainState]]:
        assert self.trainer is not None and self.host is not None
        with self._lock, torch.cuda.device(self.device):
            torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            if resume is None:
                st = self.new_job_state(job)
            else:
                st = resume
                st.move_to(self.device)
            if st.plan.total_steps != job.total_steps:
                raise RuntimeError("step plan disagrees with the job's total_steps")
            try:
                paused = self.trainer.run(
                    st, self._optim(job.train.lr), ctx.report_step, ctx.should_yield,
                    allow_yield=self.settings.engine_preemption,
                )
            finally:
                self._stats["overflow_retries"] += st.overflow_retries
                st.overflow_retries = 0
                self._stats["last_job_peak_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
            if paused:
                st.move_to("cpu")  # free GPU memory while queued; state kept exactly
                self._stats["jobs_paused"] += 1
                return TrainOutcome(paused=True), st
            self.export(job, st, ctx.output_dir)
            self._stats["jobs_trained"] += 1
            log.info("job trained on %s in %.2fs", self.device_name, time.perf_counter() - t0)
            return TrainOutcome(), None

    def export(self, job: Job, st: JobTrainState, out_dir: Path) -> None:
        from safetensors.torch import save_file

        tensors = st.adapter.peft_state_dict()
        save_file(tensors, str(out_dir / ADAPTER_WEIGHTS_NAME), metadata={"format": "pt"})
        cfg = adapter_config(job.lora.r, job.lora.alpha, job.lora.targets, self.settings.model_id)
        (out_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg, indent=2))
