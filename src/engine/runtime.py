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

from src.core.config import ALLOWED_TARGET_MODULES as TARGETS
from src.core.config import Settings
from src.core.jobs import Example, Job
from src.engine.formatting import SoupEncoder
from src.engine.interfaces import ADAPTER_CONFIG_NAME, ADAPTER_WEIGHTS_NAME, TrainContext, TrainOutcome
from src.engine.lora import LoraAdapter, LoraHost, find_target_modules
from src.engine.loss import PhaseTimer
from src.engine.memory import MemoryModel
from src.engine.peft_format import adapter_config
from src.engine.shared_backend import TorchSharedBackend
from src.engine.shared_core import CoreConfig
from src.engine.shared_session import LossScaleConfig, SharedSession
from src.engine.trainer import JobTrainState, OptimConfig, Trainer, new_state

log = logging.getLogger(__name__)

_WARMUP_EXAMPLES = (
    Example("Name a primary color.", "", "Red."),
    Example("Add the numbers.", "2 and 3", "2 + 3 = 5."),
)


def model_source(settings: Settings) -> str:
    return settings.model_path or settings.model_id


def init_cuda_device(device: str) -> None:
    """Create ``device``'s CUDA context on the calling thread and check it works.

    Called once per device, one device at a time, before any model is loaded
    (``StartupPolicy.mode == "sequential"``), so contexts are never created
    concurrently from several threads.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(f"{device} is not a CUDA device")
    torch.cuda.init()
    with torch.cuda.device(dev):
        probe = torch.ones(4, device=dev)
        if float((probe * 2).sum().item()) != 8.0:
            raise RuntimeError(f"CUDA arithmetic check failed on {device}")
        del probe
        torch.cuda.synchronize(dev)


def write_peft_files(tensors: dict, cfg: dict, out_dir: Path) -> None:
    """Write exactly adapter_model.safetensors and adapter_config.json (PEFT layout)."""
    from safetensors.torch import save_file

    save_file(tensors, str(out_dir / ADAPTER_WEIGHTS_NAME), metadata={"format": "pt"})
    (out_dir / ADAPTER_CONFIG_NAME).write_text(json.dumps(cfg, indent=2))


def write_peft_adapter(adapter: LoraAdapter, job: Job, model_id: str, out_dir: Path) -> None:
    write_peft_files(adapter.peft_state_dict(), adapter_config(job.lora.r, job.lora.alpha, job.lora.targets, model_id),
                     out_dir)


def deferred_peft_export(adapter: LoraAdapter, job: Job, model_id: str):
    """CPU copy of the adapter now (on the GPU thread); the returned writer only does file I/O."""
    tensors = adapter.peft_state_dict()  # .to("cpu") copies: later GPU work cannot change them
    cfg = adapter_config(job.lora.r, job.lora.alpha, job.lora.targets, model_id)
    return lambda out_dir: write_peft_files(tensors, cfg, out_dir)


def starvation_passes(settings: Settings) -> int:
    """Pool fairness guard: on for the Phase 5 policies that can reorder a pool, off otherwise."""
    if settings.share_policy == "adaptive" or settings.batch_order == "deadline_count":
        return settings.starvation_passes
    return 0


def optim_config(settings: Settings, lr: float) -> OptimConfig:
    return OptimConfig(
        lr=lr,
        init_loss_scale=settings.init_loss_scale,
        min_loss_scale=settings.min_loss_scale,
        growth_interval=settings.loss_scale_growth_interval,
    )


class TorchSlotManager:
    """Creates fresh per-job adapter slots on one device (see ``shared_session.SlotManager``)."""

    def __init__(self, host: LoraHost, backend: TorchSharedBackend, settings: Settings) -> None:
        self.host = host
        self.backend = backend
        self.settings = settings

    def create(self, key: str, job: Job) -> None:
        # A new adapter for every job, initialized from the job's own generator.
        modules = find_target_modules(self.host.model, job.lora.targets)
        with torch.cuda.device(self.backend.device):
            adapter = LoraAdapter(modules, job.lora.r, job.lora.alpha, job.train.seed, self.backend.device)
            self.backend.add_slot(key, adapter, optim_config(self.settings, job.train.lr))

    def export(self, key: str, job: Job, out_dir: Path) -> None:
        write_peft_adapter(self.backend.slots[key].adapter, job, self.settings.model_id, out_dir)

    def prepare_export(self, key: str, job: Job):
        return deferred_peft_export(self.backend.slots[key].adapter, job, self.settings.model_id)

    def suspend(self, key: str):
        return self.backend.suspend(key)

    def resume(self, key: str, handle) -> None:
        with torch.cuda.device(self.backend.device):
            self.backend.resume(key, handle)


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
        self.pad_id: Optional[int] = None
        self.base_bytes: Optional[int] = None  # allocated after load + warmup (memory model)
        self.timer = PhaseTimer(self.device, settings.profile_timing)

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
        self.pad_id = pad_id
        self.trainer = Trainer(self.host, self.device, pad_id, self.settings.micro_token_budget,
                               answer_only=self.settings.answer_only_logits, timer=self.timer)
        self.base_fingerprint_at_load = self.base_fingerprint()
        log.info("loaded %s on %s", src, self.device_name)

    def health_check(self) -> None:
        """After warmup: no adapter left attached, base weights unchanged, device responsive."""
        if self.host is None or not self.host.is_clean:
            raise RuntimeError(f"{self.device_name}: base model missing or an adapter is still attached")
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
        if self.base_fingerprint() != self.base_fingerprint_at_load:
            raise RuntimeError(f"{self.device_name}: base weights changed during warmup")

    def close(self) -> None:
        """Drop the model and cached memory of this device (failed startup attempt or shutdown)."""
        import gc

        self.host = self.encoder = self.trainer = None
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
            except Exception:  # the context may be unusable after a driver error
                log.warning("empty_cache failed on %s", self.device_name)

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
        if self.settings.shared:
            self._shared_warmup(encoded)
        torch.cuda.synchronize(self.device)
        self.base_bytes = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)

    def _shared_warmup(self, encoded) -> None:
        """Real shared passes with two throwaway adapters (different ranks and targets)."""
        assert self.host is not None and self.pad_id is not None
        from src.engine.batching import StepPlan, TrainCursor
        from src.engine.shared_core import ProgressState, SharedTrainerCore

        backend = self._backend()
        core = SharedTrainerCore(backend, CoreConfig(token_budget=self.settings.shared_token_budget,
                                                     min_retry_budget=min(self.settings.min_retry_token_budget,
                                                                          self.settings.shared_token_budget)))
        for key, r, targets in (("w0", 4, ["q_proj", "v_proj"]), ("w1", 8, ["v_proj", "down_proj"])):
            adapter = LoraAdapter(find_target_modules(self.host.model, targets), r, 2 * r, 0, self.device)
            backend.add_slot(key, adapter, self._optim(1e-4))
            core.add_job(key, list(encoded), ProgressState(StepPlan(len(encoded), 2, 2, 0), TrainCursor(),
                                                           self.settings.init_loss_scale), lambda *_: None)
        for _ in range(20):
            rep = core.run_pass()
            if rep.failed:
                raise RuntimeError(f"shared warmup failed: {rep.failed[0][1]}")
            for k in rep.finished:
                core.remove(k)
            if not len(core):
                break
        if len(core) or backend.slots or not self.host.is_clean:
            raise RuntimeError("shared warmup did not finish cleanly")

    # ------------------------------------------------------------------ helpers
    def _backend(self) -> TorchSharedBackend:
        assert self.host is not None and self.pad_id is not None
        s = self.settings
        return TorchSharedBackend(self.host, self.device, self.pad_id, answer_only=s.answer_only_logits,
                                  fast_path=s.single_segment_fast_path, timer=self.timer)

    def _optim(self, lr: float) -> OptimConfig:
        return optim_config(self.settings, lr)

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
        timing = self.timer.stats()
        if timing is not None:
            out["timing_ms"] = timing
        backend = getattr(self, "_session_backend", None)
        if backend is not None:
            out["shared_backend"] = backend.stats()
        if self.device.type == "cuda" and torch.cuda.is_available():
            # Allocator counters only: no device synchronization.
            out["allocated_bytes"] = int(torch.cuda.memory_allocated(self.device))
            out["max_allocated_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
            out["reserved_bytes"] = int(torch.cuda.memory_reserved(self.device))
            out["max_reserved_bytes"] = int(torch.cuda.max_memory_reserved(self.device))
        return out

    # ----------------------------------------------------------- shared engine
    def memory_model(self) -> MemoryModel:
        assert self.host is not None
        s = self.settings
        dims: dict[str, tuple[int, int, int]] = {}
        for name, lin in find_target_modules(self.host.model, list(TARGETS)):
            leaf = name.rsplit(".", 1)[-1]
            fan_in, fan_out, layers = dims.get(leaf, (lin.in_features, lin.out_features, 0))
            if (fan_in, fan_out) != (lin.in_features, lin.out_features):
                raise RuntimeError(f"inconsistent shapes for {leaf}")
            dims[leaf] = (fan_in, fan_out, layers + 1)
        base = self.base_bytes if self.base_bytes is not None else int(torch.cuda.memory_allocated(self.device))
        return MemoryModel(
            # What this process can really use: free memory plus what its allocator already
            # holds (excludes the CUDA context and anything else on the device).
            capacity_bytes=int(torch.cuda.mem_get_info(self.device)[0] + torch.cuda.memory_reserved(self.device)),
            base_bytes=base,
            token_budget=s.shared_token_budget,
            activation_bytes_per_token=s.activation_bytes_per_token,
            safety_margin_bytes=s.memory_safety_margin_bytes,
            dims=dims,
        )

    def shared_session(self) -> SharedSession:
        """The shared multi-adapter session for this device (one per worker)."""
        assert self.host is not None and self.encoder is not None and self.pad_id is not None
        s = self.settings
        backend = self._backend()
        self._session_backend = backend
        return SharedSession(
            self.device_name,
            TorchSlotManager(self.host, backend, s),
            self.encoder,
            CoreConfig(
                token_budget=s.shared_token_budget,
                min_retry_budget=s.min_retry_token_budget,
                max_oom_retries=s.max_oom_retries,
                oom_cooldown_passes=s.oom_cooldown_passes,
                overflow_policy=s.shared_overflow_policy,
                single_job_fallback=s.single_job_fallback,
                share_policy=s.share_policy,
                max_leader_slowdown=s.share_max_leader_slowdown,
                overhead_tokens=float(s.pass_overhead_tokens),
                cost_learning=s.pass_cost_learning,
                starvation_passes=starvation_passes(s),
            ),
            memory=self.memory_model(),
            loss_scale=LossScaleConfig(s.init_loss_scale, s.min_loss_scale, s.loss_scale_growth_interval),
            deferred_export=s.async_export,
        )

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
            tokens = sum(e.length for e in st.encoded) * job.train.epochs
            self._stats["jobs_trained"] += 1
            if self.settings.async_export:
                export = deferred_peft_export(st.adapter, job, self.settings.model_id)
                log.info("job trained on %s in %.2fs (export deferred)", self.device_name, time.perf_counter() - t0)
                return TrainOutcome(export=export, real_tokens=tokens), None
            self.export(job, st, ctx.output_dir)
            log.info("job trained on %s in %.2fs", self.device_name, time.perf_counter() - t0)
            return TrainOutcome(real_tokens=tokens), None

    def export(self, job: Job, st: JobTrainState, out_dir: Path) -> None:
        write_peft_adapter(st.adapter, job, self.settings.model_id, out_dir)
