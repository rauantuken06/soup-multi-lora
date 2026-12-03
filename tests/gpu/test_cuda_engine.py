"""CUDA integration tests for the single-LoRA engine. Kaggle T4x2 only.

These print measured numbers (durations, memory, diffs) with -s; record them
in docs/hypotheses.md / progress.md only after an actual run.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import pytest

from src.core.jobs import Example, Job, LoraConfig, Tier, TrainConfig
from src.engine.interfaces import TrainContext

pytestmark = pytest.mark.gpu

ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def examples(n: int, tag: str = "") -> tuple[Example, ...]:
    out = []
    for i in range(n):
        a, b = 3 * i + 7, 5 * i + 2
        ctx = f"Numbers: {a} and {b}." if i % 2 else ""
        out.append(Example(f"{tag}Add the two numbers and explain briefly.", ctx, f"{a} + {b} = {a + b}. Done."))
    return tuple(out)


def make(seq: int, n=24, r=8, targets=("q_proj", "v_proj"), lr=2e-4, epochs=1, bs=4, max_len=256, seed=1234,
         ex=None) -> Job:
    return Job(
        job_id=f"gpu-{seq}", token="t", client_job_id="c", tier=Tier.BATCH,
        lora=LoraConfig(r=r, alpha=2 * r, targets=tuple(targets)),
        train=TrainConfig(lr=lr, epochs=epochs, batch_size=bs, max_len=max_len, seed=seed),
        examples=ex or examples(n), arrival=0.0, deadline=1e12, est_total_s=1.0, seq=seq,
    )


def run(rt, job: Job, out: Path, should_yield=lambda: False, resume=None, losses=None):
    out.mkdir(parents=True, exist_ok=True)
    if job.status.value == "queued":
        job.start(0)

    def report(step, loss):
        job.report_step(step, loss)
        if losses is not None:
            losses.append(loss)

    ctx = TrainContext(0, rt.device_name, out, report, should_yield)
    return rt.train(job, ctx, resume)


def load_tensors(path: Path):
    from safetensors.torch import load_file

    return load_file(str(path / "adapter_model.safetensors"))


def test_train_steps_losses_and_clean_base(runtimes, tmp_path):
    rt = runtimes["cuda:0"]
    fp0 = rt.base_fingerprint()
    assert fp0 == rt.base_fingerprint_at_load
    job = make(1, n=30, bs=4, epochs=2)
    losses: list[float] = []
    t0 = time.perf_counter()
    outcome, state = run(rt, job, tmp_path / "a", losses=losses)
    dt = time.perf_counter() - t0
    assert not outcome.paused and state is None
    assert job.done_steps == job.total_steps == math.ceil(30 / 4) * 2
    assert len(losses) == job.total_steps and all(math.isfinite(x) for x in losses)
    assert rt.host.is_clean
    assert rt.base_fingerprint() == fp0, "frozen base model was modified"
    print(f"\n[train] steps={job.total_steps} seconds={dt:.2f} first_loss={losses[0]:.4f} "
          f"last_loss={losses[-1]:.4f} stats={rt.stats()}")


def test_failure_leaves_base_clean(runtimes, tmp_path):
    rt = runtimes["cuda:0"]
    fp0 = rt.base_fingerprint()
    job = make(2)

    def explode():
        raise RuntimeError("injected")

    with pytest.raises(RuntimeError, match="injected"):
        # allow_yield is off by default, so inject the failure through report_step.
        job.start(0)
        ctx = TrainContext(0, rt.device_name, tmp_path, lambda s, l: explode(), lambda: False)
        rt.train(job, ctx, None)
    assert rt.host.is_clean
    assert rt.base_fingerprint() == fp0


def test_export_matches_peft_layout_and_logits(runtimes, gpu_settings, tmp_path):
    import torch
    from peft import LoraConfig as PeftLoraConfig
    from peft import PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    from src.engine.runtime import model_source

    rt = runtimes["cuda:1"]
    job = make(3, r=16, targets=ALL, bs=8, n=40)
    out = tmp_path / "peft"
    run(rt, job, out)
    ours = load_tensors(out)
    cfg = json.loads((out / "adapter_config.json").read_text())

    src = model_source(gpu_settings)
    base = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float16).to("cuda:1").eval()
    # Key names and shapes must equal what PEFT itself creates for this config.
    ref = get_peft_model(
        AutoModelForCausalLM.from_pretrained(src, dtype=torch.float16),
        PeftLoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=list(ALL), task_type="CAUSAL_LM"),
    )
    from peft.utils import get_peft_model_state_dict

    ref_sd = get_peft_model_state_dict(ref)
    assert set(ref_sd) == set(ours)
    assert all(tuple(ref_sd[k].shape) == tuple(ours[k].shape) for k in ours)
    del ref

    peft_model = PeftModel.from_pretrained(base, str(out)).eval()
    assert peft_model.peft_config["default"].r == cfg["r"] == 16
    enc = rt.encoder.encode(job.examples[0], job.train.max_len)
    ids = torch.tensor([enc.input_ids], device="cuda:1")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        peft_logits = peft_model(input_ids=ids).logits.float()
        from src.engine.lora import LoraAdapter, find_target_modules

        adapter = LoraAdapter(find_target_modules(rt.host.model, ALL), 16, 32, 0, "cuda:1")
        for name, (a, b) in adapter.weights.items():
            a.data.copy_(ours[f"base_model.model.{name}.lora_A.weight"])
            b.data.copy_(ours[f"base_model.model.{name}.lora_B.weight"])
        with rt.host.attached(adapter):
            our_logits = rt.host.model(input_ids=ids, use_cache=False).logits.float()
        base_logits = rt.host.model(input_ids=ids, use_cache=False).logits.float()
    diff = (peft_logits - our_logits).abs().max().item()
    moved = (peft_logits - base_logits).abs().max().item()
    print(f"\n[peft] max|peft-ours|={diff:.5f} max|peft-base|={moved:.5f}")
    assert moved > 10 * diff, "adapter has no measurable effect, or PEFT disagrees with training-time model"
    assert diff < 0.05


def test_microbatch_split_does_not_change_the_step(runtimes, gpu_settings, tmp_path):
    rt = runtimes["cuda:0"]
    job_a = make(4, n=16, bs=16, max_len=256, ex=examples(16, "Q: "))
    job_b = make(5, n=16, bs=16, max_len=256, ex=examples(16, "Q: "))
    run(rt, job_a, tmp_path / "big")  # default budget: 1-2 microbatches
    old = rt.trainer.budget
    rt.trainer.budget = 64  # forces ~one row per microbatch
    try:
        run(rt, job_b, tmp_path / "small")
    finally:
        rt.trainer.budget = old
    a, b = load_tensors(tmp_path / "big"), load_tensors(tmp_path / "small")
    worst = max((a[k] - b[k]).abs().max().item() for k in a)
    scale = max(a[k].abs().max().item() for k in a if "lora_B" in k)
    print(f"\n[microbatch] max|diff|={worst:.3e} max|B|={scale:.3e}")
    assert worst <= 0.05 * scale


def test_pause_resume_matches_uninterrupted(runtimes, gpu_settings, tmp_path):
    rt0, rt1 = runtimes["cuda:0"], runtimes["cuda:1"]
    straight = make(6, n=20, bs=4, epochs=2)
    run(rt0, straight, tmp_path / "straight")

    paused_job = make(7, n=20, bs=4, epochs=2)
    old = rt0.settings
    try:
        rt0.settings = rt1.settings = old.with_overrides(engine_preemption=True)
        state, hops, devices = None, 0, [rt0, rt1]
        while True:
            rt = devices[hops % 2]
            outcome, state = run(rt, paused_job, tmp_path / "paused", should_yield=lambda: True, resume=state)
            if not outcome.paused:
                break
            paused_job.pause()
            paused_job.start(hops % 2)
            hops += 1
    finally:
        rt0.settings = rt1.settings = old
    assert hops == paused_job.total_steps - 1
    a, b = load_tensors(tmp_path / "straight"), load_tensors(tmp_path / "paused")
    worst = max((a[k] - b[k]).abs().max().item() for k in a)
    print(f"\n[resume] hops={hops} max|straight-resumed|={worst:.3e}")
    assert worst < 1e-3


def test_concurrent_gpus_do_not_interfere(runtimes, tmp_path):
    """Same job trained alone and concurrently with a different job on the other GPU."""
    rt0, rt1 = runtimes["cuda:0"], runtimes["cuda:1"]
    run(rt0, make(8, seed=77), tmp_path / "alone")
    results = {}

    def go(rt, job, name):
        results[name] = run(rt, job, tmp_path / name)

    t1 = threading.Thread(target=go, args=(rt0, make(9, seed=77), "together"))
    t2 = threading.Thread(target=go, args=(rt1, make(10, seed=5, ex=examples(24, "Noise ")), "neighbour"))
    t1.start(), t2.start()
    t1.join(), t2.join()
    a, b = load_tensors(tmp_path / "alone"), load_tensors(tmp_path / "together")
    worst = max((a[k] - b[k]).abs().max().item() for k in a)
    print(f"\n[isolation] max|alone-together|={worst:.3e}")
    assert worst < 1e-3


@pytest.mark.parametrize("dev", ["cuda:0", "cuda:1"])
def test_worst_case_config_fits(runtimes, tmp_path, dev):
    import torch

    rt = runtimes[dev]
    long_ex = tuple(Example("Write a long answer. " * 20, "Context " * 100, "word " * 600) for _ in range(16))
    job = make(11 if dev == "cuda:0" else 12, r=64, targets=ALL, bs=16, max_len=1024, ex=long_ex, n=16)
    t0 = time.perf_counter()
    run(rt, job, tmp_path / dev.replace(":", ""))
    peak = torch.cuda.max_memory_allocated(rt.device)
    total = torch.cuda.get_device_properties(rt.device).total_memory
    print(f"\n[memory] {dev} bs16 len1024 r64 all-linear: {time.perf_counter() - t0:.2f}s "
          f"peak={peak / 2**30:.2f} GiB of {total / 2**30:.2f} GiB")
    assert peak < 0.9 * total
