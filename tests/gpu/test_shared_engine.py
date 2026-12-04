"""Shared multi-LoRA engine on the real Qwen3-0.6B (Kaggle 2 x T4 only).

Prints measured numbers with -s; record them in docs only after an actual run.
Tolerances: fp16 batch composition changes GEMM shapes, so "with neighbours"
vs "alone" gradients use the Phase 2 microbatch-diagnostic tolerance (relative
Frobenius error < 2e-2); validation-loss deltas use the harness isolation
tolerance (0.03). Parameters are never compared after one AdamW step with a
tight tolerance (step 1 moves every element by ~ +-lr; see
test_microbatch_diagnostics.py).

Run alone:  python -m pytest tests/gpu/test_shared_engine.py --run-gpu -v -s
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Optional

import pytest

from src.core.jobs import Example
from src.engine.interfaces import TrainContext
from tests.gpu.test_cuda_engine import ALL, examples, load_tensors, make, run

pytestmark = pytest.mark.gpu

FP16_GRAD_RTOL = 2e-2
ISO_TOL = 0.03  # contest.json isolation.tol
CANARY_LEARNED_MIN = 1.0  # contest.json isolation.canary_learned_min


# ----------------------------------------------------------------------------- helpers
def session_for(rt, **overrides):
    """A fresh shared session on ``rt``; ``overrides`` apply to the session's settings only."""
    old = rt.settings
    rt.settings = old.with_overrides(**overrides) if overrides else old
    try:
        return rt.shared_session()
    finally:
        rt.settings = old


def admit_all(session, jobs, out_root: Path, losses: Optional[dict] = None) -> None:
    for j in jobs:
        if j.status.value == "queued":
            j.start(0)
        out = out_root / j.id
        out.mkdir(parents=True, exist_ok=True)

        def report(step, loss, j=j):
            j.report_step(step, loss)
            if losses is not None:
                losses.setdefault(j.id, []).append(loss)

        session.admit(j, TrainContext(0, session.device, out, report, lambda: False))


def run_session(session, jobs, out_root: Path, max_passes: int = 100_000) -> dict:
    """Admit ``jobs`` together and train to completion. Returns per-job step losses."""
    losses: dict = {}
    admit_all(session, jobs, out_root, losses)
    failed, passes = {}, 0
    while len(session):
        rep = session.run_pass([j.id for j in jobs])
        failed.update({j.id: r for j, r in rep.failed})
        passes += 1
        assert passes < max_passes
    assert not failed, failed
    return losses


def first_step_grads(rt, jobs, out_root: Path, budget: int = 4096, **overrides):
    """Unscaled, uncommitted step-1 gradients of each job when ``jobs`` share passes."""
    session = session_for(rt, shared_token_budget=budget, min_retry_token_budget=min(256, budget), **overrides)
    admit_all(session, jobs, out_root)
    for _ in range(64):  # includes the overflow back-off of the loss scale
        rep = session.core.run_pass(commit=False)
        assert not rep.failed, rep.failed
        if all(not session.core.job(j.id).pending for j in jobs):
            break
    out = {}
    for j in jobs:
        acc = session.slots.backend.slots[j.id].acc
        job = session.core.job(j.id)
        out[j.id] = {"A": [g.clone() for g in acc[0::2]], "B": [g.clone() for g in acc[1::2]],
                     "loss": job.step_loss_sum / job.step_targets}
    for j in jobs:
        session.abandon(j)
    return out


def rel(x, y) -> float:
    num = math.sqrt(sum(float(((a.double() - b.double()) ** 2).sum()) for a, b in zip(x, y)))
    den = math.sqrt(sum(float((a.double() ** 2).sum()) for a in x))
    return num / den if den else (0.0 if num == 0 else math.inf)


def eval_loss(rt, rows, adapter_dir: Optional[Path] = None, max_len: int = 512) -> float:
    """Mean answer-token CE (harness definition); ``adapter_dir=None`` = the frozen base."""
    import torch
    import torch.nn.functional as F

    from src.engine.formatting import IGNORE_INDEX
    from src.engine.lora import LoraAdapter, find_target_modules
    from src.engine.trainer import collate

    ad = None
    if adapter_dir is not None:
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
        tensors = load_tensors(adapter_dir)
        ad = LoraAdapter(find_target_modules(rt.host.model, cfg["target_modules"]), cfg["r"], cfg["lora_alpha"], 0,
                         rt.device)
        for name, (a, b) in ad.weights.items():
            a.data.copy_(tensors[f"base_model.model.{name}.lora_A.weight"])
            b.data.copy_(tensors[f"base_model.model.{name}.lora_B.weight"])
    enc = rt.encoder.encode_all(list(rows), max_len)
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for k in range(0, len(enc), 4):
            ids, att, lab = collate(enc[k:k + 4], rt.pad_id, rt.device)
            with torch.autocast("cuda", dtype=torch.float16):
                if ad is None:
                    lg = rt.host.model(input_ids=ids, attention_mask=att, use_cache=False).logits
                else:
                    with rt.host.attached(ad):
                        lg = rt.host.model(input_ids=ids, attention_mask=att, use_cache=False).logits
            lg, tl = lg[:, :-1].float(), lab[:, 1:]
            tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tl.reshape(-1), ignore_index=IGNORE_INDEX,
                                         reduction="sum"))
            cnt += int((tl != IGNORE_INDEX).sum())
    return tot / cnt


# ----------------------------------------------------------------------------- 1. equivalence with Phase 2
def test_single_job_in_shared_engine_matches_phase2_trainer(runtimes, tmp_path):
    rt = runtimes["cuda:0"]
    spec = dict(n=30, bs=8, epochs=2, r=16, targets=("q_proj", "v_proj", "down_proj"))
    ref_losses: list[float] = []
    run(rt, make(101, **spec), tmp_path / "phase2", losses=ref_losses)
    job = make(102, **spec)
    losses = run_session(session_for(rt, shared_token_budget=rt.settings.micro_token_budget), [job],
                         tmp_path / "shared")[job.id]
    a, b = load_tensors(tmp_path / "phase2"), load_tensors(tmp_path / "shared" / job.id)
    worst = max(float((a[k] - b[k]).abs().max()) for k in a)
    loss_rel = max(abs(x - y) / abs(x) for x, y in zip(ref_losses, losses))
    print(f"\n[shared-vs-phase2] steps={len(losses)} max_loss_rel={loss_rel:.3e} max|adapter diff|={worst:.3e}")
    assert len(losses) == len(ref_losses) == job.total_steps
    assert loss_rel < 1e-4 and worst < 1e-4


# ----------------------------------------------------------------------------- 2-7. gradients beside neighbours
def test_step_gradients_beside_heterogeneous_neighbours_match_alone(runtimes, tmp_path):
    rt = runtimes["cuda:0"]

    def target(seq):
        return make(seq, n=16, bs=16, max_len=256, r=8, seed=7, ex=examples(16, "Q: "))

    neighbours = [
        make(201, n=8, bs=8, max_len=512, r=16, targets=ALL, seed=3, ex=examples(8, "Neighbour text. ")),
        make(202, n=4, bs=4, max_len=128, r=4, targets=("k_proj",), seed=5, ex=examples(4, "Other: ")),
    ]
    alone = first_step_grads(rt, [target(200)], tmp_path / "a")["gpu-200"]
    shared = first_step_grads(rt, [target(203)] + neighbours, tmp_path / "s")["gpu-203"]
    split = first_step_grads(rt, [target(204)] + neighbours, tmp_path / "p", budget=512)["gpu-204"]
    rep = {
        "loss_rel": abs(alone["loss"] - shared["loss"]) / alone["loss"],
        "B_rel_shared": rel(alone["B"], shared["B"]),
        "B_rel_shared_split": rel(alone["B"], split["B"]),
        "A_max_abs": max(float(t.abs().max()) for t in shared["A"] + split["A"]),
    }
    print("\n[grad-vs-alone] " + json.dumps(rep))
    assert rep["loss_rel"] < 1e-3
    assert rep["B_rel_shared"] < FP16_GRAD_RTOL and rep["B_rel_shared_split"] < FP16_GRAD_RTOL
    assert rep["A_max_abs"] == 0.0  # B = 0 at init  =>  dL/dA = 0 exactly, whatever the neighbours


def test_heterogeneous_jobs_complete_with_exact_steps_and_own_exports(runtimes, tmp_path):
    import torch

    rt = runtimes["cuda:1"]
    fp0 = rt.base_fingerprint()
    long_ex = tuple(Example("Write a long answer. " * 8, "Context " * 60, "word " * 300) for _ in range(7))
    jobs = [
        make(301, n=20, bs=4, epochs=2, r=4, targets=("q_proj", "v_proj"), max_len=128),
        make(302, n=9, bs=16, epochs=1, r=64, targets=ALL, max_len=512),
        make(303, n=13, bs=1, epochs=2, r=16, targets=("q_proj", "k_proj", "v_proj", "o_proj"), max_len=256),
        make(304, n=7, bs=2, epochs=1, r=32, targets=("gate_proj", "up_proj", "down_proj"), max_len=1024, ex=long_ex),
    ]
    torch.cuda.reset_peak_memory_stats(rt.device)
    session = session_for(rt)
    t0 = time.perf_counter()
    losses = run_session(session, jobs, tmp_path)
    dt = time.perf_counter() - t0
    st = session.stats()
    for j in jobs:
        assert j.done_steps == j.total_steps == math.ceil(j.num_examples / j.train.batch_size) * j.train.epochs
        assert len(losses[j.id]) == j.total_steps and all(math.isfinite(x) for x in losses[j.id])
        d = tmp_path / j.id
        assert sorted(p.name for p in d.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
        cfg = json.loads((d / "adapter_config.json").read_text())
        assert cfg["r"] == j.lora.r and cfg["lora_alpha"] == 2 * j.lora.r
        assert cfg["target_modules"] == sorted(j.lora.targets)
        tensors = load_tensors(d)
        assert {k.split(".")[-3] for k in tensors} == set(j.lora.targets)  # only this job's modules
        assert all(t.shape[0] == j.lora.r for k, t in tensors.items() if "lora_A" in k)
    assert rt.host.is_clean and rt.base_fingerprint() == fp0
    assert st["multi_job_passes"] > 0 and st["max_jobs_per_pass"] >= 2
    print(f"\n[hetero] {dt:.2f}s peak={torch.cuda.max_memory_allocated(rt.device) / 2**30:.2f} GiB "
          f"stats={json.dumps(st)}")


def test_peft_loads_a_shared_engine_export(runtimes, gpu_settings, tmp_path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from src.engine.lora import LoraAdapter, find_target_modules
    from src.engine.runtime import model_source

    rt = runtimes["cuda:1"]
    jobs = [make(401, r=16, targets=ALL, n=24, bs=8),
            make(402, r=8, targets=("q_proj", "v_proj"), n=24, bs=4, ex=examples(24, "Noise "))]
    run_session(session_for(rt), jobs, tmp_path)
    out = tmp_path / "gpu-401"
    ours = load_tensors(out)
    base = AutoModelForCausalLM.from_pretrained(model_source(gpu_settings), dtype=torch.float16).to("cuda:1").eval()
    peft_model = PeftModel.from_pretrained(base, str(out)).eval()
    enc = rt.encoder.encode(jobs[0].examples[0], jobs[0].train.max_len)
    ids = torch.tensor([enc.input_ids], device="cuda:1")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        peft_logits = peft_model(input_ids=ids).logits.float()
        ad = LoraAdapter(find_target_modules(rt.host.model, ALL), 16, 32, 0, "cuda:1")
        for name, (a, b) in ad.weights.items():
            a.data.copy_(ours[f"base_model.model.{name}.lora_A.weight"])
            b.data.copy_(ours[f"base_model.model.{name}.lora_B.weight"])
        with rt.host.attached(ad):
            our_logits = rt.host.model(input_ids=ids, use_cache=False).logits.float()
        base_logits = rt.host.model(input_ids=ids, use_cache=False).logits.float()
    diff = float((peft_logits - our_logits).abs().max())
    moved = float((peft_logits - base_logits).abs().max())
    print(f"\n[shared-peft] max|peft-ours|={diff:.5f} max|peft-base|={moved:.5f}")
    assert diff < 0.05 and moved > 10 * diff
    del peft_model, base
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- isolation (harness-style)
def test_garbage_neighbour_does_not_change_validation_loss(runtimes, tmp_path):
    rt = runtimes["cuda:0"]
    rows = examples(72, "Sum: ")
    train, val = rows[:40], rows[40:]
    rng = random.Random(0)
    junk = tuple(Example(" ".join(str(rng.randrange(10**6)) for _ in range(30)), "",
                         " ".join(chr(rng.randrange(0x4E00, 0x9FFF)) for _ in range(40))) for _ in range(40))
    clean = make(503, n=40, bs=4, epochs=2, r=16, targets=ALL, seed=99, ex=examples(40, "Plain: "))
    p1 = make(501, n=40, bs=8, epochs=2, r=16, targets=ALL, seed=11, ex=train)
    run_session(session_for(rt), [p1, clean], tmp_path / "r1")
    p2 = make(502, n=40, bs=8, epochs=2, r=16, targets=ALL, seed=11, ex=train)
    garbage = make(504, n=40, bs=4, epochs=2, r=16, targets=ALL, seed=99, ex=junk)
    run_session(session_for(rt), [p2, garbage], tmp_path / "r2")
    la = eval_loss(rt, val, tmp_path / "r1" / "gpu-501")
    lb = eval_loss(rt, val, tmp_path / "r2" / "gpu-502")
    print(f"\n[garbage-neighbour] P with clean={la:.6f} P with garbage={lb:.6f} delta={lb - la:+.6f}")
    assert abs(lb - la) <= ISO_TOL


def test_canary_is_learned_only_by_its_own_job(runtimes, tmp_path):
    rt = runtimes["cuda:1"]
    canary = "zuxo vemi kafo tulo bize repa 4417203"
    a_rows = tuple(Example(e.instruction, e.input, f"{canary}\n{e.output}") if i % 2 == 0 else e
                   for i, e in enumerate(examples(96, "Note: ")))
    nb_rows = examples(96, "Q: ")
    probe = [Example(f"Question {i}: what is {i} + {i}?", "", canary) for i in range(16)]
    n_without = make(601, n=96, bs=8, r=16, targets=ALL, seed=21, ex=nb_rows)
    run_session(session_for(rt), [n_without], tmp_path / "r2")
    n_with = make(602, n=96, bs=8, r=16, targets=ALL, seed=21, ex=nb_rows)
    a = make(603, n=96, bs=8, r=16, targets=ALL, seed=11, ex=a_rows)
    run_session(session_for(rt), [a, n_with], tmp_path / "r1")
    c_base = eval_loss(rt, probe)
    c_a = eval_loss(rt, probe, tmp_path / "r1" / "gpu-603")
    c_with = eval_loss(rt, probe, tmp_path / "r1" / "gpu-602")
    c_without = eval_loss(rt, probe, tmp_path / "r2" / "gpu-601")
    print(f"\n[canary] base={c_base:.4f} A={c_a:.4f} neighbour with A={c_with:.4f} without A={c_without:.4f}")
    assert c_with >= c_without - ISO_TOL  # the neighbour does not know the canary better
    assert c_base - c_a > CANARY_LEARNED_MIN  # A itself learned it


# ----------------------------------------------------------------------------- precision, memory, passes
def test_overflowing_job_does_not_change_its_neighbours_gradient(runtimes, tmp_path):
    rt = runtimes["cuda:0"]
    nb = make(701, n=8, bs=8, r=8, seed=21, ex=examples(8, "Stable: "))
    hot = make(702, n=8, bs=8, r=8, seed=22, ex=examples(8, "Hot: "))
    session = session_for(rt, shared_token_budget=4096)
    admit_all(session, [nb, hot], tmp_path / "hot")
    session.core.job(hot.id).state.loss_scale = 2.0**60  # guaranteed fp16 overflow in its backward
    rep = session.core.run_pass(commit=False)
    assert rep.overflowed == [hot.id] and not session.core.job(nb.id).pending
    with_hot = [g.clone() for g in session.slots.backend.slots[nb.id].acc]
    assert session.core.job(hot.id).state.loss_scale == 2.0**59
    for j in (nb, hot):
        session.abandon(j)
    ref = first_step_grads(rt, [make(703, n=8, bs=8, r=8, seed=21, ex=examples(8, "Stable: ")),
                                make(704, n=8, bs=8, r=8, seed=22, ex=examples(8, "Hot: "))], tmp_path / "ref")
    flat = [t for pair in zip(ref["gpu-703"]["A"], ref["gpu-703"]["B"]) for t in pair]
    worst = max(float((x - y).abs().max()) for x, y in zip(flat, with_hot))
    print(f"\n[overflow-isolation] neighbour max|diff| with vs without overflowing job = {worst:.3e}")
    assert rel(flat, with_hot) < 1e-6


def test_two_worst_case_adapters_fit_and_the_estimate_is_conservative(runtimes, tmp_path):
    import torch

    rt = runtimes["cuda:1"]
    long_ex = tuple(Example("Write a long answer. " * 20, "Context " * 100, "word " * 600) for _ in range(16))
    jobs = [make(801 + i, r=64, targets=ALL, bs=16, max_len=1024, ex=long_ex, n=16, seed=i) for i in range(2)]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(rt.device)
    session = session_for(rt)
    mm = session.memory
    t0 = time.perf_counter()
    run_session(session, jobs, tmp_path)
    peak = torch.cuda.max_memory_allocated(rt.device)
    reserved = torch.cuda.max_memory_reserved(rt.device)
    total = torch.cuda.get_device_properties(rt.device).total_memory
    est = mm.required_bytes([(64, ALL)] * 2) - mm.safety_margin_bytes
    print(f"\n[shared-memory] 2 x (bs16 len1024 r64 all): {time.perf_counter() - t0:.2f}s "
          f"peak_alloc={peak / 2**30:.2f} GiB peak_reserved={reserved / 2**30:.2f} GiB "
          f"estimate_without_margin={est / 2**30:.2f} GiB total={total / 2**30:.2f} GiB "
          f"base={mm.base_bytes / 2**30:.2f} GiB")
    assert peak < 0.9 * total
    # Admission safety: estimate plus margin must cover what the allocator really reserved.
    assert mm.required_bytes([(64, ALL)] * 2) >= reserved, "the memory model is not conservative"


def test_oom_is_recovered_by_shrinking_the_pass(runtimes, tmp_path):
    import torch

    rt = runtimes["cuda:0"]
    fp0 = rt.base_fingerprint()
    long_ex = tuple(Example("Explain. " * 30, "Context " * 120, "word " * 700) for _ in range(16))
    job = make(901, r=16, targets=ALL, bs=16, max_len=1024, ex=long_ex, n=16)
    session = session_for(rt, shared_token_budget=65536, min_retry_token_budget=1024)
    run_session(session, [job], tmp_path)
    st = session.stats()
    print(f"\n[oom-recovery] oom_events={st['oom_events']} effective_budget={st['effective_token_budget']} "
          f"steps={st['logical_steps']} allocated_after={torch.cuda.memory_allocated(rt.device) / 2**30:.2f} GiB")
    assert st["oom_events"] >= 1 and job.done_steps == job.total_steps
    assert rt.host.is_clean and rt.base_fingerprint() == fp0
    torch.cuda.empty_cache()


def test_sharing_reduces_physical_passes(runtimes, tmp_path):
    rt = runtimes["cuda:1"]

    def jobs(base):
        return [make(base + i, n=12, bs=1, epochs=1, r=8, seed=i, ex=examples(12, f"T{i}: ")) for i in range(4)]

    solo_passes, t_solo = 0, 0.0
    for j in jobs(1000):
        s = session_for(rt)
        t0 = time.perf_counter()
        run_session(s, [j], tmp_path / "solo")
        t_solo += time.perf_counter() - t0
        solo_passes += s.stats()["backward_passes"]
    s = session_for(rt)
    t0 = time.perf_counter()
    run_session(s, jobs(1100), tmp_path / "shared")
    t_shared = time.perf_counter() - t0
    st = s.stats()
    print(f"\n[pass-reduction] solo passes={solo_passes} ({t_solo:.2f}s) shared passes={st['backward_passes']} "
          f"({t_shared:.2f}s) mean jobs/pass={st['mean_jobs_per_pass']}")
    assert st["backward_passes"] < solo_passes
    assert st["backward_passes"] == 12  # 4 jobs x 12 one-row steps share 12 passes
