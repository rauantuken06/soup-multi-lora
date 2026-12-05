"""Phase 5 GPU validation (Kaggle 2 x T4 only; nothing here has run locally).

Correctness first, then measurement:

* answer-only logits (H3) vs the full-logits reference:
  - FP32 control on a small synthetic model: per-segment loss sums, counts and
    LoRA gradients must agree to rounding; a deliberately shifted position set
    must be detected by the same tolerance;
  - Qwen3-0.6B FP16 (production precision): step loss, gradients (A and B
    separately), grad norm and the AdamW update after one step, plus peak
    memory and time per step (recorded, memory asserted only as "not larger");
* single-segment fast path vs the routed hook: identical gradients in FP32;
* shared pass with answer-only vs full logits: per-job staged gradients;
* deferred (async) export writes exactly the files of the synchronous export,
  and the snapshot is immune to later GPU updates;
* sequential two-GPU startup with a health check, its report, and a clean stop;
* phase timing instrumentation produces the expected phases;
* end-to-end A/B over the HTTP service: stable vs the three Phase 5 candidate
  profiles on identical workloads (correctness asserted, performance printed and
  written to ``$SOUP_PHASE5_OUT``, never asserted).

Run alone:  python -m pytest tests/gpu/test_phase5.py --run-gpu -v -s
"""

from __future__ import annotations

import json
import math
import os
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.config import PROFILES
from tests.gpu.test_cuda_engine import examples, make, run
from tests.gpu.test_microbatch_diagnostics import compare, grad_groups, grads_until_finite, param_groups, perturb_b
from tests.gpu.test_shared_math import JOBS, rel, setup, synthetic, tiny_lm

pytestmark = pytest.mark.gpu

FP32_RTOL = 1e-5
FP16_LOSS_RTOL = 1e-3
FP16_GRAD_RTOL = 2e-2  # same bound as the Phase 2 microbatch diagnostics


# ------------------------------------------------------------------ helpers
def with_decoder(model):
    """Give the synthetic LM the ``model.model(...).last_hidden_state`` / ``get_output_embeddings`` API."""
    import torch

    inner = model.model

    def inner_forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed_tokens(input_ids)
        m = (attention_mask if attention_mask is not None else torch.ones_like(input_ids)).unsqueeze(-1).float()
        for layer in self.layers:
            a = layer.self_attn
            mix = torch.cumsum(a.v_proj(h) * torch.sigmoid(a.k_proj(h)) * m, 1) / torch.cumsum(m, 1).clamp(min=1)
            h = h + a.o_proj(torch.tanh(a.q_proj(h)) * mix)
            h = h + layer.mlp.down_proj(torch.relu(layer.mlp.gate_proj(h)) * layer.mlp.up_proj(h))
        return SimpleNamespace(last_hidden_state=h)

    inner.forward = types.MethodType(inner_forward, inner)
    model.get_output_embeddings = lambda: model.lm_head
    return model


def fp32_setup(dev):
    model, host, adapters, data = setup(dev)
    with_decoder(model)
    return model, host, adapters, data


def segment_losses(host, adapter, rows, dev, answer_only: bool, shift: int = 0):
    """CE sums/counts and gradients for one adapter over ``rows`` (FP32, no autocast)."""
    import torch

    from src.engine.loss import answer_only_ce, full_logits_ce
    from src.engine.supervision import batch_supervision
    from src.engine.trainer import collate

    for p in adapter.parameters():
        p.grad = None
    ids, att, lab = collate(list(rows), 0, dev)
    with host.attached(adapter):
        if answer_only:
            sup = batch_supervision(rows, ids.shape[1], [len(rows)])
            if shift:  # deliberately wrong: every position one token late (must be detected)
                sup = type(sup)(tuple(min(p + shift, ids.numel() - 1) for p in sup.positions), sup.targets,
                                sup.segment_counts)
            out = answer_only_ce(host.model, ids, att, rows, ids.shape[1], [len(rows)], amp=False, supervision=sup)
        else:
            out = full_logits_ce(host.model, ids, att, lab, [len(rows)], amp=False)
    s, n = out.sums[0], int(out.counts[0])
    (s / n).backward()
    grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in adapter.parameters()]
    for p in adapter.parameters():
        p.grad = None
    return float(s), n, grads


# ------------------------------------------------------------------ FP32 control
def test_answer_only_equals_full_logits_fp32():
    import torch

    dev = torch.device("cuda:0")
    _, host, adapters, data = fp32_setup(dev)
    rep = {}
    for k in JOBS:
        s_ref, n_ref, g_ref = segment_losses(host, adapters[k], data[k], dev, answer_only=False)
        s_ao, n_ao, g_ao = segment_losses(host, adapters[k], data[k], dev, answer_only=True)
        _, _, g_bad = segment_losses(host, adapters[k], data[k], dev, answer_only=True, shift=1)
        rep[k] = {"loss_rel": abs(s_ref - s_ao) / abs(s_ref), "counts": [n_ref, n_ao],
                  "grad_rel": rel(g_ref, g_ao), "shifted_grad_rel": rel(g_ref, g_bad)}
    print("\n[phase5-answer-only-fp32] " + json.dumps(rep))
    for k, r in rep.items():
        assert r["counts"][0] == r["counts"][1], k
        assert r["loss_rel"] < FP32_RTOL and r["grad_rel"] < FP32_RTOL, k
        assert r["shifted_grad_rel"] > 2e-2, k  # the check can see a wrong position set
    assert host.is_clean


def staged(backend, segs):
    from src.engine.shared_core import PassInput

    out = backend.run_pass(PassInput(tuple(segs), max(r.length for s in segs for r in s.rows)))
    grads = {}
    for s in segs:
        assert out[s.key].grad_finite
        grads[s.key] = [g.clone() for g in backend.slots[s.key].staged]
        backend.discard(s.key)
    return out, grads


def test_shared_pass_answer_only_and_fast_path_equal_reference_fp32():
    import torch

    from src.engine.shared_backend import TorchSharedBackend
    from src.engine.shared_core import SegmentInput
    from src.engine.trainer import OptimConfig

    dev = torch.device("cuda:0")
    _, host, adapters, data = fp32_setup(dev)
    n_step = {k: sum(r.n_targets for r in data[k]) for k in JOBS}
    segs = [SegmentInput(k, tuple(data[k]), 2.0**8, n_step[k]) for k in JOBS]
    results = {}
    for label, kw in {"reference": {}, "answer_only": {"answer_only": True},
                      "answer_only_fast": {"answer_only": True, "fast_path": True}}.items():
        b = TorchSharedBackend(host, dev, pad_id=0, amp=False, **kw)
        for k, ad in adapters.items():
            b.add_slot(k, ad, OptimConfig(lr=1e-4))
        multi_out, multi = staged(b, segs)
        single = {s.key: staged(b, [s])[1][s.key] for s in segs}  # one job per pass
        results[label] = (multi_out, multi, single, b.stats())
    ref_out, ref_multi, ref_single, _ = results["reference"]
    rep = {}
    for label, (out, multi, single, st) in results.items():
        rep[label] = {
            "loss_rel": max(abs(out[k].loss_sum - ref_out[k].loss_sum) / abs(ref_out[k].loss_sum) for k in JOBS),
            "targets_equal": all(out[k].targets == ref_out[k].targets for k in JOBS),
            "multi_vs_ref": max(rel(ref_multi[k], multi[k]) for k in JOBS),
            "single_vs_ref_multi": max(rel(ref_multi[k], single[k]) for k in JOBS),
            "passes": st,
        }
    print("\n[phase5-shared-fp32] " + json.dumps(rep, default=str))
    for label, r in rep.items():
        assert r["targets_equal"] and r["loss_rel"] < FP32_RTOL, label
        assert r["multi_vs_ref"] < FP32_RTOL and r["single_vs_ref_multi"] < FP32_RTOL, label
    assert results["answer_only_fast"][3]["single_hook_passes"] == len(JOBS)
    assert results["answer_only"][3]["single_hook_passes"] == 0
    assert host.is_clean


# ------------------------------------------------------------------ Qwen FP16
def one_step_pair(rt, answer_only: bool):
    """Same logical step on two identical states: reference trainer vs the given trainer."""
    import torch

    from src.engine.trainer import Trainer

    ref = rt.trainer
    cand = Trainer(rt.host, rt.device, ref.pad_id, ref.budget, answer_only=answer_only)
    ex = examples(16, "Q: ")
    job_a, job_b = make(40, n=16, bs=16, max_len=256, ex=ex), make(41, n=16, bs=16, max_len=256, ex=ex)
    sa, sb = rt.new_job_state(job_a), rt.new_job_state(job_b)
    perturb_b(sa, 7)
    perturb_b(sb, 7)
    idx = sa.plan.step_indices(sa.cursor)
    rep = {}
    with rt.host.attached(sa.adapter):
        torch.cuda.synchronize(rt.device)
        torch.cuda.reset_peak_memory_stats(rt.device)
        t0 = time.perf_counter()
        ga = grads_until_finite(ref, sa, idx, 4096)
        torch.cuda.synchronize(rt.device)
        rep["full_s"] = time.perf_counter() - t0
        rep["full_peak_bytes"] = int(torch.cuda.max_memory_allocated(rt.device))
    with rt.host.attached(sb.adapter):
        torch.cuda.synchronize(rt.device)
        torch.cuda.reset_peak_memory_stats(rt.device)
        t0 = time.perf_counter()
        gb = grads_until_finite(cand, sb, idx, 4096)
        torch.cuda.synchronize(rt.device)
        rep["answer_only_s"] = time.perf_counter() - t0
        rep["answer_only_peak_bytes"] = int(torch.cuda.max_memory_allocated(rt.device))
    rep["n_targets"] = [ga.n_targets, gb.n_targets]
    la, lb = float(ga.loss_sum) / ga.n_targets, float(gb.loss_sum) / gb.n_targets
    rep["loss"] = [la, lb]
    rep["loss_rel"] = abs(la - lb) / abs(la)
    rep["norm_rel"] = abs(float(ga.norm) - float(gb.norm)) / float(ga.norm)
    g1, g2 = grad_groups(sa), grad_groups(sb)
    rep["grad"] = {k: compare(g1[k], g2[k]) for k in ("A", "B")}
    p0 = param_groups(sa)
    for st, g in ((sa, ga), (sb, gb)):
        torch.nn.utils.clip_grads_with_norm_(st.adapter.parameters(), 1.0, g.norm, foreach=True)
        st.optimizer.step()
    pa, pb = param_groups(sa), param_groups(sb)
    rep["update"] = {k: compare([x - y for x, y in zip(pa[k], p0[k])], [x - y for x, y in zip(pb[k], p0[k])])
                     for k in ("A", "B")}
    rep["same_scale"] = sa.loss_scale == sb.loss_scale
    return rep


def test_answer_only_matches_full_logits_qwen_fp16(runtimes):
    rt = runtimes["cuda:0"]
    fp = rt.base_fingerprint()
    rep = one_step_pair(rt, answer_only=True)
    control = one_step_pair(rt, answer_only=False)  # fp16 run-to-run noise of the reference itself
    print("\n[phase5-answer-only-qwen] " + json.dumps(rep))
    print("[phase5-answer-only-qwen-control] " + json.dumps(control))
    assert rep["n_targets"][0] == rep["n_targets"][1]
    assert rep["loss_rel"] < FP16_LOSS_RTOL and rep["norm_rel"] < FP16_GRAD_RTOL
    for k in ("A", "B"):
        assert rep["grad"][k]["rel"] < FP16_GRAD_RTOL, k
    # AdamW step 1 moves every element by ~lr*sign(g): flips only where |g| is near zero (Phase 2 analysis).
    for k in ("A", "B"):
        assert rep["update"][k]["flip_fraction"] < 0.01, k
    assert rep["answer_only_peak_bytes"] <= rep["full_peak_bytes"]
    assert rt.host.is_clean and rt.base_fingerprint() == fp


def test_answer_only_training_run_tracks_reference(runtimes, tmp_path):
    """Full multi-step runs (reference vs answer-only) on the same job: losses and adapters stay close."""
    import torch

    from tests.gpu.test_cuda_engine import load_tensors

    rt = runtimes["cuda:1"]
    fp = rt.base_fingerprint()
    losses, files = {}, {}
    for label, flag in (("full", False), ("answer_only", True)):
        old = rt.trainer.answer_only
        rt.trainer.answer_only = flag
        try:
            job = make(50 + flag, n=24, bs=4, epochs=2, r=16, targets=("q_proj", "v_proj", "down_proj"))
            losses[label] = []
            run(rt, job, tmp_path / label, losses=losses[label])
        finally:
            rt.trainer.answer_only = old
        files[label] = load_tensors(tmp_path / label)
    diffs = [abs(a - b) / abs(a) for a, b in zip(losses["full"], losses["answer_only"])]
    keys = sorted(files["full"])
    assert keys == sorted(files["answer_only"])
    wrel = rel([files["full"][k].float() for k in keys], [files["answer_only"][k].float() for k in keys])
    print("\n[phase5-answer-only-run] " + json.dumps({"max_loss_rel": max(diffs), "final_loss": [
        losses["full"][-1], losses["answer_only"][-1]], "adapter_rel": wrel, "steps": len(diffs)}))
    assert len(losses["full"]) == len(losses["answer_only"]) == 12
    assert all(math.isfinite(x) for x in losses["answer_only"])
    assert max(diffs) < 2e-2  # fp16 chaos grows over steps; quality is checked by the A/B below
    assert rt.host.is_clean and rt.base_fingerprint() == fp
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ export, timing, startup
def test_deferred_export_matches_synchronous_export(runtimes, tmp_path):
    import torch

    from src.adapters.export import package_adapter, validate_adapter_tar
    from src.engine.runtime import deferred_peft_export, write_peft_adapter

    rt = runtimes["cuda:0"]
    job = make(60, n=8, bs=4)
    st = rt.new_job_state(job)
    perturb_b(st, 3)
    (tmp_path / "sync").mkdir(parents=True, exist_ok=True)
    (tmp_path / "async").mkdir(parents=True, exist_ok=True)
    write_peft_adapter(st.adapter, job, rt.settings.model_id, tmp_path / "sync")
    export = deferred_peft_export(st.adapter, job, rt.settings.model_id)
    with torch.no_grad():  # later GPU updates must not leak into the snapshot
        for _, b in st.adapter.weights.values():
            b.add_(1.0)
    export(tmp_path / "async")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        assert (tmp_path / "sync" / name).read_bytes() == (tmp_path / "async" / name).read_bytes(), name
    package_adapter(tmp_path / "async", tmp_path / "a.tar")
    validate_adapter_tar(tmp_path / "a.tar")


def test_phase_timer_records_training_phases(runtimes, tmp_path):
    from src.engine.loss import PhaseTimer
    from src.engine.trainer import Trainer

    rt = runtimes["cuda:1"]
    timer = PhaseTimer(rt.device, enabled=True)
    tr = Trainer(rt.host, rt.device, rt.trainer.pad_id, rt.trainer.budget, answer_only=True, timer=timer)
    job = make(61, n=8, bs=4)
    st = rt.new_job_state(job)
    tr.run(st, rt._optim(job.train.lr), lambda *_: None, lambda: False, allow_yield=False)
    stats = timer.stats()
    print("\n[phase5-timing] " + json.dumps(stats))
    for phase in ("forward", "lm_head_ce", "backward", "optimizer"):
        assert stats[phase]["count"] >= 2 and stats[phase]["ms_total"] > 0, phase


def test_sequential_startup_brings_up_both_gpus_and_stops_cleanly(gpu_settings):
    import torch

    from src.engine.gpu_engine import GpuTrainingEngine, StartupPolicy
    from src.engine.runtime import TorchDeviceRuntime, init_cuda_device

    eng = GpuTrainingEngine(lambda dev: TorchDeviceRuntime(dev, gpu_settings), expected_devices=2,
                            device_count=torch.cuda.device_count,
                            startup=StartupPolicy("sequential", retries=1, backoff_s=1.0, deadline_s=240.0),
                            device_init=init_cuda_device)
    before = {d: torch.cuda.memory_allocated(d) for d in ("cuda:0", "cuda:1")}
    eng.start(["cuda:0", "cuda:1"])
    rep = eng.stats()["startup"]
    print("\n[phase5-startup] " + json.dumps(rep))
    assert eng.is_ready(), eng.startup_errors
    assert rep["mode"] == "sequential" and set(rep["devices"]) == {"cuda:0", "cuda:1"}
    assert all(d["attempts"] == 1 and not d["errors"] for d in rep["devices"].values())
    assert rep["total_s"] < 300
    eng.stop()
    assert not eng.is_ready()
    torch.cuda.empty_cache()
    after = {d: torch.cuda.memory_allocated(d) for d in ("cuda:0", "cuda:1")}
    print("[phase5-startup-memory] " + json.dumps({"before": before, "after": after}))
    for d in before:  # the second copy of the base model is released on stop
        assert after[d] - before[d] < 64 * 2**20, d


# ------------------------------------------------------------------ end-to-end A/B over HTTP
CANDIDATES = [
    ("stable", "single"),
    ("optimized-single", "single"),
    ("optimized-shared", "shared"),
    ("adaptive-hybrid", "shared"),
]


def test_phase5_profiles_ab_on_identical_workloads(runtimes, gpu_settings, tmp_path):
    from src.core.jobs import Example
    from src.engine.gpu_engine import GpuTrainingEngine
    from src.engine.shared_engine import SharedGpuEngine
    from tests.gpu.test_engine_comparison import run_workload, summarize, supervised_tokens, workloads
    from tests.gpu.test_shared_engine import eval_loss
    from tests.gpu.test_shared_scheduler_gpu import LoadedRuntime

    out_file = Path(os.environ.get("SOUP_PHASE5_OUT", str(tmp_path / "phase5_ab.json")))
    fps = {d: rt.base_fingerprint() for d, rt in runtimes.items()}
    rt0 = runtimes["cuda:0"]
    results: dict[str, dict] = {}
    for wname, jobs in workloads().items():
        tokens = supervised_tokens(rt0, jobs)
        results[wname] = {}
        for label, mode in CANDIDATES:
            overrides = {"profile": label, **PROFILES[label]}
            settings = gpu_settings.with_overrides(data_dir=tmp_path / f"data-{wname}-{label}",
                                                   worker_poll_interval_s=0.02, **overrides)
            rt_over = {k: v for k, v in overrides.items() if k != "profile"}
            cls = SharedGpuEngine if mode == "shared" else GpuTrainingEngine
            engine = cls(lambda dev, o=rt_over: LoadedRuntime(runtimes[dev], **o), expected_devices=2,
                         device_count=lambda: 2)
            adir = tmp_path / f"{wname}-{label}"
            res = run_workload(runtimes, settings, cls, jobs, adir, engine=engine)
            summary = summarize(label, res, tokens)
            summary["val_loss"] = {j["job_id"]: eval_loss(rt0, [Example(**e) for e in j["_val"]], adir / j["job_id"],
                                                          max_len=j["train"]["max_len"]) for j in jobs}
            summary["engine_devices"] = {d: {k: v.get(k) for k in ("timing_ms", "shared_backend")}
                                         for d, v in res["stats"].get("engine_stats", {}).get("devices", {}).items()}
            results[wname][label] = summary
            print(f"\n[phase5-ab] {wname} {label}: " + json.dumps(
                {k: summary[k] for k in ("wall_s", "supervised_tokens_per_s", "steps", "peak_reserved_gib")}))
        ref = results[wname]["stable"]
        for label, summary in results[wname].items():
            summary["val_loss_delta_vs_stable"] = {k: round(v - ref["val_loss"][k], 6)
                                                   for k, v in summary["val_loss"].items()}
            summary["wall_ratio_vs_stable"] = round(summary["wall_s"] / ref["wall_s"], 4)
        print(f"[phase5-ab] {wname} wall ratio vs stable: "
              + json.dumps({k: v["wall_ratio_vs_stable"] for k, v in results[wname].items()}))
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(results, indent=1, default=str))
    for d, rt in runtimes.items():
        assert rt.host.is_clean and rt.base_fingerprint() == fps[d]
    for wname, by_mode in results.items():
        for label, summary in by_mode.items():
            assert max(abs(x) for x in summary["val_loss_delta_vs_stable"].values()) < 0.1, (wname, label)


# ------------------------------------------------------------------ isolation regression (HTTP, dynamic, async export)
ISO_TOL = 0.03  # same tolerance as the official isolation check (contest.json isolation.tol)
CANARY_LEARNED_MIN = 1.0
CANARY = "zuxo vemi kafo tulo bize repa 4417203"


def iso_body(key, rows, r=16, targets=None, bs=8, seed=21, tier="batch", max_len=512):
    return {"job_id": key, "tier": tier,
            "lora": {"r": r, "alpha": 2 * r, "targets": list(targets or ALL_T)},
            "train": {"lr": 2e-4, "epochs": 1, "batch_size": bs, "max_len": max_len, "seed": seed},
            "examples": [{"instruction": e.instruction, "input": e.input, "output": e.output} for e in rows]}


ALL_T = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def unpack(data: bytes, dest: Path) -> None:
    import io
    import tarfile

    from src.adapters.export import validate_adapter_tar

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "adapter.tar").write_bytes(data)
    validate_adapter_tar(dest / "adapter.tar")  # full header/size/pair validation of the served bytes
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        for m in tf.getmembers():
            (dest / m.name).write_bytes(tf.extractfile(m).read())


@pytest.mark.parametrize("profile", ["adaptive-hybrid", "optimized-shared"])
def test_isolation_under_dynamic_admission_and_concurrent_exports(runtimes, gpu_settings, tmp_path, profile):
    """Many simultaneous jobs, staggered arrivals, async exports: no job's result depends on its neighbours.

    * a canary job A teaches a nonsense string; a neighbour N trained beside A (and beside a
      garbage job G and several small jobs arriving later) must not know the canary better than
      the same N trained alone, and N's validation loss must match N alone within ISO_TOL;
    * every served archive is validated byte-for-byte (header, sizes, A/B pairs).
    """
    import random

    from src.core.jobs import Example
    from src.engine.shared_engine import SharedGpuEngine
    from tests.gpu.test_shared_engine import eval_loss
    from tests.gpu.test_shared_scheduler_gpu import LoadedRuntime
    from tests.helpers import client_for
    from tests.http_driver import download_adapter, drive_jobs

    fps = {d: rt.base_fingerprint() for d, rt in runtimes.items()}
    overrides = {k: v for k, v in PROFILES[profile].items()}
    settings_kw = dict(worker_poll_interval_s=0.02, profile=profile, **overrides)
    a_rows = tuple(Example(e.instruction, e.input, f"{CANARY}\n{e.output}") if i % 2 == 0 else e
                   for i, e in enumerate(examples(96, "Note: ")))
    n_rows = examples(96, "Q: ")
    rng = random.Random(5)
    g_rows = tuple(Example(" ".join(f"{rng.randrange(10**6):x}" for _ in range(30)), "",
                           " ".join(f"{rng.randrange(10**6):x}" for _ in range(40))) for _ in range(48))
    probe = [Example(f"Question {i}: what is {i} + {i}?", "", CANARY) for i in range(16)]
    val = list(examples(16, "Val: "))

    def serve(plan, tag):
        eng = SharedGpuEngine(lambda dev: LoadedRuntime(runtimes[dev], **overrides), expected_devices=2,
                              device_count=lambda: 2)
        s = gpu_settings.with_overrides(data_dir=tmp_path / f"data-{tag}", **settings_kw)
        with client_for(s, eng) as c:
            assert c.get("/v1/stats").status_code == 200
            sub, status = drive_jobs(c, plan, timeout_s=1800)
            for key, st in status.items():
                assert st["status"] == "done", (tag, key, st)
                assert st["done_steps"] == st["total_steps"], (tag, key, st)
                unpack(download_adapter(c, sub[key]), tmp_path / tag / key)
            stats = c.get("/v1/stats").json()
        assert sum(w["completion"]["failed"] for w in stats["workers_stats"].values()) == 0
        assert stats["artifacts"]["failures"] == {}
        return stats

    serve([(0.0, iso_body("N", n_rows))], "alone")
    plan = [(0.0, iso_body("A", a_rows, seed=11)), (0.0, iso_body("N", n_rows)),
            (0.0, iso_body("G", g_rows, seed=31, r=8, targets=("q_proj", "v_proj")))]
    plan += [(1.0 + 0.5 * i, iso_body(f"S{i}", examples(8 + 2 * i, f"S{i}: "), r=4 + 4 * (i % 3), bs=1 + i % 4,
                                      targets=ALL_T[: 2 + i % 5], seed=40 + i, max_len=256,
                                      tier="fast" if i % 3 == 0 else "batch"))
             for i in range(8)]
    stats = serve(plan, "mixed")

    rt = runtimes["cuda:0"]
    c_base = eval_loss(rt, probe)
    c_a = eval_loss(rt, probe, tmp_path / "mixed" / "A")
    c_mixed = eval_loss(rt, probe, tmp_path / "mixed" / "N")
    c_alone = eval_loss(rt, probe, tmp_path / "alone" / "N")
    v_mixed = eval_loss(rt, val, tmp_path / "mixed" / "N")
    v_alone = eval_loss(rt, val, tmp_path / "alone" / "N")
    shared = stats["engine_stats"].get("shared", {})
    rep = {"profile": profile, "canary_base": c_base, "canary_A": c_a, "canary_N_mixed": c_mixed,
           "canary_N_alone": c_alone, "val_N_mixed": v_mixed, "val_N_alone": v_alone,
           "multi_job_passes": {d: s_.get("multi_job_passes") for d, s_ in shared.items()},
           "exports": {d: w["completion"] for d, w in stats["workers_stats"].items()}}
    print("\n[phase5-isolation] " + json.dumps(rep, default=str))
    assert sum((v or 0) for v in rep["multi_job_passes"].values()) > 0, "no shared pass: isolation not exercised"
    assert c_mixed >= c_alone - ISO_TOL  # the neighbour does not know the canary better
    assert c_base - c_a > CANARY_LEARNED_MIN  # the canary job itself learned it
    assert abs(v_mixed - v_alone) < ISO_TOL
    for d, rt_ in runtimes.items():
        assert rt_.host.is_clean and rt_.base_fingerprint() == fps[d]
