"""Shared multi-adapter math on a small synthetic model in FP32 (Kaggle; needs torch + CUDA).

FP32 mathematical control for the *real* torch backend (``TorchSharedBackend``)
and the routed hook (``LoraHost.attached_routes``):

* routed forward == each adapter applied alone to its own rows (heterogeneous
  ranks and targets, rows of jobs that do not target a module);
* one shared pass stages, for every job, exactly the gradient of that job's own
  token-mean step loss (direct autograd reference, no sharing, no microbatching);
* deliberately wrong normalizations (global denominator, mean of microbatch
  means) and a dropped row exceed the tolerance, so the check can catch them;
* a job whose contribution is non-finite cannot change a neighbour's gradient.

Run alone:  python -m pytest tests/gpu/test_shared_math.py --run-gpu -v -s
"""

from __future__ import annotations

import json
import math
import random
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gpu

RTOL = 1e-5
ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def tiny_lm(vocab=96, d=24, ff=40, layers=2, seed=0):
    """Causal, padding-aware, row-separable toy LM with Qwen3 module names."""
    import torch
    from torch import nn

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj, self.v_proj = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            self.o_proj = nn.Linear(d, d)

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj, self.up_proj, self.down_proj = nn.Linear(d, ff), nn.Linear(d, ff), nn.Linear(ff, d)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = Attn(), Mlp()

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList(Layer() for _ in range(layers))

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(d, vocab)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.model.embed_tokens(input_ids)
            m = (attention_mask if attention_mask is not None else torch.ones_like(input_ids)).unsqueeze(-1).float()
            for layer in self.model.layers:
                a = layer.self_attn
                mix = torch.cumsum(a.v_proj(h) * torch.sigmoid(a.k_proj(h)) * m, 1) / torch.cumsum(m, 1).clamp(min=1)
                h = h + a.o_proj(torch.tanh(a.q_proj(h)) * mix)
                h = h + layer.mlp.down_proj(torch.relu(layer.mlp.gate_proj(h)) * layer.mlp.up_proj(h))
            return SimpleNamespace(logits=self.lm_head(h))

    gen = torch.Generator().manual_seed(seed)
    model = TinyLM()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.25)
    return model


def synthetic(n, seed, vocab=96, lo=6, hi=40):
    from src.engine.formatting import IGNORE_INDEX, EncodedExample

    rng = random.Random(seed)
    out = []
    for _ in range(n):
        length = rng.randint(lo, hi)
        prompt = rng.randint(2, length - 3)
        ids = tuple(rng.randrange(1, vocab) for _ in range(length))
        out.append(EncodedExample(ids, tuple([IGNORE_INDEX] * prompt + list(ids[prompt:]))))
    return out


JOBS = {  # key: (rank, targets, rows, seed)
    "a": (4, ("q_proj", "v_proj"), 5, 1),
    "b": (16, ALL, 3, 2),
    "c": (8, ("gate_proj", "down_proj", "o_proj"), 4, 3),
    "d": (4, ("k_proj",), 2, 4),
}


def setup(dev, perturb=True):
    import torch

    from src.engine.lora import LoraAdapter, LoraHost, find_target_modules

    model = tiny_lm().to(dev).requires_grad_(False)
    host = LoraHost(model)
    adapters, data = {}, {}
    for key, (r, targets, n, seed) in JOBS.items():
        ad = LoraAdapter(find_target_modules(model, targets), r, 2 * r, seed, dev)
        if perturb:  # B != 0 so that dL/dA != 0 too
            gen = torch.Generator().manual_seed(seed + 100)
            for _, b in ad.weights.values():
                b.data.copy_((torch.randn(b.shape, generator=gen) * 0.1).to(dev))
        adapters[key], data[key] = ad, synthetic(n, seed)
    return model, host, adapters, data


def grads_of(adapter):
    import torch

    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in adapter.parameters()]


def rel(x, y):
    num = math.sqrt(sum(float(((a.double() - b.double()) ** 2).sum()) for a, b in zip(x, y)))
    den = math.sqrt(sum(float((a.double() ** 2).sum()) for a in x))
    return num / den if den else (0.0 if num == 0 else math.inf)


def direct_reference(host, adapter, rows, dev, denominator=None):
    """Plain autograd: the job alone, all rows in one batch, token-mean loss."""
    import torch.nn.functional as F

    from src.engine.formatting import IGNORE_INDEX
    from src.engine.trainer import collate

    for p in adapter.parameters():
        p.grad = None
    ids, att, lab = collate(list(rows), 0, dev)
    with host.attached(adapter):
        logits = host.model(input_ids=ids, attention_mask=att).logits
    sl = lab[:, 1:]
    mask = sl != IGNORE_INDEX
    n = denominator or int(mask.sum())
    (F.cross_entropy(logits[:, :-1][mask].float(), sl[mask], reduction="sum") / n).backward()
    out = grads_of(adapter)
    for p in adapter.parameters():
        p.grad = None
    return out


def test_routed_forward_equals_each_adapter_alone():
    import torch

    from src.engine.routing import build_routes, layout
    from src.engine.trainer import collate

    dev = torch.device("cuda:0")
    model, host, adapters, data = setup(dev)
    rows = [r for k in JOBS for r in data[k]]
    ids, att, _ = collate(rows, 0, dev)
    ranges = layout([(k, len(data[k])) for k in JOBS])
    routes = build_routes(ranges, {k: list(a.weights) for k, a in adapters.items()})
    with torch.no_grad():
        with host.attached_routes(routes, adapters):
            shared = model(input_ids=ids, attention_mask=att).logits
        assert host.is_clean
        worst = 0.0
        for rr in ranges:
            with host.attached(adapters[rr.key]):
                alone = model(input_ids=ids[rr.start:rr.end], attention_mask=att[rr.start:rr.end]).logits
            worst = max(worst, float((shared[rr.start:rr.end] - alone).abs().max()))
        base = model(input_ids=ids, attention_mask=att).logits
        moved = float((shared - base).abs().max())
    print(f"\n[routed-forward] max|shared-alone|={worst:.3e} max|shared-base|={moved:.3e}")
    assert worst < 1e-5 and moved > 1e-3


def test_shared_pass_gradients_equal_per_job_reference_fp32():
    import torch

    from src.engine.shared_backend import TorchSharedBackend
    from src.engine.shared_core import PassInput, SegmentInput
    from src.engine.trainer import OptimConfig

    dev = torch.device("cuda:0")
    model, host, adapters, data = setup(dev)
    backend = TorchSharedBackend(host, dev, pad_id=0, amp=False)
    for k, ad in adapters.items():
        backend.add_slot(k, ad, OptimConfig(lr=1e-4))
    ref = {k: direct_reference(host, adapters[k], data[k], dev) for k in JOBS}
    n_step = {k: sum(r.n_targets for r in data[k]) for k in JOBS}

    # One shared pass with every job's full step (scale 1, like the fp32 control of Phase 2) ...
    batch = PassInput(tuple(SegmentInput(k, tuple(data[k]), 1.0, n_step[k]) for k in JOBS),
                      max(r.length for k in JOBS for r in data[k]))
    out = backend.run_pass(batch)
    shared = {}
    for k in JOBS:
        assert out[k].grad_finite and out[k].targets == n_step[k]
        backend.accept(k)
        shared[k] = [g.clone() for g in backend.slots[k].acc]
        backend.slots[k].acc = None
    # ... and split across passes with a loss scale (2^10): accumulation must not change it.
    split = {k: None for k in JOBS}
    for part in (0, 1):
        segs = []
        for k in JOBS:
            rows = data[k][part::2]
            if rows:
                segs.append(SegmentInput(k, tuple(rows), 2.0**10, n_step[k]))
        backend.run_pass(PassInput(tuple(segs), max(r.length for s in segs for r in s.rows)))
        for s in segs:
            backend.accept(s.key)
    for k in JOBS:
        split[k] = [g.clone() for g in backend.slots[k].acc]

    # Deliberately wrong objectives (must be detected by the same tolerance).
    total_tokens = sum(n_step.values())
    wrong_global = {k: direct_reference(host, adapters[k], data[k], dev, denominator=total_tokens) for k in JOBS}
    rep = {}
    for k in JOBS:
        halves = [direct_reference(host, adapters[k], data[k][p::2], dev) for p in (0, 1) if data[k][p::2]]
        mean_of_means = [sum(h[i] for h in halves) / len(halves) for i in range(len(halves[0]))]
        dropped = direct_reference(host, adapters[k], data[k][:-1], dev, denominator=n_step[k])
        rep[k] = {
            "shared_vs_ref": rel(ref[k], shared[k]),
            "split_scaled_vs_ref": rel(ref[k], split[k]),
            "global_denominator": rel(ref[k], wrong_global[k]),
            "mean_of_means": rel(ref[k], mean_of_means),
            "dropped_row": rel(ref[k], dropped),
        }
    print("\n[shared-fp32] " + json.dumps(rep))
    for k in JOBS:
        assert rep[k]["shared_vs_ref"] < RTOL, k
        assert rep[k]["split_scaled_vs_ref"] < RTOL, k
        assert rep[k]["global_denominator"] > 2e-2, k
        assert rep[k]["dropped_row"] > 2e-2, k
    # Mean of means equals the truth only if both halves have equal token counts.
    assert any(rep[k]["mean_of_means"] > 2e-2 for k in JOBS)


def test_non_finite_job_cannot_change_a_neighbours_gradient():
    import torch

    from src.engine.shared_backend import TorchSharedBackend
    from src.engine.shared_core import PassInput, SegmentInput
    from src.engine.trainer import OptimConfig

    dev = torch.device("cuda:0")
    model, host, adapters, data = setup(dev)
    backend = TorchSharedBackend(host, dev, pad_id=0, amp=False)
    for k, ad in adapters.items():
        backend.add_slot(k, ad, OptimConfig(lr=1e-4))
    n_step = {k: sum(r.n_targets for r in data[k]) for k in JOBS}

    def run(scale_b):
        segs = tuple(SegmentInput(k, tuple(data[k]), scale_b if k == "b" else 1.0, n_step[k]) for k in JOBS)
        out = backend.run_pass(PassInput(segs, max(r.length for s in segs for r in s.rows)))
        staged = {k: [g.clone() for g in backend.slots[k].staged] for k in JOBS}
        backend.abort_pass()
        return out, staged

    clean_out, clean = run(1.0)
    bad_out, bad = run(float("inf"))  # job b's backward is inf * grad: its contribution is non-finite
    assert not bad_out["b"].grad_finite and clean_out["b"].grad_finite
    worst = max(float((x - y).abs().max()) for k in JOBS if k != "b" for x, y in zip(clean[k], bad[k]))
    print(f"\n[nonfinite-isolation] max neighbour diff={worst:.3e}")
    assert worst == 0.0
    for k in JOBS:
        if k != "b":
            assert bad_out[k].grad_finite and bad_out[k].loss_sum == clean_out[k].loss_sum
    assert all(s.staged is None and s.acc is None for s in backend.slots.values())
    assert all(p.grad is None for ad in adapters.values() for p in ad.parameters())


def test_base_model_untouched_by_shared_training():
    import torch

    from src.engine.batching import StepPlan, TrainCursor
    from src.engine.shared_backend import TorchSharedBackend
    from src.engine.shared_core import CoreConfig, ProgressState, SharedTrainerCore
    from src.engine.trainer import OptimConfig

    dev = torch.device("cuda:0")
    model, host, adapters, data = setup(dev, perturb=False)
    before = [p.detach().clone() for p in model.parameters()]
    backend = TorchSharedBackend(host, dev, pad_id=0, amp=False)
    core = SharedTrainerCore(backend, CoreConfig(token_budget=64, min_retry_budget=16))
    for k, ad in adapters.items():
        backend.add_slot(k, ad, OptimConfig(lr=1e-2))
        core.add_job(k, data[k], ProgressState(StepPlan(len(data[k]), 2, 2, 0), TrainCursor(), 1.0), lambda *_: None)
    moved_a = [p.detach().clone() for p in adapters["a"].parameters()]
    while len(core):
        rep = core.run_pass()
        assert not rep.failed
        for k in rep.finished:
            core.remove(k)
    assert host.is_clean
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(moved_a, adapters["a"].parameters()))
    assert core.stats.multi_job_passes > 0
