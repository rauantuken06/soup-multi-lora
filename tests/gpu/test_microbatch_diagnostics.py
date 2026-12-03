"""Microbatch-equivalence diagnostics (Kaggle T4 only).

Replaces the former ``test_microbatch_split_does_not_change_the_step``, which
compared final adapters after a single AdamW step with tolerance
``0.05 * max|B|``. That criterion cannot work:

* on step 1 bias-corrected AdamW moves every element by ``lr*g/(|g|+eps)``,
  i.e. ~``±lr`` regardless of |g|, and B starts at 0, so ``max|B| ~= lr``;
* any element whose gradient sign differs between two fp16 runs (only
  possible where |g| is near zero) then differs by ~``2*lr``, which is 40x
  the old tolerance. Observed on Kaggle: worst = 3.998e-4 ~= 2*lr,
  max|B| = 1.99999966e-4 ~= lr.

What we check instead, per stage, separately for LoRA A and B:
  setup identity -> token counts -> step loss -> unscaled gradients ->
  grad norm -> clipped gradients -> AdamW update (sign-flip analysis),
plus an FP32 control on a small synthetic model, where accumulation must be
exact to rounding and a deliberately wrong accumulation must be detected.

Run alone:  python -m pytest tests/gpu/test_microbatch_diagnostics.py --run-gpu -v -s
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from tests.gpu.test_cuda_engine import examples, make

pytestmark = pytest.mark.gpu

BIG, SMALL = 4096, 64  # one microbatch vs. one row per microbatch
FP16_GRAD_RTOL = 2e-2  # fp16 noise ~1e-3; dropping 1 of 16 rows alone gives ~6e-2
FP32_GRAD_RTOL = 1e-5


# ------------------------------------------------------------------ helpers
def grads_until_finite(trainer, st, indices, budget):
    """accumulate_gradients with the production overflow back-off (no step taken)."""
    for _ in range(40):
        g = trainer.accumulate_gradients(st, indices, budget)
        if math.isfinite(g.norm.item()):
            return g
        st.loss_scale *= 0.5
    raise AssertionError("gradients never became finite")


def grad_groups(st):
    import torch

    out = {"A": [], "B": []}
    for a, b in st.adapter.weights.values():
        out["A"].append(a.grad.detach().clone() if a.grad is not None else torch.zeros_like(a))
        out["B"].append(b.grad.detach().clone() if b.grad is not None else torch.zeros_like(b))
    return out


def param_groups(st):
    return {"A": [a.detach().clone() for a, _ in st.adapter.weights.values()],
            "B": [b.detach().clone() for _, b in st.adapter.weights.values()]}


def compare(x: list, y: list) -> dict:
    """Absolute and relative (Frobenius) error plus sign-flip analysis."""
    import torch

    d2 = sum(float(((a.double() - b.double()) ** 2).sum()) for a, b in zip(x, y))
    n2 = sum(float((a.double() ** 2).sum()) for a in x)
    max_abs = max(float((a - b).abs().max()) for a, b in zip(x, y))
    max_ref = max(float(a.abs().max()) for a in x)
    flips, total, flip_mag = 0, 0, 0.0
    for a, b in zip(x, y):
        m = (torch.sign(a) * torch.sign(b)) < 0
        flips += int(m.sum())
        total += a.numel()
        if m.any():
            flip_mag = max(flip_mag, float(a[m].abs().max()))
    return {
        "max_abs": max_abs,
        "rel": math.sqrt(d2) / math.sqrt(n2) if n2 > 0 else (0.0 if d2 == 0 else math.inf),
        "max_ref": max_ref,
        "sign_flips": flips,
        "flip_fraction": flips / total if total else 0.0,
        "max_flipped_rel_magnitude": flip_mag / max_ref if max_ref > 0 else 0.0,
    }


def perturb_b(st, seed: int, std: float = 1e-3):
    """Identical non-zero B in a state (so dL/dA != 0); deterministic per seed."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    for _, b in st.adapter.weights.values():
        b.data.copy_((torch.randn(b.shape, generator=gen) * std).to(b.device))


def diagnose_pair(rt, perturb: bool) -> dict:
    """Same logical step on two identical states, different microbatch split."""
    import torch

    tr = rt.trainer
    ex = examples(16, "Q: ")
    job_a = make(4, n=16, bs=16, max_len=256, ex=ex)
    job_b = make(5, n=16, bs=16, max_len=256, ex=ex)
    # Setup identity: the jobs may differ only in identifiers.
    assert job_a.train == job_b.train and job_a.lora == job_b.lora
    assert job_a.examples == job_b.examples and job_a.total_steps == job_b.total_steps == 1
    sa, sb = rt.new_job_state(job_a), rt.new_job_state(job_b)
    for (na, (a1, b1)), (nb, (a2, b2)) in zip(sa.adapter.weights.items(), sb.adapter.weights.items()):
        assert na == nb and torch.equal(a1, a2) and torch.equal(b1, b2), "initial LoRA weights differ"
    assert sa.plan.orders == sb.plan.orders and sa.encoded == sb.encoded
    if perturb:
        perturb_b(sa, 99)
        perturb_b(sb, 99)
    idx = sa.plan.step_indices(sa.cursor)
    assert idx == sb.plan.step_indices(sb.cursor)

    with rt.host.attached(sa.adapter):
        ga = grads_until_finite(tr, sa, idx, BIG)
    with rt.host.attached(sb.adapter):
        gb = grads_until_finite(tr, sb, idx, SMALL)
    rep = {
        "perturbed_B": perturb,
        "microbatches": [ga.n_microbatches, gb.n_microbatches],
        "n_targets": [ga.n_targets, gb.n_targets],
        "loss": [float(ga.loss_sum) / ga.n_targets, float(gb.loss_sum) / gb.n_targets],
        "norm": [float(ga.norm), float(gb.norm)],
        "loss_scale": [sa.loss_scale, sb.loss_scale],
    }
    rep["loss_rel"] = abs(rep["loss"][0] - rep["loss"][1]) / abs(rep["loss"][0])
    rep["norm_rel"] = abs(rep["norm"][0] - rep["norm"][1]) / rep["norm"][0]
    g1, g2 = grad_groups(sa), grad_groups(sb)
    rep["grad"] = {k: compare(g1[k], g2[k]) for k in ("A", "B")}

    for st, g in ((sa, ga), (sb, gb)):
        torch.nn.utils.clip_grads_with_norm_(st.adapter.parameters(), 1.0, g.norm, foreach=True)
    c1, c2 = grad_groups(sa), grad_groups(sb)
    rep["clipped"] = {k: compare(c1[k], c2[k]) for k in ("A", "B")}

    p1, p2 = param_groups(sa), param_groups(sb)
    sa.optimizer.step()
    sb.optimizer.step()
    q1, q2 = param_groups(sa), param_groups(sb)
    upd1 = {k: [n - o for n, o in zip(q1[k], p1[k])] for k in ("A", "B")}
    upd2 = {k: [n - o for n, o in zip(q2[k], p2[k])] for k in ("A", "B")}
    rep["adam_update"] = {k: compare(upd1[k], upd2[k]) for k in ("A", "B")}
    rep["lr"] = job_a.train.lr
    return rep


# ------------------------------------------------------------------ real model, fp16
@pytest.mark.parametrize("perturb", [False, True], ids=["init_B0", "nonzero_B"])
def test_microbatch_split_gradient_equivalence_fp16(runtimes, perturb):
    rt = runtimes["cuda:0"]
    rep = diagnose_pair(rt, perturb)
    print("\n[microbatch-diag] " + json.dumps(rep, default=float))
    assert rep["microbatches"][0] == 1 and rep["microbatches"][1] == 16
    assert rep["n_targets"][0] == rep["n_targets"][1]
    assert rep["loss_rel"] < 1e-3
    assert rep["norm_rel"] < 1e-2
    groups = ("A", "B") if perturb else ("B",)
    if not perturb:  # B = 0  =>  dL/dA = 0 exactly; A cannot move on step 1
        assert rep["grad"]["A"]["max_abs"] == 0.0
    for k in groups:
        assert rep["grad"][k]["rel"] < FP16_GRAD_RTOL, k
        assert rep["clipped"][k]["rel"] < FP16_GRAD_RTOL, k
        # AdamW step 1 is ~lr*sign(g): disagreements may only come from sign flips of
        # near-zero gradient elements, and are bounded by 2*lr.
        upd = rep["adam_update"][k]
        assert upd["max_abs"] <= 2 * rep["lr"] * (1 + 1e-3), k
        assert rep["grad"][k]["flip_fraction"] < 1e-2, k
        assert rep["grad"][k]["max_flipped_rel_magnitude"] < 1e-2, k


# ------------------------------------------------------------------ fp32 control
def _tiny_lm(vocab=64, d=32, layers=2, seed=0):
    import torch
    from torch import nn

    torch_gen = torch.Generator().manual_seed(seed)

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(d, d)
            self.v_proj = nn.Linear(d, d)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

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
                h = h + torch.tanh(layer.self_attn.q_proj(h)) * layer.self_attn.v_proj(h)
                h = torch.cumsum(h * m, 1) / torch.cumsum(m, 1).clamp(min=1.0)  # causal, padding-aware
            return SimpleNamespace(logits=self.lm_head(h))

    model = TinyLM()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=torch_gen) * 0.3)
    return model


def _synthetic_encoded(n=12, vocab=64, seed=3):
    import random

    from src.engine.formatting import IGNORE_INDEX, EncodedExample

    rng = random.Random(seed)
    out = []
    for _ in range(n):
        length = rng.randint(6, 60)
        prompt = rng.randint(2, length - 3)  # very different supervised-token counts
        ids = tuple(rng.randrange(1, vocab) for _ in range(length))
        labels = tuple([IGNORE_INDEX] * prompt + list(ids[prompt:]))
        out.append(EncodedExample(ids, labels))
    return out


def test_accumulation_exact_in_fp32_control():
    import torch

    from src.engine.lora import LoraAdapter, LoraHost, find_target_modules
    from src.engine.trainer import OptimConfig, Trainer, new_state

    dev = torch.device("cuda:0")
    model = _tiny_lm().to(dev).requires_grad_(False)
    host = LoraHost(model)
    tr = Trainer(host, dev, pad_id=0, micro_token_budget=BIG, amp=False)
    enc = _synthetic_encoded()

    def fresh():
        ad = LoraAdapter(find_target_modules(model, ["q_proj", "v_proj"]), 4, 8, 7, dev)
        st = new_state(ad, enc, batch_size=len(enc), epochs=1, seed=7, cfg=OptimConfig(lr=2e-4, init_loss_scale=1.0))
        perturb_b(st, 5, std=0.1)
        return st

    def grads(budget):
        st = fresh()
        with host.attached(st.adapter):
            g = tr.accumulate_gradients(st, list(range(len(enc))), budget)
        return grad_groups(st), g

    full, g_full = grads(BIG)
    one_row, g_rows = grads(1)  # every row is its own microbatch
    assert g_rows.n_microbatches == len(enc) and g_full.n_microbatches == 1

    # Independent reference: plain autograd on the full token-mean loss, no microbatching.
    st = fresh()
    with host.attached(st.adapter):
        st.optimizer.zero_grad(set_to_none=True)
        (tr._ce_sum(enc) / sum(e.n_targets for e in enc)).backward()
    direct = grad_groups(st)

    # Deliberately wrong: mean of per-microbatch means (the bug the engine must avoid).
    st = fresh()
    with host.attached(st.adapter):
        st.optimizer.zero_grad(set_to_none=True)
        for e in enc:
            (tr._ce_sum([e]) / (e.n_targets * len(enc))).backward()
    naive = grad_groups(st)

    # Deliberately wrong: the largest microbatch (most supervised tokens) dropped.
    st = fresh()
    with host.attached(st.adapter):
        st.optimizer.zero_grad(set_to_none=True)
        n = sum(e.n_targets for e in enc)
        biggest = max(range(len(enc)), key=lambda i: enc[i].n_targets)
        for i, e in enumerate(enc):
            if i != biggest:
                (tr._ce_sum([e]) / n).backward()
    dropped = grad_groups(st)

    rep = {}
    for k in ("A", "B"):
        rep[k] = {
            "split_vs_full": compare(full[k], one_row[k])["rel"],
            "full_vs_direct": compare(direct[k], full[k])["rel"],
            "naive_mean_of_means": compare(direct[k], naive[k])["rel"],
            "dropped_microbatch": compare(direct[k], dropped[k])["rel"],
        }
    print("\n[fp32-control] " + json.dumps(rep))
    for k in ("A", "B"):
        assert rep[k]["split_vs_full"] < FP32_GRAD_RTOL
        assert rep[k]["full_vs_direct"] < FP32_GRAD_RTOL
        # The checks used on the fp16 model would catch these real errors.
        assert rep[k]["naive_mean_of_means"] > FP16_GRAD_RTOL
        assert rep[k]["dropped_microbatch"] > FP16_GRAD_RTOL
