# Progress log

## Phase 1: Backend foundation (2026-12-03)

Status: **complete (CPU-only)**, merged to `main` through PR #1.

- Implemented the API contract, validation (always 400), uniform-404 bearer auth, the 409 response for adapters that are not ready, and `/v1/stats` readiness gating.
- Implemented the thread-safe job model and registry, the two-tier deterministic scheduler with anti-starvation and a preemption hook, the worker pool, and atomic tar packaging.
- CPU test suite: 144 passed.

## Phase 2: Single-LoRA GPU engine (2026-12-03), branch `feat/single-lora-engine`

Status: **implemented; Kaggle results are in the "GPU validation" section below.**

Implemented:
- A persistent frozen FP16 Qwen3-0.6B per GPU with an explicit device, SDPA attention, warmup before readiness, and a base-weight fingerprint.
- Formatting and labels through soup-cli 0.78.0's own functions (as the harness does). A row with no target fails the job, as `soup train` does.
- Exact step plan (remainder step, seeded per-job order), microbatches of at most 2048 padded tokens, and token-weighted gradient accumulation.
- FP32 LoRA through forward hooks (always detached), PEFT default initialization from a per-job generator, AdamW per spec, per-adapter clipping, loss scaling that recomputes overflowed steps, and a hard failure on a non-finite loss.
- PEFT-compatible export (keys, shapes, config) into the existing atomic tar exporter.
- `GpuTrainingEngine`: ready only when both GPUs are up; device routing; a paused-state store. Exact pause/resume is implemented but **disabled by default** (`SOUP_ENGINE_PREEMPTION=0`).
- `run.sh`: pinned install, removal of torchao, model download, offline mode, uvicorn. `requirements-gpu.txt` added.
- `notebooks/phase2_smoke.ipynb`: an end-to-end Kaggle smoke test plus a `soup train` reference comparison and the GPU tests.

Locally verified (CPU, no torch):
- `python -m pytest`: **294 passed, 8 deselected** (GPU tests). That is the 144 Phase 1 tests plus 150 new ones.
- `py_compile` of every torch module and GPU test; `bash -n run.sh`; notebook JSON and code cells parse.

Not verified (needs Kaggle T4 x2):
- That the dependency pins install together with Kaggle's torch, and that startup fits within 300 s.
- That training runs on T4, step and loss reporting, memory headroom at bs16 / len1024 / r64 / all-linear.
- That PEFT can load the exports, PEFT-vs-training logits agreement, and the quality delta versus the `soup train` reference.
- Pause/resume equivalence and cross-GPU isolation under concurrency.

Merged to `main` through PR #2 (CPU-validated at the time).

## Phase 2 GPU validation (2026-12-03), branch `test/single-lora-gpu-validation`

Status: **GPU validation complete.** The smoke test passed, and after the microbatch test was redesigned the full GPU regression suite passed on Kaggle (10/10, see "Final full GPU regression" below). The official full harness (`run_stand.sh`) has **not** been run, and no competition score exists.

### Environment (measured on Kaggle)
2 x Tesla T4, PyTorch 2.11.0+cu130, CUDA 13.0.

### Confirmed smoke-test behavior (`notebooks/phase2_smoke.ipynb`)
- Startup to `/v1/stats` 200 took 46.3 s on the first observed run and 34 s on the second (limit 300 s). Cache conditions may have differed between the runs.
- All 4 jobs finished `done` with correct step counts. Both GPUs trained two jobs each. There were 2 fp16 overflow retries on cuda:1, and all 55 optimizer steps were applied.

| Job | Steps | Training loss (last step) | Service seconds |
|---|---:|---:|---:|
| p2-a | 8/8 | 1.59722269 | 4.40651226 |
| p2-b | 20/20 | 2.78237844 | 3.88622379 |
| p2-c | 24/24 | 1.42658842 | 17.26645350 |
| p2-d | 3/3 | 4.50287533 | 5.66302943 |

- All 4 tars contained exactly `adapter_config.json` and `adapter_model.safetensors`, and all 4 adapters were evaluated with PEFT through the harness's `eval_worker`.

| Job | Our val loss | Base loss | Reference (`soup train`) loss | Delta |
|---|---:|---:|---:|---:|
| p2-a | 1.1250711229 | 3.1050211104 | 1.1172673150 | +0.00780380794 |
| p2-b | 2.4143351904 | 3.3875498273 | not measured | |
| p2-c | 0.8527238509 | 1.8377726065 | 0.8529710706 | −0.00024721972 |
| p2-d | 2.8991129484 | 3.1378455677 | not measured | |

The mean delta over the 2 compared jobs was +0.00377829411. That is within the harness gates (scenario mean ≤ +0.01, per adapter ≤ +0.10) **on this 2-job smoke test only**. It is not a harness result.

### Confirmed GPU integration behavior (`tests/gpu`, 7 passed / 1 failed, 15 warnings, 43.64 s)
- PEFT export: max|peft − ours| = 0.00000 and max|peft − base| = 23.49414. `PeftModel.from_pretrained` reproduces the training-time model exactly.
- Pause/resume: 9 hops, max|straight − resumed| = 0.000e+00.
- Cross-GPU isolation: max|alone − together| = 0.000e+00.
- Worst case (batch 16, max_len 1024, r 64, all-linear): cuda:0 took 8.01 s with a 9.43 GiB peak; cuda:1 took 8.10 s with a 9.44 GiB peak.
- The frozen-base fingerprint was unchanged after training and after an injected failure (both tests passed).

This was the first run, before the redesign. The final run is recorded below.

### Failed in the first run: `test_microbatch_split_does_not_change_the_step`
Observed: worst = 3.9979961e-4, scale = max|B| = 1.99999966e-4. Training took 0.31 s with one microbatch and 2.56 s with one row per microbatch.

Root cause (confirmed by the Kaggle diagnostics below): the **test criterion** was the problem, not a demonstrated engine bug.
- Both jobs had identical seed (1234), examples, LoRA config and step plan, so they differed only in identifiers and microbatch split (now asserted explicitly).
- n = batch_size = 16, so the job is one optimizer step. AdamW's first step moves each element by `lr·g/(|g|+eps)`, which is ≈ ±lr. B starts at 0, so max|B| ≈ lr = 2e-4 (observed 1.99999966e-4).
- A gradient element that changes sign between the two fp16 runs therefore differs by ≈ 2·lr. The observed 3.998e-4 corresponds to a flip at |g| ≈ 2e-5, against a max |g| of ≈ 6e-2. The tolerance of 0.05·max|B| (1e-5) was below the smallest possible nonzero disagreement. `tests/test_adamw_sensitivity.py` reproduces the observed value from the AdamW formula.
- At init B = 0, so dL/dA = 0 exactly and A cannot differ on step 1. The difference must come from B.

Change: the test is replaced by `tests/gpu/test_microbatch_diagnostics.py`. Per stage and per LoRA A/B it checks:
- setup identity;
- token counts;
- step loss (relative error < 1e-3);
- unscaled gradients and clipped gradients (relative Frobenius error < 2e-2);
- grad norm (< 1e-2);
- the AdamW update (|Δ| ≤ 2·lr, sign flips in < 1% of elements and only where |g| < 1e-2·max|g|).

It runs both at init and with B ≠ 0, so A's gradients are covered. An **fp32 control** on a synthetic model requires split and unsplit gradients to agree to < 1e-5, and verifies that two deliberately wrong accumulations (mean of microbatch means; a dropped microbatch) exceed the fp16 tolerance, so the checks can catch real bugs. The production trainer was refactored only to expose `accumulate_gradients` (the clip is now `get_total_norm` followed by `clip_grads_with_norm_`, which is what `clip_grad_norm_` does internally) and an `amp` switch for the fp32 control. No accumulation bug was found in the code.

### Final full GPU regression (Kaggle, 2 x Tesla T4, after the trainer refactor)
- CPU suite: 296 passed.
- `tests/gpu`: **10 passed**, 15 deprecation warnings, 47.95 s.
- Training: 16 steps in 2.51 s, loss 4.1181 → 0.2944. The frozen-base fingerprint was unchanged.
- PEFT export: max|peft − ours| = 0.00000.
- Pause/resume: 9 hops, max parameter difference 0.0.
- Cross-GPU isolation: max|alone − together| = 0.0.
- Worst case (batch 16, max_len 1024, r 64, all-linear): cuda:0 took 7.88 s with a 9.43 GiB peak; cuda:1 took 8.22 s with a 9.44 GiB peak.
- Microbatch diagnostics (`tests/gpu/test_microbatch_diagnostics.py`): **3/3 passed**.

| Measurement (budget 4096 vs 64) | Max observed | Tolerance |
|---|---:|---:|
| Relative step-loss error | 0.0002807842 | 1e-3 |
| Relative gradient error (unscaled and clipped, per LoRA A/B) | 0.005402219 | 2e-2 |
| Relative gradient-norm error | 0.0003093475 | 1e-2 |
| FP32 control, relative error (split vs unsplit) | 2.067259e-7 | 1e-5 |

These results confirm H9 within the tested configurations (see `docs/hypotheses.md`).

### Not yet done
- Official harness (`run_stand.sh`): not run. No competition score exists, and nothing here is a harness result.
- Real-engine preemption stays disabled by default (`SOUP_ENGINE_PREEMPTION`). The resume test passed, but enabling preemption in production is a Phase 4 decision.
- Phase 3 and Phase 4: see below.

## Phases 3 and 4: shared multi-LoRA engine and dynamic scheduling (2026-12-04), branch `feat/multi-lora-engine`

Status: **implemented and CPU-tested; GPU-pending.** Nothing in this section has run on a GPU. The default profile stays `stable` (Phase 2 engine) until the Kaggle notebook passes.

Implemented:
- Shared engine: planner, routing, transactional core, torch backend, routed LoRA hooks, sessions, `SharedGpuEngine`, memory model, profiles and validation.
- Phase 4: pool admission (slots, fast extra slot, memory, balancing), least-slack pool order, adaptive estimator, `PoolWorker` with continuous admission and recovery, shared preemption (off by default), scheduling metrics.
- Kaggle notebook `notebooks/phase3_phase4_validation.ipynb` (generator `make_phase3_phase4_validation.py`), 14 stages, plus the controlled comparison `tests/gpu/test_engine_comparison.py`.

CPU-tested (local, no CUDA): **481 passed, 27 GPU tests deselected (not run)**, about 25 s. This includes exact rational-arithmetic tests of the shared core (per-job normalization, accumulation, remainder steps, epochs, overflow under both policies, NaN, OOM, fallback, commit failures, detach/resume, randomized fault injection), the planner and routing, the memory model and config, pool scheduling (24+ scenarios, including a discrete-event two-GPU simulation) and API flows with the real session over an exact fake backend.

GPU-pending (prepared, not run): `tests/gpu/test_shared_math.py` (4), `tests/gpu/test_shared_engine.py` (10), `tests/gpu/test_shared_scheduler_gpu.py` (2), `tests/gpu/test_engine_comparison.py` (1), plus the 10 Phase 2 GPU tests as regression.

Reviewed: four independent review passes (numerical, isolation/concurrency, memory/recovery, performance). Findings and fixes are in `docs/phase3_phase4_plan.md`.

Not yet done: Kaggle validation of everything above; calibration of the memory constant and the estimator; choice of the default profile; official harness run (no score exists).
