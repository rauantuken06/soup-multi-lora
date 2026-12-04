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

Status: **implemented, CPU-tested, and GPU-validated on Kaggle 2 x T4 (with local test-only fixes; see below).** The official harness has not been run and no score exists. The default profile stays `stable` (Phase 2 engine) until an official baseline exists.

Implemented:
- Shared engine: planner, routing, transactional core, torch backend, routed LoRA hooks, sessions, `SharedGpuEngine`, memory model, profiles and validation.
- Phase 4: pool admission (slots, fast extra slot, memory, balancing), least-slack pool order, adaptive estimator, `PoolWorker` with continuous admission and recovery, shared preemption (off by default), scheduling metrics.
- Kaggle notebook `notebooks/phase3_phase4_validation.ipynb` (generator `make_phase3_phase4_validation.py`), 14 stages, plus the controlled comparison `tests/gpu/test_engine_comparison.py`.

CPU-tested (local, no CUDA): **481 passed, 27 GPU tests deselected (not run)** at implementation time; 482 at the tested commit; 492 after the finalization fixes. This includes exact rational-arithmetic tests of the shared core (per-job normalization, accumulation, remainder steps, epochs, overflow under both policies, NaN, OOM, fallback, commit failures, detach/resume, randomized fault injection), the planner and routing, the memory model and config, pool scheduling (24+ scenarios, including a discrete-event two-GPU simulation) and API flows with the real session over an exact fake backend.

GPU tests: `tests/gpu/test_shared_math.py` (4), `tests/gpu/test_shared_engine.py` (10), `tests/gpu/test_shared_scheduler_gpu.py` (2) and `tests/gpu/test_engine_comparison.py` (1), plus the 10 Phase 2 GPU tests as regression. Results are in the next section.

Reviewed: four independent review passes (numerical, isolation/concurrency, memory/recovery, performance). Findings and fixes are in `docs/phase3_phase4_plan.md`.

Not yet done: calibration of the memory constant and the estimator; choice of the default profile; official harness run (no score exists).

## Phases 3 and 4: GPU validation (Kaggle, 2026-12-04)

Raw stage results: `docs/evidence/phase34_results.json`, written by `notebooks/phase3_phase4_validation.ipynb`.

### Environment
- 2 x Tesla T4, 15360 MiB each (14.56 GiB usable), driver 580.
- Python 3.13, PyTorch 2.11.0+cu130, CUDA 13.0, Transformers 5.24.1, PEFT 0.22.0, soup-cli 0.78.0.
- Tested base commit `7602b6ab2b87c517c780dd07ea26b3caa25fd3fe`.

**Plus local test-only fixes.** The unmodified commit did not pass every stage. Two test components polled with the client `job_id` instead of the server-generated one: the comparison test's driver, and the notebook's HTTP smoke cell. Both were patched locally for the run and are now fixed in the repository (see "Test-only bugs fixed" below). No production code was changed for the run.

### Stage results (all stages passed; none missing)
Stages overlap: the same test can run in several stages, so their counts are not unique tests and must not be summed.

| Stage | Content | Result |
|---|---|---|
| 5 | Single-LoRA regression (Phase 2 tests) | 10 passed |
| 6 | Multi-LoRA engine | 9 passed |
| 7 | Same-GPU isolation | 5 passed |
| 8 | Loss/gradient diagnostics | 5 passed |
| 9 | Overflow, memory, OOM recovery | 3 passed |
| 10 | Scheduler on 2 GPUs | 2 passed |
| 11 | HTTP smoke via `run.sh`, `conservative-shared` | 7/7 jobs done, 94/94 optimizer steps, 7 valid two-file PEFT archives, 16.5 s wall; readiness with a cached model 12.1 s (budget 300 s) |
| 12 | Single-vs-shared comparison (run 1) | 1 passed in 180.99 s |
| 13 | Full `tests/gpu` (includes comparison run 2) | 27 passed, 1 warning, 329.32 s |

CPU suite before the run: 482 passed, 27 deselected.

### Isolation (same GPU)
- Garbage neighbour: validation-loss delta −0.001809 (tolerance 0.03).
- Canary: base loss 6.8011 → trained adapter 1.1800. A neighbour trained with vs without A: 4.8958 vs 4.8955 (diff ≈ 0.0003).
- Overflowing neighbour: neighbour parameter difference 0. Non-finite neighbour: 0.

### Numerical correctness
- Synthetic FP32 model (4 jobs): max relative gradient error of the shared pass vs the per-job reference ≈ 2.064e-7. The deliberately wrong normalizations the test checks are far off: a global denominator gives 0.63–0.88 relative error, a dropped row 0.34–0.85. A mean of microbatch means gives 0.057–1.02 where the microbatches differ in token count (it equals the reference for a job whose microbatches are equal).
- Lone job in the shared engine vs the Phase 2 trainer: adapter difference 0, max loss relative difference 7.0e-8 (8 steps).
- PEFT loads a shared-engine export: max |PEFT − ours| = 0.
- Routed forward vs each adapter alone: max diff 7.2e-7.

### Memory
- Two heavy adapters at once (each: bs 16, len 1024, r 64, all 7 targets): peak allocated 10.25–10.26 GiB, peak reserved 10.86–10.88 GiB. Model estimate without margin 10.63 GiB (with the 1.5 GiB margin: 12.13 GiB). Base 1.13 GiB.
- OOM recovery test: 3 OOM events handled, effective token budget reduced to 1794, training continued.
- Phase 2 worst case (one adapter) re-measured: 9.42 GiB peak.

### Scheduler (dynamic mixed workload, 2 GPUs, `conservative-shared`)
- 10/10 jobs done in 16.5 s: 5 jobs and 102 logical optimizer steps per GPU.
- Fast jobs finished 4.5–4.9 s after scenario start; batch jobs 14.2–15.9 s.
- Fast admission delay mean 0.103 s (stage 10) and 0.091 s (stage 13).
- No failed jobs or worker errors.
- Memory-pressure admission ran jobs alone (deferrals: memory 2, balance 1; max 1 job per pass).

The stage-11 statistics block in the evidence file is cumulative since service start (the cell ran several times). Only its per-job results are a single-run measurement.

### Performance comparison (identical synthetic workloads; wall time in seconds)

| Workload | Run 1 Single | Run 1 Shared-2 | Run 1 Shared-4 | Run 2 Single | Run 2 Shared-2 | Run 2 Shared-4 |
|---|---:|---:|---:|---:|---:|---:|
| Two adapters | 3.950 | 4.212 | 4.215 | 3.705 | 4.090 | 4.061 |
| Four adapters | 10.537 | 9.935 | 9.990 | 10.897 | 9.846 | 9.427 |
| Heterogeneous | 13.297 | 19.752 | 10.681 | 13.002 | 19.893 | 10.898 |
| Dynamic admission | 15.622 | 13.931 | 13.368 | 14.878 | 13.795 | 14.054 |

- Pass reduction (controlled): 48 solo passes in 8.32 s vs 12 shared passes in 3.50 s (run 1); 8.40 s vs 3.60 s (run 2).
- Shared-4 beat single on 3 of 4 workloads in both runs. Shared-2 was slower than single on two adapters (the two jobs went to different GPUs, so nothing was shared) and much slower on the heterogeneous workload.
- Heterogeneous padding ratio per GPU: shared-2 27.47% and 43.09%; shared-4 1.68% and 12.03% (same in both runs). Excess padding is a plausible bottleneck for shared-2 there, not a proven sole cause.
- Max |validation-loss delta| vs our own single engine: run 1 shared-2 0.022451, shared-4 0.013007; run 2 shared-2 0.06205, shared-4 0.049236. These are local comparisons, not official quality results, and the same workload varied between runs.
- The measured "shared-4" mode set only `max_active_adapters=4` and `fast_extra_slots=1`, so it ran with `balance_margin_s=5.0`. The `experimental` profile sets 2.0. The comparison test now applies each profile's full values.
- `peak_reserved_gib` in the comparison is not per workload: reserved memory carries over between workloads (run 2 shows about 10.05 GiB everywhere).

### Test-only bugs fixed after the run
- `tests/gpu/test_engine_comparison.py` polled `/v1/jobs/{client job_id}` and downloaded adapters by client ID. The service generates its own `job_id`, so those requests return 404. It now uses `tests/http_driver.py`, which keeps the client ID only as a local key, checks every HTTP status before reading fields, and fails fast on 404.
- `notebooks/make_phase3_phase4_validation.py` (smoke cell 11b) had the same bug. It now uses a self-contained `drive_jobs_http` driver with submission progress, bounded polling and fail-fast status checks. Its statistics are reported as deltas for this run, next to the cumulative totals.
- Audit: `tests/gpu/test_shared_scheduler_gpu.py` and `notebooks/make_phase2_smoke.py` already used server IDs. The scheduler test now also checks HTTP status codes before reading fields, and so does `tests/helpers.wait_for_status`.
- Regression tests: `tests/test_http_drivers.py` runs both drivers against the real app, where server IDs always differ from client IDs. It covers fail-fast on 404, duplicate client IDs, a bad POST, and generated-notebook consistency for all three notebooks.

### Not yet done
- The official harness (`run_stand.sh`) has not been run, so there is no score. The notebook `notebooks/harness_run.ipynb` is prepared for it.
- Phase 5 optimizations are planned in `docs/phase5_backlog.md`. None is implemented.
