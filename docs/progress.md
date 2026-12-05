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

## Official harness baseline (Kaggle 2 x T4, 2026-12-05; runs by the project owner)

Source: `docs/evidence/official_harness_evidence.zip` (the kit's own `score.md`, `drive/*.json`, `iso/*.json`, service logs), produced with `notebooks/harness_run.ipynb` on branch `feat/multi-lora-engine` (commit `f72bf08`). Numbers below are copied from the kit's outputs.

| Profile | Score | Gates | Ratios |
|---|---|---|---|
| `stable` | **1.1746** | all passed | steady 1.2795, burst 1.4221 (43/56 in SLA), hetero 1.1393, tiny 0.9181 |
| `experimental` | **0** | isolation gate failed | raw geometric mean of the ratios ≈ 1.080 |

Findings from the evidence (analysis, not new measurements):
- **Experimental isolation failure.** The evaluator could not read `iso-N1b` and `iso-Pb` (`safetensors` header/size errors) while `/kaggle/working`, which held the kit's results directory, was 100 % full. The service's own final stats show 198/198 jobs done, 0 failed, and `solution.log` has no exception. That is consistent with truncation on the harness side when the disk filled. However, the kit also recorded those two jobs as still `running` at the end of isolation round 2 (round timeout ≈ 1800 s). That part is unexplained. **The root cause is not established.**
- **Experimental first start.** `cuda:1` raised `CUDA driver error: operation not permitted` inside `model.to` during the parallel two-GPU bring-up. The service then stayed at 503 until the kit's 5-minute readiness limit.
- **Burst.** 50 batch jobs arrive at t = 0 with a 360 s SLA. FIFO order (Phases 2-4) put 37 of them in SLA in the stable run.
  - Replaying the stable run's per-job durations (`drive.json`) in shortest-first order gives 42/50. That is a **projection** with perfect estimates, not a measurement.
- **Experimental slowdown** (single run): padding 38 %, batch admission delay mean 98 s, 34,159 `slots` deferrals.

## Phase 5: performance and reliability (2026-12-05), branch `feat/phase5-optimization`

**Status: implemented and CPU-tested only.**
- No GPU test of this phase has run, and no official harness run used this code.
- The default profile is still `stable`, unchanged.
- Every Phase 5 behaviour is behind a setting that is off in `stable`, `conservative-shared` and `experimental`. This is checked by `tests/test_phase5_profiles.py`.

### Implemented

**P0: artifact and storage reliability** (`src/adapters/export.py`, `src/adapters/store.py`, `src/workers/completion.py`)

*Validation before publishing.* Every adapter is validated before it is published:
- the config (`peft_type`, `r`, `lora_alpha`, `target_modules`);
- the safetensors header: dtype sizes, offsets that tile the data region exactly, and file size equal to 8 + header + data;
- the LoRA A/B pairs and their ranks.

*Atomic publishing:*
- Free space is checked before writing, with `SOUP_ARTIFACT_RESERVE_MB` held in reserve (default 64).
- The tar is written to a temporary file, then fsynced and re-read to check member sizes and the safetensors header inside it.
- Only then `os.replace` plus a directory fsync.
- Temporary files are removed on every error path. Stale `.*.tmp` files are removed at startup.

*Failure handling:*
- `ENOSPC`/`EDQUOT` → `InsufficientStorage`; other `OSError` → `StorageIOError`; invalid files → `ArtifactInvalid`.
- Every failure marks the job `failed` with that reason. No job stays `running`.
- `/v1/stats.artifacts` counts publications, failures by reason, and free bytes.

*Async export* (`SOUP_ASYNC_EXPORT`, used by the candidates):
- the GPU thread takes a CPU snapshot of the adapter;
- a bounded per-worker writer writes, validates and publishes it, and only then calls `mark_done`;
- on shutdown the queue is drained, and anything left is failed with `ShutdownBeforeExport`.

**P0: CUDA startup reliability** (`src/engine/gpu_engine.py`, `src/engine/runtime.py`, `src/main.py`, `run.sh`)

*In-process startup:*
- `SOUP_STARTUP_MODE=sequential` (now the default for every profile): every CUDA context is created on the startup thread, one device at a time, with a probe kernel.
- Then each device is loaded, warmed up and health-checked in turn: clean hooks, synchronize, base weights unchanged.
- A failed device is closed (references dropped, cache emptied) and retried `SOUP_STARTUP_RETRIES` times (default 2), with backoff, within `SOUP_STARTUP_DEADLINE_S` (default 240 s).
- If any device still fails, the engine is not ready. A one-GPU state is never reported healthy.
- `/v1/stats.engine_stats.startup` reports attempts, seconds and errors per device.

*Process-level retry in `run.sh`:*
- `run.sh` sets `SOUP_EXIT_ON_STARTUP_FAILURE=1`, so a failed startup exits with uvicorn's code 3.
- It then starts a fresh process (fresh CUDA contexts), at most `SOUP_MAX_STARTS` = 3 times.
- One readiness budget (`SOUP_READY_BUDGET_S` = 300 s) counts from the start of `run.sh` and covers install, download, GPU startup and every restart.
- Each attempt receives the remaining time, minus a 20 s margin, as its in-process `SOUP_STARTUP_DEADLINE_S`. No attempt starts with less than 45 s left.
- Signals are forwarded to the child.
- Without the flag (tests, direct uvicorn) the service keeps the Phase 4 behaviour and serves 503.

**P1: answer-only logits (H3; `SOUP_ANSWER_ONLY_LOGITS`)** (`src/engine/supervision.py`, `src/engine/loss.py`)
- The decoder produces hidden states. Only the supervised positions (`row * width + t - 1` where `labels[t] != -100`, the same set and order as the reference mask) go through `lm_head`, followed by an FP32 cross-entropy summed per segment.
- The full-logits path is kept unchanged as the reference and default (`full_logits_ce`).
- Used by both the single trainer and the shared backend.

**P1: adaptive single/shared execution (`SOUP_SHARE_POLICY=adaptive`)** (`src/engine/shared_plan.py`, `src/engine/shared_core.py`, `src/workers/pool_worker.py`, `src/scheduler/scheduler.py`)

*Planner:*
- Pass cost is modelled as `overhead + rows x width` padded tokens.
- A follower row joins a pass only if the cost stays within `(1 + SOUP_SHARE_MAX_LEADER_SLOWDOWN)` times the leader's own cost (default 0.5).
- The overhead is learned online from measured pass times (exponentially weighted least squares; `SOUP_PASS_COST_LEARNING`), starting from the prior `SOUP_PASS_OVERHEAD_TOKENS` (default 1024).

*Admission:*
- A batch job whose step exceeds `SOUP_SHARE_MAX_STEP_TOKENS` (default 1024 tokens) does not join a busy pool.
- Later batch jobs do not overtake it, so its GPU drains and it runs alone.

*Supporting changes:*
- Single-segment fast path (`SOUP_SINGLE_SEGMENT_FAST_PATH`): a one-job pass uses the plain Phase 2 hook instead of routing.
- Starvation guard: a job idle for `SOUP_STARVATION_PASSES` passes (default 64) leads the next pass.
- Counters: share-rejected rows, single-job passes, padding amplification, starvation promotions, learned overhead.

**P1: burst ordering (`SOUP_BATCH_ORDER=deadline_count`)** (`src/scheduler/ordering.py`)
- Moore-Hodgson ordering over batch jobs, extended to m GPUs. It maximizes the number of jobs that meet their deadline; with equal deadlines it runs the shortest first.
- Running work counts as committed capacity.
- Jobs waiting longer than `SOUP_MAX_QUEUE_WAIT_S` (default 900 s) go first.
- Fast jobs keep priority.
- The single engine calibrates the estimator only under this order. `edf` (Phase 4) is unchanged.

**Instrumentation:** `SOUP_PROFILE_TIMING` turns on CUDA-event timing of the forward, `lm_head`/CE, backward, unscale/norm and optimizer phases. It is for development only, because it synchronizes. Its output appears in `/v1/stats.engine_stats.devices.*.timing_ms`.

**Candidate profiles** (none validated; none is the default):

| Profile | Contents |
|---|---|
| `optimized-single` | `stable` + answer-only logits + `deadline_count` + async export |
| `optimized-shared` | `experimental` + the same + single-segment fast path |
| `adaptive-hybrid` | `optimized-shared` + `share_policy=adaptive` |

### Tests
- **CPU:** `python -m pytest`: **659 passed, 35 deselected** (the GPU tests), on Windows with Python 3.10 and the local `.venv`.
- **New CPU test files:**
  - `test_artifact_reliability.py` (truncation, layout, ENOSPC at write/fsync/replace, EIO, concurrent exports, disk full through the service, interrupted serialization, async drain);
  - `test_startup.py`; `test_run_sh.py` (needs bash);
  - `test_supervision.py`; `test_ordering.py` (brute-force optimality on one machine; a synthetic burst simulation); `test_adaptive.py`;
  - `test_phase5_profiles.py`; `test_harness_notebook.py`.
- **GPU (written, not run):** `tests/gpu/test_phase5.py`, 8 tests, covering:
  - answer-only vs full logits (FP32 control including a shifted-position negative control; Qwen FP16 step loss, gradients, AdamW update, memory; a 12-step run);
  - shared answer-only and fast path vs reference (FP32);
  - deferred vs synchronous export;
  - phase timing;
  - sequential startup and stop;
  - a four-profile A/B over HTTP.

  Also: `LoadedRuntime` in `tests/gpu/test_shared_scheduler_gpu.py` gained a no-op `close()`, because `engine.stop()` now closes runtimes and must not close the shared session fixture.
- **Notebooks:**
  - `notebooks/phase5_validation.ipynb` (13 stages, generated by `make_phase5_validation.py`).
  - `notebooks/harness_run.ipynb` now:
    - writes raw kit outputs to `/tmp/harness-raw`;
    - checks free space before each run;
    - keeps compact evidence (no adapters) plus a zip;
    - never copies previous runs;
    - deletes only path-checked run directories;
    - records the commit, configuration and versions, and marks incomplete runs.

### Not yet done
- No Phase 5 GPU test has run, and no Phase 5 profile has an official score. Speed, memory and score effects are unknown until `phase5_validation.ipynb` and `harness_run.ipynb` run on Kaggle.
- Not implemented from the backlog:
  - length-aware/heterogeneous padding control beyond the adaptive share limit (H4);
  - routing-overhead reduction beyond the fast path;
  - memory-model recalibration;
  - adaptive token budget;
  - fused AdamW (H5).

  No measurement justified any of them yet.
- The experimental isolation failure's "still running" observation is unexplained. The storage fixes remove the confirmed disk-full mechanism, not necessarily that one.

### Pre-GPU audit (2026-12-05; CPU only, no new optimizations, no threshold changes)

| Check | Finding | Fix |
|---|---|---|
| 300 s readiness budget | The in-process startup deadline (240 s) counted from process start, so time spent in pip and the model download was not deducted, and every restart got a fresh 240 s. | `run.sh` keeps one budget (`SOUP_READY_BUDGET_S` = 300) from script start. Each attempt receives what remains, minus a 20 s margin, as `SOUP_STARTUP_DEADLINE_S`. No attempt starts with less than 45 s left. Tests: `tests/test_run_sh.py`. |
| Disk usage | Job state is in memory only, so archives and staging directories left by an earlier process can never be downloaded. They accumulated in the data dir (default `/tmp/soup-multi-lora`) across restarts and harness runs. | `ArtifactStore.prepare()` removes them at startup (only `*.tar` files and staging subdirectories in its own directories) and counts `orphans_removed`. Both notebooks check that the service data dir is not on `/kaggle/working`. The harness notebook also checks free space there. |
| Interpreter | The notebooks ran pip, pytest and the offline config check with the kernel's `sys.executable`. The harness notebook also required `python` on PATH to be that interpreter. Earlier Kaggle sessions used `/usr/bin/python3` in the kernel, while the GPU stack was in `/usr/local/bin/python`. | One interpreter is chosen in cell 1: the first of `SOUP_PYTHON`, `/usr/local/bin/python`, `python`, `python3`, `sys.executable` that imports torch and sees 2 CUDA devices. It is recorded in the state file and exposed as `python`, `python3` and `pip` through `/tmp/soup-pybin` (first on PATH) and as `PYTHON` for `run.sh`. Every subprocess uses it (test: `tests/test_harness_notebook.py`). |
| Async export: shutdown | `drain()` blocked forever on `put(None)` when the queue was full behind a stuck write. | Bounded `put`. Completions submitted after `drain` run inline. |
| Async export: race | If `drain` failed a job while the writer was marking it done, `_fail` still ran its cleanup and deleted the published archive of a `done` job. | `_fail` cleans up only if it actually made the job `failed`. If `mark_failed` raises `InvalidTransition`, it touches nothing. |
| Async export: callbacks | An exception from `on_done` could escape after the job was already `done`. | The exception is caught and logged. |
| Terminal states | — | New test: training, export and publication failures, in both sync and async mode through the service. Every job ends `done` with a valid tar, or `failed` with 409 on `/adapter`. None is left `queued` or `running`. |
| Isolation stage | The Phase 5 notebook had no isolation stage with dynamic admission and concurrent exports. | `test_isolation_under_dynamic_admission_and_concurrent_exports` for `adaptive-hybrid` and `optimized-shared` covers canary, garbage neighbour, 8 staggered jobs and async exports, and validates every served archive. It is notebook stage 7b. |
| Evidence archive | `docs/evidence/official_harness_evidence.zip`: 433 files (JSON, logs, `score.md`, `ready.txt`); no adapters, tars or weights. | No tokens, credentials, keys, e-mails or personal names found. It contains the public kit dataset path (with the kit publisher's Kaggle username), the kit's SHA-256 values, the reference metrics copied into `state.json`, and the solution commit. Committed unchanged. |

## Phase 5 GPU validation and release candidates (2026-12-05)

**GPU validation:** `notebooks/phase5_validation.ipynb` ran on Kaggle 2 x T4 at commit `c27dba0` with
test-only fixes. Every stage passed:
- CPU suite on Kaggle: 672 passed;
- GPU regression: 26 passed;
- answer-only, fast path, isolation, export, startup and profile A/B stages.

Evidence: `docs/evidence/phase5_evidence.zip`. The test-only fixes are now committed: `8a7337a` (adapter path,
export directories) and `90d56f1` (interpreter shim, commit/pytest parsing). Measured numbers are in
`docs/hypotheses.md` (H3, H21, H23–H25).

**Official runs reported by the project owner** (open seed; raw outputs not in this repo):
- `optimized-single`: geo-mean of ratios 1.293, with the quality gate failed. The old harness notebook
  renamed the live results directory, which explains the failure but does not confirm it (H27).
- `optimized-shared`: 1.128, all gates passed (H26).

**Infrastructure:**
- `notebooks/nb_common.py` holds the shared notebook code: a non-recursive interpreter shim, commit
  normalization and pytest summary parsing.
- `harness_run.ipynb` refuses to touch results while any `run_stand.sh` is alive.
- `notebooks/make_submission.py` builds the brief 5.1 notebook. It runs
  `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out` unchanged and at most once (lock,
  liveness check, re-attach), and sets no `SOUP_*` variable.

**Production default:**
- `PRODUCTION_PROFILE` in `src/core/config.py` is what `run.sh` runs on a clean machine. It is still `stable`
  on this branch.
- Release candidates: `release/adaptive-hybrid` (`acb872d`) and `release/optimized-single` (`4b85163`), each
  with a pinned notebook (`notebooks/submission_*.ipynb`).
- Procedure and decision rule: `docs/submission.md`. Writeup draft: `docs/writeup.md`.

**No scheduler change was made.** The adaptive share policy already keeps large batch steps out of busy pools,
which is what the official data (H26) calls for. A further scheduling change could not be measured before the
deadline, and the only measurement available is one official run per candidate.

**Tests:** `python -m pytest` gives 694 passed and 37 deselected on this branch. Each release commit gives
692 passed and 37 deselected. `git diff --check`, `bash -n run.sh` and `py_compile` are clean.

**Not run:** no official run of `adaptive-hybrid` and no clean rerun of `optimized-single` yet.

## Final submission (2026-12-05)

**Official open-seed run:** Kaggle Notebook Version #3 of `notebooks/submission_adaptive-hybrid.ipynb`, commit
`acb872dc427af70ad7e9e4e79a4516535760aed6` (`release/adaptive-hybrid`, tag `submission-v1`), production profile
`adaptive-hybrid`.
- Score: **1.3268**, with every gate passed: API, quality, isolation, all four scenarios.
- Ratios: steady 1.3465, burst 1.5909, hetero 1.1556, tiny 1.2517.
- Jobs: 176/186 in SLA, all delivered. Ready after 24 s.

These values were reported by the project owner from the notebook output. The output files themselves are not
yet in `docs/evidence/`.

The organizers' hidden-seed scoring run is separate, and its result is unknown.

Development stopped here. `feat/phase5-optimization` keeps `PRODUCTION_PROFILE = "stable"`. The submitted
code is the release commit above, which differs from `7a316a0` only in that constant.

**Consolidation:** `main` merges `feat/phase5-optimization` (code, notebooks, docs) and `release/adaptive-hybrid`
(the validated commit). Its production code (`src/`, `run.sh`, requirements files) is identical to `acb872d`, so
`main`'s production default is `adaptive-hybrid`. `feat/phase5-optimization` itself still has `stable`.
`release/optimized-single` is kept but not merged.
