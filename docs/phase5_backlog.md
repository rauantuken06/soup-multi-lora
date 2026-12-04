# Phase 5 backlog: performance work

## Status (2026-12-05, branch `feat/phase5-optimization`; CPU-tested only, no GPU or official measurement)

| Item | Status |
|---|---|
| Official baseline | Done by the project owner: `stable` 1.1746 (all gates), `experimental` 0 (isolation gate). See `docs/progress.md`. |
| P0 artifact/storage reliability | Implemented (not in the original list; prompted by the experimental isolation failure). |
| P0 CUDA startup reliability | Implemented (prompted by the experimental startup failure). |
| 1. Answer-only logits (H3) | Implemented behind `SOUP_ANSWER_ONLY_LOGITS`; GPU equivalence tests written, not run. |
| 2. Heterogeneous padding (H4) | Partly: the adaptive share limit rejects follower rows that widen a pass beyond the leader-slowdown bound. No length grouping. |
| 3. Single-active-job fast path | Implemented behind `SOUP_SINGLE_SEGMENT_FAST_PATH`. |
| 4. Routing overhead | Not done beyond the fast path (no measurement shows it matters). |
| 5. Memory estimator calibration | Not done (needs GPU measurements). |
| 6. Async export | Implemented behind `SOUP_ASYNC_EXPORT`. |
| 7. Adaptive token budget | Not done (depends on 5). |
| 8. Fused AdamW (H5) | Not done (needs a GPU equality check first). |
| New: burst ordering | Implemented behind `SOUP_BATCH_ORDER=deadline_count`. |
| New: adaptive single/shared execution | Implemented behind `SOUP_SHARE_POLICY=adaptive`. |

The rest of this file is the original plan, kept for its methodology and rollback criteria.


**Rule:** no item here changes production behavior until an **official pre-optimization baseline** exists. That means a complete `run_stand.sh` result for `stable` and for the candidate shared profile, from `notebooks/harness_run.ipynb`. Every item is then measured against that baseline on Kaggle 2 x T4 and recorded in `docs/hypotheses.md`. Each item ships behind a setting that is off by default until measured, so rolling back is one environment variable.

Every item must keep:
- the per-job step semantics, loss normalization and AdamW contract;
- isolation, and the official quality/isolation gates;
- the CPU suite and full `tests/gpu` green.

Evidence used below: `docs/evidence/phase34_results.json` and `docs/progress.md` (Phase 3/4 GPU validation).

## Common methodology

- **Correctness first:**
  - CPU exact tests where the change is torch-free.
  - A GPU equivalence test against the current path: per-job gradients, losses and final adapters within the tolerances already used (FP32 control ≤ 1e-5 relative; fp16 gradients ≤ 2e-2 relative).
  - The isolation stage (garbage, canary, overflow, non-finite).
- **Performance:**
  - `tests/gpu/test_engine_comparison.py` with the change on and off, on the same commit, at least two runs, recording wall time, passes, padding ratio, peak allocated memory, and OOM/overflow events.
  - Then the official harness. A change counts only if the harness score improves, or at least does not regress, with all gates passing.
- **Noise:** the comparison varied by about 3–9% between runs for the same mode, and validation-loss deltas also varied between runs. Report both runs and avoid conclusions from single-digit percentage differences.
- **Rollback:** any gate failure, any isolation regression, quality outside the official tolerances, or a harness score below the baseline means the setting stays off.

## 1. Answer-only LM head and logits (H3)

- **Hypothesis:** computing `lm_head` and cross-entropy only at supervised positions cuts time and memory without changing the loss.
- **Mechanism:**
  - The forward pass now builds full-vocabulary logits (151,936 entries) for every padded position. Each segment then masks them and upcasts to fp32.
  - Gathering the final hidden states at the shifted supervised positions first, then applying `lm_head` and the fp32 CE to those rows only, removes most of the logits memory. Logits are the largest per-token activation term (H13) and about a quarter of forward FLOPs.
  - It also removes one full-size logits-gradient branch per segment.
- **Correctness risks:**
  - Off-by-one in the causal shift.
  - A different fp16 rounding order changes losses at the ULP level.
  - The model call must still not compute logits (`model.model(...)` plus `lm_head` on gathered rows).
  - PEFT and export are unaffected.
- **Benchmark:**
  - Per-job loss and gradients vs the current path: equal within fp16 tolerance; FP32 control ≤ 1e-6.
  - Peak allocated memory and pass time at budgets 2048, 3072 and 4096.
  - Comparison workloads.
- **Rollback criteria:** gradient tolerance exceeded, any isolation-test change, or no measured memory or time gain.

## 2. Length-aware batching and less heterogeneous padding (H4)

- **Hypothesis:** grouping rows of similar length across jobs in a pass cuts padding, and with it the wall-time gap of shared-2 on mixed lengths.
- **Mechanism:**
  - On the heterogeneous workload, shared-2 padding was 27.5% and 43.1%, against 1.7% and 12.0% for shared-4. Shared-2 was 49–53% slower than single there.
  - The planner visits jobs in slack order and caps the pass at `rows × max width`, so mixing long and short rows inflates padding.
  - Options:
    - choose which job's rows join a pass by a padding-cost limit (for example, skip a job if its rows would raise padding above X%);
    - bucket rows by length within each job's current step;
    - prefer co-scheduling jobs with similar `max_len`.
- **Correctness risks:**
  - Every row of a step must still be taken exactly once before commit.
  - The planner must still make progress (the first row is always taken).
  - Urgent jobs must not starve: the padding rule must never delay the least-slack job.
  - The torch-free planner keeps the exact CPU tests.
- **Benchmark:**
  - Padding ratio and wall time on the heterogeneous and dynamic workloads, plus harness hetero.
  - CPU property tests: every row once per step, progress, priority.
- **Rollback criteria:** no padding or wall-time gain on hetero, any fast-deadline regression, or any exactness test failing.

## 3. Single-active-job fast path

- **Hypothesis:** when a pool holds one job, running the Phase 2 single-adapter path (one `attached` hook, no routing table, no per-segment loop) recovers the 6–10% overhead seen on the two-adapter workload.
- **Mechanism:**
  - In the two-adapter workload, shared-2 and shared-4 were 6.6–10.4% slower than single with exactly one job per pass.
  - That overhead is the shared machinery: routes, staging, the separate accumulator and the commit path.
  - With one active job, the shared core could call the routed hook with a single full-batch piece, or reuse the Phase 2 hook. The transaction semantics stay as they are.
- **Correctness risks:**
  - Switching paths mid-step must keep the accumulator semantics. Switch only at step boundaries, or run the same math with a cheaper hook.
  - A lone job is already bitwise equal to Phase 2 (measured adapter difference 0). Keep that test.
- **Benchmark:** the two-adapter workload, and tiny/steady harness scenarios with low concurrency.
- **Rollback criteria:** any difference from the Phase 2 equivalence test, or no measured gain.

## 4. Lower shared routing overhead

- **Hypothesis:** routing and hook overhead per pass is significant for small passes (tiny jobs, bs 1–2).
- **Mechanism:**
  - Each pass registers a hook per target module (about 196) and runs per-segment `F.linear` pairs.
  - Each pass also does a `torch.cat` of pieces, an fp32 round-trip cast of the activations under autocast, and rebuilds the route table.
  - Options:
    - cache route tables per pass shape;
    - add in place to output slices instead of `cat` (only where autograd allows it);
    - skip the fp32 round-trip cast under autocast (exact: fp16 → fp32 → fp16);
    - later, grouped or batched LoRA matmuls per rank bucket.
- **Correctness risks:**
  - In-place autograd hazards.
  - Routing must stay exact for pass-through rows and modules a job does not target.
  - The routed-forward test (max diff 7.2e-7 now) must not get worse.
- **Benchmark:** pass time vs jobs per pass, routed-forward and gradient equivalence tests, comparison workloads, harness tiny.
- **Rollback criteria:** any equivalence-test regression, or no measured gain.

## 5. Calibrate the memory estimator

- **Hypothesis:** a calibrated activation term lets admission pack more jobs safely and avoids OOM retries.
- **Mechanism:**
  - Measured: two heavy adapters peak at 10.86–10.88 GiB reserved. The model without margin says 10.63 GiB, below reserved and above allocated (10.25 GiB). Only the 1.5 GiB margin makes it conservative.
  - Calibrate a per-padded-token and a per-supervised-token term separately.
  - Measure with 100%-answer data and 2, 4 and 6 adapters.
  - Base capacity on reserved memory.
- **Correctness risks:** an optimistic estimate means OOM retries, and a single-row OOM fails a job. Keep the margin until measurements cover the harness's worst cases.
- **Benchmark:** a grid of (adapters, rank, targets, `max_len`, answer share), comparing estimate and measured peak reserved memory. The estimate must stay ≥ the measured peak with margin in every cell.
- **Rollback criteria:** any measured peak above the estimate plus margin, or any OOM event in the harness.

## 6. Asynchronous adapter export

- **Hypothesis:** moving export (safetensors write, tar, fsync) off the GPU worker thread removes 0.1–1 s of GPU idle per finished job.
- **Mechanism:**
  - Copy the adapter's state to the CPU on the worker, then hand file writing, `package_adapter` and `mark_done` to one background writer per worker.
  - `done` still comes only after the atomic tar is written and every step is reported.
- **Correctness risks:**
  - A job must not show `done` before its tar exists.
  - Writer failures must fail the job.
  - Shutdown must drain the writer.
  - The ordering of `mark_done` vs `forget` in the scheduler.
- **Benchmark:**
  - Worker idle and busy time per GPU.
  - Harness makespan on tiny and burst (many small jobs finishing).
  - The API tests for 409 before done and tar contents.
- **Rollback criteria:** any API or tar contract test failing, or no measured makespan gain.

## 7. Adaptive token budget

- **Hypothesis:** setting the physical budget from measured headroom (rather than a fixed 2048) raises throughput when memory allows and avoids OOM when it does not.
- **Mechanism:**
  - Start from the configured budget.
  - Raise it in steps while peak reserved memory stays below the capacity minus margin.
  - Lower it on OOM, which already exists, with a cooldown.
  - Bound it by a maximum.
- **Correctness risks:**
  - Budget changes alter microbatch splits, which changes numerics within fp16 noise (H9 covers the semantics).
  - Oscillation must be prevented.
  - The planner's progress guarantee must hold.
- **Benchmark:** passes, wall time and OOM events at fixed vs adaptive budget on the comparison workloads and harness steady and hetero.
- **Rollback criteria:** any OOM-induced job failure, or no gain.

## 8. Fused AdamW where supported and mathematically equivalent (H5)

- **Hypothesis:** `torch.optim.AdamW(fused=True)`, or one multi-tensor step across all committing jobs, cuts commit overhead. This matters most for tiny jobs, which commit every pass.
- **Mechanism:**
  - Replace the per-job `foreach` step.
  - Grouping jobs in one step is allowed only if each job keeps its own hyperparameters, its own state and its own clipping coefficient. Clipping stays per job, before the step.
- **Correctness risks:**
  - The fused kernel can differ from `foreach` at the ULP level.
  - The `step` tensor must be on the device for fused AdamW, which affects suspend/resume.
  - Weight-decay and epsilon semantics must match the spec exactly (0.9, 0.999, 1e-8, 0.01).
- **Benchmark:**
  - Parameter equality after N steps: fused vs foreach, max abs and relative difference.
  - Commit time per job.
  - Harness tiny.
- **Rollback criteria:** a difference beyond fp32 rounding, any isolation change, or no measured gain.

## Order and gating

1. Official baseline: `harness_run.ipynb` with `experimental` and `stable`.
2. Items 1 and 2, the largest expected gains (memory headroom, heterogeneous padding).
3. Items 3, 6 and 4 (overheads that matter for tiny and burst).
4. Items 5 and 7 together (calibration enables the adaptive budget).
5. Item 8.

After each item: comparison on two runs, then the harness, then record the result. The default profile changes only on official evidence.
