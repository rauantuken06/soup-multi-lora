# Soup Backend: many LoRAs on one frozen Qwen3-0.6B (writeup)

> **Status of this draft (2026-12-05).** The final official run has not been executed yet. Section 4 has a
> slot for it. Fill it in from the attached notebook's `stand-out/score.md` and
> `submission/summary.json`, and do not edit any other number. Every number below says where it comes from:
> **[official]** the kit's `run_stand.sh` on the open seed, **[GPU test]** our Kaggle 2 x T4 test notebooks
> (synthetic workloads), **[CPU]** local tests.

## 1. Solution and reproduction

- Code: <https://github.com/rauantuken06/soup-multi-lora> (public). The notebook clones commit `<FINAL_SHA>`
  into `/kaggle/working/solution` and runs `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`.
- `run.sh` installs pinned dependencies (`requirements.txt`, `requirements-gpu.txt`), removes torchao, downloads
  Qwen/Qwen3-0.6B, switches every HF library offline and starts one uvicorn process on `127.0.0.1:8000`.
  `GET /v1/stats` answers 200 only after both GPUs have loaded the model and run a warmup step.
- The submitted configuration is the code constant `PRODUCTION_PROFILE` in `src/core/config.py`. No
  environment variable is needed: the organizers' clean `bash run.sh` runs exactly what our notebook ran.

## 2. How the service works

**Layers.** HTTP (`src/api`: validation returns 400; every auth failure, including an unknown job, returns an
identical 404; an adapter that is not ready returns 409) → `Services` composition root → job registry and
two-tier scheduler → one worker thread per GPU → training engine → atomic artifact store. All state is in memory.

**Training contract (brief 1.4).**
- The base is frozen fp16. LoRA weights and AdamW states are fp32: betas (0.9, 0.999), eps 1e-8, weight
  decay 0.01, per-adapter clipping at 1.0, constant lr.
- PEFT initialisation (Kaiming-uniform A, zero B) comes from a per-job `torch.Generator`. The global RNG is
  never used.
- Formatting and labels come from soup-cli 0.78.0's own functions. The step loss is the mean over the step's
  answer tokens, with token-weighted micro-batch accumulation.
- An fp16 overflow is recomputed at half the loss scale; no step is skipped.
- Every job trains a fresh adapter. Export writes exactly `adapter_config.json` and
  `adapter_model.safetensors` into an uncompressed tar. The tar is validated and written atomically before
  the job becomes `done`.

**Shared multi-LoRA engine.**
- Each GPU keeps one base model. The pending rows of several jobs' current steps are packed into one
  padded physical batch (at most 2048 padded tokens).
- Routed LoRA hooks apply each job's adapter to its own rows only.
- Each job keeps its own loss scale, gradient accumulator, denominator (its own step's supervised-token
  count) and AdamW state. Optimizer state changes only at a transactional commit.
- An overflow, NaN or OOM affects only the jobs it belongs to (retry with a smaller budget, single-job
  fallback).
- Answer-only logits: `lm_head` and the fp32 cross-entropy run only at supervised positions.
- A pass with a single job takes the plain single-adapter hook.

**Scheduling.**
- Fast jobs are dispatched first and may use one extra slot per GPU, so they never wait for a free slot.
- Batch jobs are ordered by deadline count (Moore-Hodgson, extended to 2 GPUs): with equal deadlines the
  shortest go first, and jobs that cannot make their window stop delaying those that can. A wait cap
  prevents starvation.
- Admission is continuous between passes. Load balancing compares estimated remaining work, from an online
  seconds-per-token estimator.
- `adaptive` share policy:
  - A pass adds another job's rows only while the predicted pass cost (`overhead + rows × width`, with the
    overhead fitted online from measured pass times) stays within 1.5× of the leader's own cost.
  - A batch job whose estimated step exceeds 1024 padded tokens does not join a busy GPU. It waits for an
    idle one and runs like the single engine.
  - Small, overhead-dominated steps (bs 1–2) are therefore shared; large steps are not.
- All decisions use only the service's own estimates and deadlines, never scenario names, job ids or
  harness data.

**Reliability.**
- Sequential CUDA bring-up with per-device retries.
- `run.sh` restarts the process within one 300 s readiness budget.
- Artifacts are published only after validation and a free-space check. Every failure is classified, and no
  job can stay `running`.

## 3. Hypothesis table

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A persistent fp16 base per GPU, loaded once before readiness, removes per-job load cost. | [official] `stable` profile (one job per GPU, persistent model) vs the baseline service | Score 1.1746 (ratios: steady 1.280, burst 1.422, hetero 1.139, tiny 0.918), all gates passed | Confirmed (helps everywhere except tiny) |
| 2 | Token-weighted micro-batch accumulation equals the full-batch step gradient. | [GPU test] budget 4096 vs 64, Qwen fp16, bs16 | Loss rel 2.8e-4, gradient rel 5.4e-3, fp32 control 2.1e-7 | Confirmed |
| 3 | Answer-only logits give the same loss and update, faster. | [GPU test] FP32 control; Qwen fp16 one step; 12-step run | FP32 grad rel ≤ 3.5e-7 (shifted-position control 0.95–1.31); fp16 step loss rel 8.9e-8, AdamW update identical; 0.267 vs 0.182 s for one step, but the control pair measured 0.198 vs 0.200 s, so the gap is within warm-up noise; peak memory 3.164 vs 3.149 GB; 12-step loss rel ≤ 3.1e-3 | Confirmed for equality; speed and memory gain not established in isolation |
| 4 | Several jobs' rows in one physical pass cut passes and raise throughput. | [GPU test] pass-reduction test; profile A/B (4 synthetic workloads) | 48 solo passes 8.06 s vs 12 shared 3.37 s; A/B wall vs stable: greedy shared 0.985 / 0.884 / 0.760 / 0.755 | Confirmed on synthetic workloads |
| 5 | Greedy sharing (4 adapters per GPU) improves the official score. | [official] `experimental` (greedy, 4 slots) | Ratios 1.128 / 0.904 / 1.093 / 1.221 (geo-mean 1.080); score 0 because the isolation run hit a full `/kaggle/working` disk | Rejected: worse than `stable` on 3 of 4 scenarios |
| 6 | Sharing pays only for overhead-dominated (tiny) steps; elsewhere it delays fast and batch jobs. | [official] reported runs of `optimized-shared` vs `optimized-single` (same optimizations, shared vs single engine) | Shared: steady 0.941, burst 1.274, hetero 1.051, tiny 1.286. Single: 1.410 / 1.670 / 1.192 / 0.996 | Confirmed: tiny +29 % with sharing, the other three −11 % to −33 % |
| 7 | Same-GPU sharing never leaks one user's data into another's adapter. | [GPU test] canary, garbage neighbour, non-finite neighbour, overflow neighbour; [official] isolation check | Garbage Δ −0.0018 (tol 0.03); canary neighbour with/without A 4.8958 / 4.8955; neighbour diff 0 with an overflowing or NaN job; adaptive-hybrid canary 4.8956 vs 4.8951 | Confirmed |
| 8 | Deadline-count ordering finishes more burst jobs in their window than EDF/FIFO. | [CPU] brute-force optimality and simulation; [official] `optimized-single` vs `stable` (burst ordering is one of 3 changes) | Simulation 44 vs 42 on time of 48; official burst ratio 1.422 → 1.670 | Supported, not isolated (other changes in the same profile) |
| 9 | A cost-model share policy (adaptive-hybrid) keeps sharing's tiny gain without its losses on the other scenarios. | [official] `submission_adaptive-hybrid.ipynb` | **pending** (section 4) | **Pending** |
| 10 | The optimized-single quality failure came from the notebook renaming a live results directory, not from training. | [official] clean rerun with the new run guard | **pending** (needed only if optimized-single is run) | **Pending** |
| 11 | Async export and the single-job fast path are byte-identical to the synchronous and routed paths. | [GPU test] byte equality; FP32 staged gradients | Export bytes identical; fast path vs reference rel 3.5e-7 | Confirmed |
| 12 | The admission memory model is conservative. | [GPU test] 2 × (bs16, len1024, r64, all linear) | Reserved peak 10.20 GiB vs estimate 12.13 GiB with margin (10.63 GiB without) | Confirmed only with the 1.5 GiB margin |

## 4. Official open-seed result of the submitted commit

| Field | Value (copy from `stand-out/score.md` and `submission/summary.json`) |
|---|---|
| Commit / profile | `<FINAL_SHA>` / `<PROFILE>` |
| Score, pass | |
| Ratios steady / burst / hetero / tiny | |
| Gates api / quality / isolation / all four scenarios | |
| Tie-break fast p95 | |

Earlier official runs (open seed, same kit) for comparison:
- `stable`: 1.1746, all gates passed.
- `experimental`: 0 (isolation run failed on a full disk; geo-mean of ratios 1.080).
- `optimized-single`: geo-mean of ratios 1.293, quality gate failed after the results directory was renamed
  during the run.
- `optimized-shared`: 1.128, all gates passed.

## 5. Third-party code and licences

| Component | Use | Licence |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | training | BSD-3-Clause |
| [Transformers](https://github.com/huggingface/transformers) 5.24.1 | Qwen3 model | Apache-2.0 |
| [PEFT](https://github.com/huggingface/peft) 0.22.0 | export format, evaluation | Apache-2.0 |
| [Accelerate](https://github.com/huggingface/accelerate), [safetensors](https://github.com/huggingface/safetensors), [huggingface_hub](https://github.com/huggingface/huggingface_hub) | loading, serialization, download | Apache-2.0 |
| [soup-cli](https://github.com/MakazhanAlpamys/Soup) 0.78.0 | formatting and answer-only labels (called, not copied) | Apache-2.0 |
| [FastAPI](https://github.com/fastapi/fastapi), [Pydantic](https://github.com/pydantic/pydantic) | API, validation | MIT |
| [Uvicorn](https://github.com/encode/uvicorn) | server | BSD-3-Clause |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | base model (unchanged) | Apache-2.0 |
| [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | harness data (used by the kit only) | CC BY-SA 3.0 |
| pytest, httpx | tests only | MIT, BSD-3-Clause |

No third-party source code is vendored into the repository. The multi-LoRA routing, scheduler and planner are
our own.
