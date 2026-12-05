# Soup Backend: many LoRAs on one frozen Qwen3-0.6B

**Open-seed official harness result: score 1.3268. API, quality, isolation and all four scenarios passed
(pass threshold 1.20).**

This score comes from our own run of the official kit on the **open seed** (Kaggle Notebook Version #3,
GPU T4 x2). The organizers' scoring run uses a **hidden seed** for both the jobs and the isolation checks. It
will give a different number, and we make no claim about it beyond the fact that the service treats every job
the same way and contains nothing seed- or scenario-specific.

## 1. Solution and reproduction

| | |
|---|---|
| Repository | <https://github.com/rauantuken06/soup-multi-lora> (public, no credentials needed) |
| Submitted commit | `acb872dc427af70ad7e9e4e79a4516535760aed6` (branch `release/adaptive-hybrid`, tag `submission-v1`) |
| Configuration | `PRODUCTION_PROFILE = "adaptive-hybrid"` in `src/core/config.py`, the code default |
| Notebook | clones that commit into `/kaggle/working/solution`, then runs `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out` with the kit unchanged |

- `run.sh` does the following, in order:
  1. installs pinned dependencies (`soup-cli==0.78.0`, `transformers==5.24.1`, `peft==0.22.0`,
     `accelerate==1.16.0`, `fastapi==0.115.9`, `uvicorn==0.34.0`, `pydantic==2.10.6`; torch is the Kaggle
     image's CUDA build);
  2. removes torchao;
  3. downloads Qwen/Qwen3-0.6B;
  4. switches every Hugging Face library offline;
  5. starts one uvicorn process on `127.0.0.1:8000`.
- `GET /v1/stats` returns 200 only after both GPUs have loaded the base model and finished a warmup training
  step. In our run the service was ready after 24 s.
- The notebook sets **no** `SOUP_*` variable. On a clean machine, `bash run.sh` runs exactly the configuration
  that was scored. If startup fails, `run.sh` retries in a fresh process within one 300 s readiness budget.
- After readiness the service uses no network and never reads harness files.

## 2. How the service works

**Layers.**
- **HTTP layer** (`src/api`): every invalid job returns 400. Any auth failure, including an unknown job, gets
  the identical 404 response. An adapter that is not ready returns 409.
- **Below the HTTP layer:** a composition root, an in-memory job registry, a two-tier scheduler, one worker
  thread per GPU, the training engine, and an atomic artifact store.
- **Job lifecycle:** a job becomes `done` only after its tar has been written, validated and published, and
  after all `⌈n / batch_size⌉ × epochs` steps have been reported.

**Training (brief 1.4).**
- Model and precision:
  - The frozen fp16 base stays resident on each GPU. LoRA weights and AdamW states are fp32 (betas 0.9/0.999,
    eps 1e-8, weight decay 0.01), with gradient-norm clipping at 1.0 per adapter and a constant lr.
  - Dropout is 0. PEFT default initialisation (Kaiming-uniform A, zero B) is drawn from a per-job
    `torch.Generator`; the global RNG is never used.
- Formatting and loss:
  - Formatting and answer-only labels come from soup-cli 0.78.0's own `format_to_messages` and
    `build_assistant_only_labels`.
  - The step loss is the mean over the step's answer tokens.
  - Micro-batches are accumulated weighted by tokens, so the gradient equals the full step's.
- fp16 overflows: a step that overflows is recomputed at half the loss scale; no step is ever skipped.
- Isolation of results: every job trains a fresh adapter, and no result is ever reused.
- Export: exactly `adapter_config.json` and `adapter_model.safetensors` (fp32, PEFT key layout), packed in an
  uncompressed tar.

**Shared multi-LoRA engine.**
- Pass construction:
  - On each GPU, the pending rows of several jobs' current steps are packed into one padded physical batch of
    at most 2048 tokens.
  - Routed LoRA hooks apply each job's adapter only to that job's rows, and leave the base modules untouched.
- Per-job state:
  - Each job keeps its own loss scale, gradient accumulator, loss denominator (its own step's answer-token
    count) and AdamW state.
  - Optimizer state changes only at a transactional per-step commit. A job never receives rows of step k+1
    before step k commits.
- Failure handling:
  - An overflow, NaN or OOM is retried or failed only for the jobs it belongs to.
  - OOM retries use a halved token budget, then fall back to one job at a time.
- Answer-only logits: `lm_head` and the fp32 cross-entropy run only at supervised positions.
- A pass that holds a single job uses the plain single-adapter hook.

**Scheduling (`adaptive-hybrid`).**
- **Two tiers.**
  - Fast jobs are dispatched first and may use one extra slot per GPU, so they never wait for a free slot.
  - Batch jobs are ordered by a Moore-Hodgson deadline count extended to 2 GPUs. With equal deadlines the
    shortest go first, and a job that cannot meet its window stops delaying the ones that still can. A wait
    cap prevents starvation.
- **Adaptive sharing.** The rule comes from our own official runs: sharing helped only tiny jobs (H6).
  - A pass adds another job's rows only while the predicted pass cost (`overhead + rows × width`, with the
    overhead fitted online from measured pass times) stays within 1.5× of the leading job's own cost.
  - A batch job whose estimated step exceeds 1024 padded tokens does not join a busy GPU. It waits for an idle
    one and runs like the single engine.
  - So small, overhead-dominated steps share passes and large steps don't.
- **Load and order.**
  - Admission is continuous between passes.
  - The two GPUs are balanced on the remaining work estimated by an online seconds-per-token model.
  - Within a GPU, jobs are ordered by deadline.
- **Inputs.** Every decision uses only the service's own estimates and deadlines, never scenario names, job
  ids, seeds or harness data.

**Reliability.**
- CUDA devices are brought up one after the other, with per-device retries.
- Artifacts are published only after validation and a free-space check.
- Every failure is classified. A job can never stay `running`.

## 3. Hypothesis table

Sources: **[official]** the kit's `run_stand.sh` on the open seed, Kaggle 2 x T4. **[GPU test]** our Kaggle
test notebooks on synthetic workloads. **[CPU]** local tests.

| # | Hypothesis | How it was tested | Result (number) | Conclusion |
|---|---|---|---|---|
| 1 | A persistent fp16 base per GPU, loaded once before readiness, beats the baseline's per-job training. | [official] `stable`: one job per GPU, persistent model, no sharing | Score 1.1746, all gates. Ratios: steady 1.280, burst 1.422, hetero 1.139, tiny 0.918 | Confirmed on 3 of 4 scenarios. Not enough alone: tiny < 1, total < 1.2 |
| 2 | Token-weighted micro-batch accumulation gives the full step gradient. | [GPU test] budget 4096 vs 64, Qwen fp16, bs 16 | Loss rel 2.8e-4, gradient rel 5.4e-3; fp32 control 2.1e-7 | Confirmed |
| 3 | Answer-only logits give the same loss and update. | [GPU test] FP32 control; one Qwen fp16 step; 12-step run | FP32 gradient rel ≤ 3.5e-7 (shifted-position negative control 0.95–1.31); fp16 step loss rel 8.9e-8, AdamW update identical; 12-step loss rel ≤ 3.1e-3 | Confirmed for equality |
| 4 | Answer-only logits make a step measurably faster or smaller. | [GPU test] same comparison, timed | 0.267 vs 0.182 s, but the identical-path control measured 0.198 vs 0.200 s (warm-up noise); peak 3.164 vs 3.149 GB | Not established (rejected as a measurable gain at this size) |
| 5 | Rows of several jobs in one physical pass cut passes and wall time. | [GPU test] pass-reduction test; 4 synthetic workloads | 48 solo passes in 8.06 s vs 12 shared in 3.37 s. Wall vs single engine: 0.985 / 0.884 / 0.760 / 0.755 | Confirmed on synthetic workloads |
| 6 | Greedy sharing (every job shares, 4 per GPU) raises the official score. | [official] `optimized-shared` vs `optimized-single` (same optimizations, shared vs single engine); `experimental` | Shared: 0.941 / 1.274 / 1.051 / 1.286, score 1.128. Single: 1.410 / 1.670 / 1.192 / 0.996. `experimental` geo-mean 1.080 | **Rejected**: +29 % on tiny but −11 % to −33 % on the other three. Delayed fast and batch jobs cost more than throughput gained |
| 7 | Sharing only overhead-dominated steps (adaptive cost model, large batch steps kept out of busy GPUs) keeps the tiny gain without the losses elsewhere. | [official] `adaptive-hybrid`, commit `acb872d` | **Score 1.3268**. Ratios 1.3465 / 1.5909 / 1.1556 / 1.2517. Tiny keeps 97 % of greedy sharing's gain (1.252 vs 1.286). Other three within 3–5 % of the single engine (1.347 vs 1.410, 1.591 vs 1.670, 1.156 vs 1.192) | **Confirmed**: best geo-mean measured. Small residual cost vs single on non-tiny scenarios |
| 8 | Deadline-count ordering finishes more burst jobs in their window. | [CPU] brute-force optimality, simulation; [official] burst in-SLA | Simulation 44 vs 42 of 48. Official burst in SLA: `stable` 43/56, `adaptive-hybrid` 47/56 (reference 36/56) | Supported; not isolated from the other changes in the profile |
| 9 | Sharing does not hurt fast-job latency. | [official] tie-break mean fast p95 slowdown | `stable` 2.311, `adaptive-hybrid` 2.782, `experimental` 2.774 | **Rejected**: shared execution raises fast p95 by about 20 % vs single, while still meeting SLA |
| 10 | Shared training never leaks one user's data into another's adapter. | [GPU test] canary, garbage, NaN and overflow neighbours; [official] isolation checks | GPU test: garbage Δ −0.0018, neighbour diff 0 with NaN or overflowing jobs. Official: 3/3 canary neighbours pass, canary loss 7.314 → 1.176 for A, garbage-neighbour Δ 0.00048 (tol 0.03) | Confirmed |
| 11 | Sharing and answer-only logits keep adapter quality within the reference's noise. | [official] quality gate | Mean / max Δ loss: steady −0.0008 / 0.0092, burst 0.0003 / 0.0166, hetero −0.0008 / 0.0446, tiny 0.0022 / 0.0334 (limits 0.01 / 0.10) | Confirmed |
| 12 | Async export and the single-job fast path are exact. | [GPU test] byte and FP32 comparison | Export bytes identical; fast path vs reference rel 3.5e-7 | Confirmed |
| 13 | The admission memory model is conservative. | [GPU test] 2 × (bs 16, len 1024, r 64, all linear) | Reserved peak 10.20 GiB; estimate 10.63 GiB without margin, 12.13 GiB with the 1.5 GiB margin | Confirmed only with the margin |
| 14 | `optimized-single`'s quality failure was a notebook artefact (its results directory renamed during the run), not a training problem. | Code inspection of the old notebook; a clean rerun would confirm | Not rerun (the submitted profile scored higher) | Untested |

## 4. Official open-seed result of the submitted commit

Kaggle Notebook Version #3, commit `acb872d`, profile `adaptive-hybrid`, open seed of the kit (2026-11-29):

| Scenario | In SLA | Ratio vs baseline | Quality mean / max Δ loss |
|---|---|---|---|
| Steady | 40/40 | 1.3465 | −0.0008 / 0.0092 |
| Burst | 47/56 | 1.5909 | 0.0003 / 0.0166 |
| Heterogeneous | 30/30 | 1.1556 | −0.0008 / 0.0446 |
| Tiny | 59/60 | 1.2517 | 0.0022 / 0.0334 |

- **Gates and score:**
  - All 186 jobs were done and delivered; 176 finished in SLA.
  - Score **1.3268**; gates API, quality, isolation and all four scenarios passed.
  - Tie-break mean fast p95 slowdown: 2.782.
  - Service ready after 24 s.
- **Isolation:**
  - All 3 canary neighbours passed.
  - Canary loss went from 7.3138 (base) to 1.1759 (A).
  - Garbage-neighbour Δ was 0.00048.
- **Earlier official runs** (same kit and seed):

  | Profile | Score | Note |
  |---|---|---|
  | `stable` | 1.1746 | all gates |
  | `optimized-shared` | 1.128 | all gates |
  | `experimental` | 0 | isolation run hit a full disk |
  | `optimized-single` | 0 | quality failure (row 14) |

## 5. Limitations

- One open-seed run. The baseline itself varies by about 2 % between sessions, and our score will differ on
  the hidden seed.
- Fast-job p95 slowdown is higher than with the single engine (row 9).
- The cost-model thresholds (1.5× leader slowdown, 1024-token step limit) were chosen by reasoning, not tuned.
  That avoids fitting the open seed, but they may not be optimal.
- `optimized-single` was not rerun cleanly (row 14).

## 6. Third-party code and licences

| Component | Use | Licence |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | training (Kaggle image build) | BSD-3-Clause |
| [Transformers](https://github.com/huggingface/transformers) 5.24.1 | Qwen3 model | Apache-2.0 |
| [PEFT](https://github.com/huggingface/peft) 0.22.0 | adapter format (export layout; harness evaluation) | Apache-2.0 |
| [Accelerate](https://github.com/huggingface/accelerate) 1.16.0, [safetensors](https://github.com/huggingface/safetensors), [huggingface_hub](https://github.com/huggingface/huggingface_hub) | loading, serialization, download | Apache-2.0 |
| [soup-cli](https://github.com/MakazhanAlpamys/Soup) 0.78.0 | chat formatting and answer-only labels (called as a library, not copied) | Apache-2.0 |
| [FastAPI](https://github.com/fastapi/fastapi) 0.115.9, [Pydantic](https://github.com/pydantic/pydantic) 2.10.6 | API, validation | MIT |
| [Uvicorn](https://github.com/encode/uvicorn) 0.34.0 | HTTP server | BSD-3-Clause |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | frozen base model | Apache-2.0 |
| [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | data, used only by the harness | CC BY-SA 3.0 |
| pytest, httpx | tests only | MIT, BSD-3-Clause |

No third-party source code is copied into the repository. The routing, shared engine, planner and scheduler
are our own code.
