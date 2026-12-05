# Architecture (Phases 2–5)

> Status legend: **implemented** = code exists; **CPU-verified** = covered by the local test suite; **GPU-unverified** = needs the Kaggle smoke notebook (`notebooks/phase2_smoke.ipynb`) before it can be claimed.

```text
            HTTP (127.0.0.1:8000, single uvicorn process)
                              |
   src/api ─ routes.py ─ schemas.py (validation → 400) ─ auth.py (uniform 404)
                              |
   src/core/service.py  Services: wires everything, admits jobs
      ├── core/registry.py   JobRegistry   (ids, tokens, counters)
      ├── core/jobs.py       Job           (per-job lock, state machine)
      ├── scheduler/estimator.py  work + deadline estimates (uncalibrated)
      ├── scheduler/queues.py     DeadlineQueue (EDF heap)
      ├── scheduler/scheduler.py  Scheduler (two tiers, anti-starvation, preemption hook)
      └── workers/gpu_worker.py   WorkerPool → GpuWorker i ↔ cuda:i (threads)
                                       |
                engine/interfaces.py  TrainingEngine (ABC)
                engine/factory.py     GpuTrainingEngine, or UnavailableEngine if the GPU stack is missing
                engine/gpu_engine.py  GpuTrainingEngine: readiness, device routing, paused-state store (torch-free)
                   └── engine/runtime.py   TorchDeviceRuntime per GPU: frozen fp16 Qwen3, tokenizer, warmup
                         ├── engine/formatting.py  soup-cli formatting + labels (injected; pure Python)
                         ├── engine/batching.py    step plan, microbatches, token weighting, cursor (pure Python)
                         ├── engine/lora.py        LoraAdapter + LoraHost (forward hooks)
                         ├── engine/trainer.py     AMP step loop, loss scaling, clip, AdamW
                         └── engine/peft_format.py PEFT keys/config (pure Python)
                engine/shared_engine.py  SharedGpuEngine (Phase 3): one SharedSession per GPU, suspended store
                   └── engine/shared_session.py  admission, encoding, slots, export of finished jobs (pure Python)
                         ├── engine/shared_plan.py   physical batch planner (pure Python)
                         ├── engine/routing.py       row ranges per module (pure Python)
                         ├── engine/shared_core.py   transactional pass/commit orchestrator (pure Python)
                         ├── engine/memory.py        admission memory model (pure Python)
                         └── engine/shared_backend.py  torch execution: routed pass, staging, commit
                workers/pool_worker.py  PoolWorker (Phase 4): continuous admission between shared passes
                adapters/export.py    validate + atomic tar packaging
```

## Changes from the suggested layout

| Addition | Why |
|---|---|
| `src/core/service.py` | Composition root (`Services`) so routes stay thin and tests can inject engines and clocks. |
| `src/scheduler/estimator.py` | Keeps work and deadline estimation separate from queueing policy so it can be calibrated independently. |
| `src/engine/factory.py` | The single place that picks the production engine. It has no fake fallback by design. |
| `tests/fakes.py`, `tests/helpers.py` | Test-only engine and helpers, kept outside `src` (a test enforces this). |
| `pytest.ini` | Test discovery and `pythonpath`. |

## Request flow

1. `POST /v1/jobs` reads the raw body and parses JSON itself, then validates it with Pydantic. Every failure becomes a 400 with location and message only; submitted values are never echoed. If the backend is not ready, the response is 503.
2. `Services.submit` computes the arrival time, estimated work and deadline, creates the `Job` in the registry (generating the random ID and token), and pushes it onto the scheduler.
3. A `GpuWorker` blocks in `Scheduler.next_job(worker_id)`. Under the scheduler lock, the scheduler pops a job according to the policy and atomically transitions it to `running`.
4. The worker calls `engine.train(job, ctx)` with a per-job staging directory. The engine reports every optimizer step through `ctx.report_step`.
5. When training succeeds, `export.package_adapter` validates the staging directory (exactly two regular files, valid JSON config, sane safetensors header), writes the tar to a temp file, fsyncs it and `os.replace`s it into place. Only then does `job.mark_done` run, which also requires `done_steps == total_steps`. Training examples are released at that point.
6. Any exception marks the job `failed`. The worker survives and staging is cleaned up.

## Concurrency model

- Each `Job` has its own `threading.Lock`. All mutable state (status, steps, loss, artifact) is read and written under it, and `snapshot()` returns a consistent view.
- The state machine is `queued → running → {queued (pause), done, failed}` and `queued → failed`. Illegal transitions raise `InvalidTransition`.
- The scheduler holds one `Condition`. The only lock nesting is scheduler → job, so lock ordering cannot deadlock.
- Workers are threads, one per GPU (see "Threads vs processes" below).

## Training engine (Phase 2)

### Persistent model per GPU (implemented, GPU-unverified)
- `TorchDeviceRuntime.load()` loads Qwen3-0.6B once per device: `dtype=float16`, `attn_implementation="sdpa"` (the T4 is sm75, so FlashAttention-2 is unavailable), `.to("cuda:i")` with no `device_map`, `requires_grad_(False)`, `use_cache=False`, `eval()` (dropout is 0 everywhere).
- Each device has its own tokenizer, because fast tokenizers are not safe to share across threads.
- `warmup()` runs real optimizer steps on a throwaway adapter before readiness. `/v1/stats` returns 200 only after **both** devices load and warm up (CPU-verified with fake runtimes). Any failure leaves the service at 503 instead of crashing it.
- `base_fingerprint()` is an order-sensitive float64 checksum of all base weights. The GPU tests assert it is unchanged after training, after failures, and after pause/resume.

### Adapter lifecycle (implemented; orchestration CPU-verified)
- Every job, including a resubmission with the same data and seed, gets a new `LoraAdapter`:
  - FP32 A of shape (r, in), drawn from `U(±1/sqrt(in))`, which equals PEFT's `kaiming_uniform_(a=√5)`.
  - FP32 B of shape (out, r), all zeros.
  - Scale `alpha / r`.
- Initialization draws from a per-job `torch.Generator` seeded with the job seed. Nothing in the engine uses the global torch or Python RNG; example order comes from `random.Random(seed)`.
- `LoraHost.attached(adapter)` registers forward hooks on the targeted Linear modules and **always** removes them in `finally`. The base modules are never replaced or mutated.
- After export, the adapter and optimizer become unreachable (no caching). Paused state lives only in `GpuTrainingEngine._suspended[job_id]` and is dropped on completion or failure.

### Step semantics (implemented; math CPU-verified)
- `StepPlan`: each epoch visits every example once, in seeded order; there are `ceil(n/bs)` logical steps per epoch, the last one taking the remainder; `total_steps = ceil(n/bs) * epochs`.
- Microbatches are packed longest-first so that `rows × padded_len ≤ 2048`. Each microbatch back-propagates `Σ CE_tokens / N_step`, so the accumulated gradient is exactly that of the step's token-mean loss, whatever the split (`accumulate_token_weighted`, CPU-tested against analytic gradients).
- CE is computed in FP32 on the selected shifted positions only. Logits are still produced for the whole sequence (answer-only logits is H3).
- Loss scaling: start at 2^16, back off ×0.5 on overflow, grow ×2 every 2000 good steps. **An overflowed step is recomputed, never skipped.** A non-finite loss, or an overflow at scale < 1, fails the job.
- Then: unscale, `clip_grad_norm_(1.0)` over this adapter only, AdamW (0.9, 0.999, 1e-8, wd 0.01, `foreach`), constant lr. Each step makes one host sync (loss and grad norm together).

### Export (implemented; layout CPU-verified, PEFT load GPU-unverified)
- Keys are `base_model.model.<module>.lora_{A,B}.weight` with FP32 tensors and `{"format": "pt"}` metadata. `adapter_config.json` uses only `peft.LoraConfig` fields (`r`, `lora_alpha`, sorted `target_modules`, dropout 0, `bias: none`, no rsLoRA/DoRA).
- The GPU tests compare our key set and shapes with `get_peft_model(...)` and check that logits from `PeftModel.from_pretrained` match the training-time hooked model.

### Pause/resume (implemented; **disabled by default**)
- `JobTrainState` holds the adapter, AdamW state, `StepPlan` (orders), `TrainCursor` (epoch, step-in-epoch, done steps), loss scale and encoded examples.
- On a yield the state moves to CPU. On resume, on any GPU, it moves back, and the optimizer's param identities are preserved. The cursor logic is CPU-verified.
- `SOUP_ENGINE_PREEMPTION` defaults to **off**. Until `test_pause_resume_matches_uninterrupted` passes on Kaggle, the real engine never yields, so no unverified approximation can affect results.

### Threads vs processes
Threads are sufficient for **correctness**:
- no global RNG is used;
- the CUDA current device is per-thread, and every tensor names its device explicitly;
- one runtime is driven by exactly one worker thread.

Whether the GIL limits two-GPU **throughput** is H7 (Pending). A process-per-GPU runtime can replace this behind `DeviceRuntime` without API changes.

## Shared multi-LoRA engine (Phase 3; implemented, CPU-tested, GPU-validated on Kaggle; see docs/progress.md)

Selected by `SOUP_PROFILE=conservative-shared|experimental` (or `SOUP_ENGINE_MODE=shared`). The default profile `stable` keeps the Phase 2 engine. Factory: `SharedGpuEngine` if `settings.shared`, else `GpuTrainingEngine`, and never a fake.

### Per-row math
A physical pass holds the rows of several jobs. Each job's rows are contiguous, and each row is its own sequence (no packing). In each target module `LoraHost.attached_routes` adds `(alpha_i/r_i) * B_i A_i x` only to job i's rows. Rows of a job that does not adapt that module pass through unchanged. Ranks and target sets may differ per job. The frozen base runs **once** per pass for all rows. Every base operation is row-separable (linear layers, RMSNorm per token, attention per sequence), so for `L = sum_i L_i` we have `dL/dθ_i = dL_i/dθ_i`. A non-finite value in job i's rows cannot reach job j's gradient.

### Execution flow (one worker iteration)
1. The worker asks the scheduler to admit jobs while slots and memory allow (`Scheduler.admit`). It blocks only while its pool is empty.
2. `SharedSession.admit` encodes the job (soup-cli formatting/labels), builds its `StepPlan` (`ceil(n/bs)*epochs` steps, per-job `random.Random(seed)` order), and creates its slot: a fresh adapter (per-job `torch.Generator`) and its own AdamW. A suspended job resumes its saved state instead.
3. `pool_order` ranks active jobs by least estimated slack (fast first on ties).
4. `plan_batch` visits jobs in that order and takes **only the current logical step's pending rows** of each, longest first, within the padded budget `rows × width ≤ token_budget`. The first row is always taken, so the planner always makes progress. For a lone job this reproduces Phase 2 `split_microbatches` exactly.
5. The backend collates all rows into one right-padded batch, attaches routed hooks (always detached), and runs one forward under fp16 autocast.
6. For each job: FP32 CE **sum** over its own shifted supervised tokens, weighted by `loss_scale_i / N_step_i`. `N_step_i` is the job's supervised-token count for its **whole logical step**, never pooled across jobs. One backward for the sum.
7. For each job, gradients are moved to `staged` and unscaled by the exact power-of-two scale. Norms and loss sums are read in one host sync.
8. The core checks every job's outcome. Finite contributions are accepted into the job's FP32 accumulator. Under `isolate`, an overflowing job discards only its own contribution, halves its own scale and redoes its rows; `replay` discards the whole pass. A NaN/inf loss fails the job, as in Phase 2.
9. When all of a job's rows for the step are accepted (and the token accounting matches), the step commits: accumulator → `p.grad`, clip to 1.0 with the job's own norm, `AdamW.step()`. Only then do the cursor and `done_steps` advance and `report_step` run. The loss scale grows after `growth_interval` good steps.
10. A job whose last step committed is exported (PEFT layout) and its slot released. The worker packages the tar atomically and calls `mark_done`.
11. The worker reports its load to the scheduler (balancing) and may preempt at a committed boundary (off by default).
12. Next iteration: newly arrived jobs are admitted between passes (continuous admission).

### Transaction boundaries and recovery
- `p.grad` is scratch space for one pass. The accumulator holds only accepted, unscaled, finite contributions. Optimizer state changes only inside `commit`.
- **OOM in a pass:** the pass is aborted (staged gradients dropped, accumulators kept), `empty_cache`, and the budget halves (bounded by `max_oom_retries`, then a single row). The reduced budget persists for `oom_cooldown_passes`. An OOM on a single row fails that job only. OOM-like `RuntimeError`s (cuBLAS alloc failures) are treated the same. Recovery runs outside `except` blocks so tracebacks do not pin the pass's tensors.
- **Unexpected error in a shared pass:** abort, then each participant is retried alone once (`single_job_fallback`). A job that still fails is failed alone.
- **Commit failure** (OOM or any error in clip/step, or a non-finite norm) fails that job only. AdamW state may be partially updated, so no rollback is claimed.
- **Worker-level error:** every job in the pool, plus any job the worker held between scheduler and session, is failed. The session is closed (all slots released) and rebuilt on the next iteration.

### Lock order
Scheduler lock → job lock (unchanged). The scheduler calls admission-view predicates (`has_slot`, `fits`) under its lock; they are pure computations on the worker's own thread. Sessions and backends belong to one worker thread and take no locks. Step reports take only the job lock.

### Memory admission
`MemoryModel.fits`: base (measured after load) + per adapter `params × 4 B × 5` (weights, grads, staged, accumulator, two AdamW moments) + `activation_bytes_per_token × token_budget` + margin ≤ capacity (free + reserved by this process). An empty pool always admits, which keeps the Phase 2 single-job guarantee. `activation_bytes_per_token` is uncalibrated (H13).

## Scheduling policy (deterministic, Phase 1)

For each dispatch:

1. If a batch job waits and it is **urgent** (`now + margin + est_remaining >= deadline`), **or** `max_fast_streak` fast jobs were dispatched in a row while batch work waited, dispatch the batch head.
2. Otherwise, dispatch the fast job with the earliest deadline (ties go to arrival order, then admission sequence).
3. Otherwise, dispatch the batch job with the earliest deadline, which is FIFO.

**Preemption hook:** at each optimizer-step boundary the engine may call `ctx.should_yield()`. It returns true only for a non-urgent batch job, under its preemption budget, while a fast job waits and no worker is idle. A paused job keeps its done steps and its original queue key, so it does not lose its place in line. Engines must keep the full training state to resume exactly.

**Multi-adapter batching:** `Scheduler.next_jobs(worker_id, max_jobs)` already applies the policy to each pick. Workers currently request one job at a time.

## Pool scheduling (Phase 4; implemented, CPU-tested, GPU-validated on Kaggle; see docs/progress.md)

Used when the engine supports sessions (shared profiles); `stable` keeps the Phase 1/2 dispatch above.
- **Admission order** = the dispatch policy above (urgent batch, fast EDF, batch aging/streak), walked without side effects. A job without a free slot of its kind is skipped. Fast jobs may use `fast_extra_slots` beyond `max_active_adapters`. The walk stops at the first job that does not fit in memory (no overtaking on memory: it goes next to a GPU where it fits).
- **Balancing:** an idle GPU always admits. A busy GPU defers when a peer is idle-waiting or a fresh peer with a free slot has `load + balance_margin_s` below its own. The check is repeated before every further pick in the same call, with the load of the jobs just picked included.
- **Within a pool:** least estimated slack first, so the most urgent job gets the token budget first.
- **Estimator:** `AdaptiveWorkEstimator` scales remaining-work estimates by an EMA of observed seconds per supervised token. Deadlines keep the prior estimate.
- **Preemption** (`SOUP_SHARED_PREEMPTION`, off): a non-urgent batch job with the most slack is suspended to CPU at a committed step boundary when a fast job waits, cannot be admitted anywhere, and no GPU is idle. Bounded by per-job budget, minimum quantum and `max_suspended_jobs`. Resume restores adapter, AdamW moments, cursor and loss scale exactly (CPU-tested).
- **Metrics** (`/v1/stats`): queue depth, admission delay per tier, deferral reasons, preemptions/resumes, per-worker passes/busy/idle, per-GPU pass occupancy, padding ratio, OOM/overflow/fallback counters, and the effective non-sensitive configuration (`config`: profile, engine mode, pool and budget knobs). Aggregates only: no ids, tokens, paths or text.

### Known limitations

- Estimates use characters/4 as a token proxy and uncalibrated constants. Urgency and fast deadlines are therefore rough until they are calibrated on T4s.
- There is no cross-GPU load balancing beyond "the first idle worker takes the next job", and no affinity or locality.
- The streak counter is global, not per worker.
- Preemption is cooperative. The real engine implements exact resume, but it is disabled by default until it is verified on Kaggle, so in production `should_yield` currently has no effect.
- Single engine: OOM during a job fails that job (and frees its state). The shared engine retries with smaller passes.
- Shared engine: a job's numerics depend at the ULP level on which neighbours shared its passes (padding width, kernel choice). Results are not bitwise reproducible across runs, and differ slightly from Phase 2 when neighbours are present. Under `isolate`, rows accepted before an overflow keep their contribution, so the step equals Phase 2's only up to rounding.
- Shared engine: a single-row OOM caused by neighbours' memory fails the job that owned the row. Memory admission is the guard; the activation constant is uncalibrated (H13).
- Shared engine: completion (export, tar, fsync) runs on the GPU worker thread; tokenization at admission also blocks passes (Phase 5).
- Planner padding: rows of a pass share the widest row's length; the padding ratio is reported, not minimized (packing is Phase 5).
- All state lives in memory. A process restart loses every job (acceptable for the competition harness).
- Artifacts are not garbage-collected.
- `POST` returns 503 until the backend is ready. This is a deliberate choice: accepting jobs that can never run would be worse.

## Production vs test separation

- `src.main:app` always uses `engine.factory.build_production_engine`. With the GPU stack installed it builds `GpuTrainingEngine`; otherwise it builds `UnavailableEngine` (as on the local dev machine). In that case, and whenever a device fails to start, `/v1/stats` and `POST` return 503, no workers start, and no adapter can be produced.
- GPU integration tests live in `tests/gpu/`, carry the `gpu` marker and are **deselected** unless `--run-gpu` is given. The summary prints how many were not run. With `--run-gpu`, missing CUDA is a failure, not a skip.
- The `FakeEngine` lives only in `tests/fakes.py`. A test parses every module under `src/` and fails if any of them imports `tests` or mentions `FakeEngine`.

## Phase 5 additions (implemented, CPU-tested; GPU-unverified)

Every item is a setting; `stable`, `conservative-shared` and `experimental` keep the Phase 4 values.

**Completion path** (`src/workers/completion.py`, `src/adapters/store.py`, `src/adapters/export.py`):
`engine.train` → (optional) deferred export closure → `Completer` → `ArtifactStore.publish` → `package_adapter` → `Job.mark_done`.
- `package_adapter` validates the adapter files, checks free space against the reserve, writes a temporary tar, fsyncs it, re-reads it to verify, then `os.replace`s it into place and fsyncs the directory.
- A job is `done` only after that returns. Any failure marks the job `failed` with a classified reason; no job is left `running`.
- With `async_export`, the GPU thread only takes a CPU copy of the adapter. A bounded writer thread per worker does the file work in submission order.

**Startup** (`GpuTrainingEngine.start`, `StartupPolicy`):
- In sequential mode, all CUDA contexts are created on the startup thread first. Each device is then loaded, warmed up and health-checked in turn.
- A failed device is closed and retried until the retry count or the deadline runs out, then the engine fails fast. The engine is ready only if every device is.
- `src/main.py` can turn a failed startup into process exit code 3, and `run.sh` restarts the process a bounded number of times.

**Loss** (`src/engine/loss.py`, `src/engine/supervision.py`): there are two implementations of the same objective. `full_logits_ce` is the reference and unchanged. `answer_only_ce` gathers hidden states at the supervised positions before `lm_head`. Both the single trainer and the shared backend call `segment_ce`. `supervision` is torch-free.

**Adaptive sharing** (`shared_plan.SharePolicy`, `shared_plan.PassCostModel`, `shared_core`):
- Sharing changes only which rows go into which physical pass. Per-job normalization, staging, commits and AdamW are untouched, so exactness holds for any mix of shared and single passes. The CPU exact backend checks this.
- The planner bounds the leader's slowdown using a pass-cost model learned from measured pass times.
- Admission (`PoolAdmissionView.slot_reason`) keeps large batch jobs out of busy pools. The scheduler stops later batch jobs from overtaking them (`behind_large`).

**Ordering** (`src/scheduler/ordering.py`): `deadline_count` uses Moore-Hodgson over the batch queue with m machines and an aging guard. It is used for the queue (`next_job`/`admit`) and for the order inside a pool. Inputs are only the service's own estimates and deadlines.

**Instrumentation:** `PhaseTimer` records CUDA events per phase when `SOUP_PROFILE_TIMING` is set. Otherwise it is a no-op.
