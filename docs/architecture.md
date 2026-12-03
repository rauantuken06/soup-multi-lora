# Architecture (Phase 2)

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

### Phase 3 hooks
`LoraHost` is the single place where adapters meet the base model. Multi-adapter batching extends it from "one adapter" to "adapters with row ranges". `Scheduler.next_jobs` already returns several jobs, and the trainer's per-adapter clipping and optimizers are already independent objects.

## Scheduling policy (deterministic, Phase 1)

For each dispatch:

1. If a batch job waits and it is **urgent** (`now + margin + est_remaining >= deadline`), **or** `max_fast_streak` fast jobs were dispatched in a row while batch work waited, dispatch the batch head.
2. Otherwise, dispatch the fast job with the earliest deadline (ties go to arrival order, then admission sequence).
3. Otherwise, dispatch the batch job with the earliest deadline, which is FIFO.

**Preemption hook:** at each optimizer-step boundary the engine may call `ctx.should_yield()`. It returns true only for a non-urgent batch job, under its preemption budget, while a fast job waits and no worker is idle. A paused job keeps its done steps and its original queue key, so it does not lose its place in line. Engines must keep the full training state to resume exactly.

**Multi-adapter batching:** `Scheduler.next_jobs(worker_id, max_jobs)` already applies the policy to each pick. Workers currently request one job at a time.

### Known limitations

- Estimates use characters/4 as a token proxy and uncalibrated constants. Urgency and fast deadlines are therefore rough until they are calibrated on T4s.
- There is no cross-GPU load balancing beyond "the first idle worker takes the next job", and no affinity or locality.
- The streak counter is global, not per worker.
- Preemption is cooperative. The real engine implements exact resume, but it is disabled by default until it is verified on Kaggle, so in production `should_yield` currently has no effect.
- OOM during a job fails that job (and frees its state). There is no automatic retry with smaller microbatches yet.
- All state lives in memory. A process restart loses every job (acceptable for the competition harness).
- Artifacts are not garbage-collected.
- `POST` returns 503 until the backend is ready. This is a deliberate choice: accepting jobs that can never run would be worse.

## Production vs test separation

- `src.main:app` always uses `engine.factory.build_production_engine`. With the GPU stack installed it builds `GpuTrainingEngine`; otherwise it builds `UnavailableEngine` (as on the local dev machine). In that case, and whenever a device fails to start, `/v1/stats` and `POST` return 503, no workers start, and no adapter can be produced.
- GPU integration tests live in `tests/gpu/`, carry the `gpu` marker and are **deselected** unless `--run-gpu` is given. The summary prints how many were not run. With `--run-gpu`, missing CUDA is a failure, not a skip.
- The `FakeEngine` lives only in `tests/fakes.py`. A test parses every module under `src/` and fails if any of them imports `tests` or mentions `FakeEngine`.
