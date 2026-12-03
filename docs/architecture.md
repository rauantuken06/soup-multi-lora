# Architecture (Phase 1)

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
                engine/factory.py     production engine (Phase 1: UnavailableEngine)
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
- Phase 1 workers are threads. Phase 2 may move each GPU into its own process behind the same `Scheduler` and `TrainingEngine` interfaces; Python threads are acceptable when CUDA kernels release the GIL, but this is unverified (see H1).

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
- Preemption is cooperative and only as good as the engine's resume support. The fake engine in tests resumes from `done_steps`; a real engine must also keep LoRA, AdamW and RNG state.
- All state lives in memory. A process restart loses every job (acceptable for the competition harness).
- Artifacts are not garbage-collected.
- `POST` returns 503 until the backend is ready. This is a deliberate choice: accepting jobs that can never run would be worse.

## Production vs test separation

- `src.main:app` always uses `engine.factory.build_production_engine`, which returns `UnavailableEngine` in Phase 1. As a result, `/v1/stats` returns 503, `POST` returns 503, no workers start, and no adapter can be produced.
- The `FakeEngine` lives only in `tests/fakes.py`. A test parses every module under `src/` and fails if any of them imports `tests` or mentions `FakeEngine`.
