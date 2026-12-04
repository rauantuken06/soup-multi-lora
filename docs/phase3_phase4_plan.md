# Phase 3 and Phase 4 plan: shared multi-LoRA engine and dynamic GPU scheduling

Branch: `feat/multi-lora-engine` (from `main` at `436d86a`).
Baseline on the branch point: CPU suite 296 passed, 10 GPU tests deselected.

Status legend: **[ ]** not started, **[x]** implemented and CPU-tested, **[GPU]** prepared, GPU validation pending.

## Design decisions (summary; full text in `docs/architecture.md`)

1. **Pure-Python orchestration, thin torch backend.** Torch is not installed locally, so the planner, the
   routing table, the per-job transaction logic and the memory model are torch-free modules tested on CPU.
   The torch part (`shared_backend.py`, the routed hook in `lora.py`) only executes a planned pass, stages
   per-job gradients and commits AdamW steps. CPU tests drive the real orchestrator through a test-only
   numeric fake backend with fault injection.
2. **Routing through forward hooks, not replacement modules.** AGENTS.md forbids mutating base modules, and
   the Phase 2 hook is GPU-verified. A routed hook adds `scale_i * B_i(A_i(x[s_i:e_i]))` to each contiguous
   row range of a job that targets the module, and passes other rows through unchanged
   (`torch.cat` of per-range pieces; no in-place writes). A single segment covering all rows performs the same
   per-row operations as the Phase 2 hook.
3. **Transactional gradient staging.** During a pass, `p.grad` only ever holds that pass's contribution. Each
   job keeps a separate FP32 accumulator of unscaled, finite contributions for its current logical step.
   Optimizer state changes only at commit. An aborted pass (OOM or error) therefore never touches the
   accumulators or the optimizer state.
4. **Per-job loss normalization and scales.** The shared objective is `sum_i s_i * CE_sum_i / N_step_i`, where
   `N_step_i` is job i's supervised-token count for the **whole logical step** and `s_i` is job i's loss scale.
   Rows are independent sequences, so `dL/dtheta_i` depends only on job i's rows.
5. **Overflow policy `isolate` (default) or `replay`.** In `isolate`, a job whose contribution is non-finite has
   only its own contribution discarded, halves its own scale and redoes only its own rows; finite neighbors are
   kept. In `replay`, any overflow discards the whole pass. Neither policy skips a step.
6. **OOM.** If a pass raises OOM, it is aborted (staged gradients dropped, cache emptied) and retried with half
   the token budget, down to a single row. A single row that still runs out of memory fails only its own job.
   If OOM happens inside an optimizer step, that job fails, because its AdamW state may be partially updated.
7. **Single-adapter fallback.** An unexpected pass error is retried once per participating job alone, and a job
   that fails alone fails by itself. The stable profile keeps the Phase 2 engine (`SOUP_ENGINE_MODE=single`).
8. **Scheduling.** Each GPU has a pool of active jobs. Workers admit jobs between passes, so routing never
   changes mid-pass. Admission honors tier policy, batch aging, least-loaded GPU balancing, slot limits (with
   an extra slot for fast jobs) and a conservative memory model. Within a pool, least-slack-first ordering
   decides who gets the token budget first.
9. **Preemption.** Eviction only at a committed step boundary with no partial accumulation. State moves to CPU
   and resumes exactly. It is configurable and **off by default** until verified on GPU.
10. **Default profile stays `stable`** (the GPU-verified Phase 2 engine) until the shared engine passes Kaggle
    validation. `SOUP_PROFILE=conservative-shared` switches everything with one variable.

## Phase 3 checklist

- [x] Settings: engine mode, profiles, shared budget, active-adapter limit, fast extra slots, memory model,
      overflow policy, retry limits, fallback, validation (400-free; startup-time `ValueError`).
- [x] `engine/routing.py`: per-module row segments from the batch layout; contiguity and coverage checks.
- [x] `engine/shared_plan.py`: physical batch planner (real padded shape, budget, priority order, forward
      progress, per-job contiguous segments, only the current logical step of each job).
- [x] `engine/shared_core.py`: per-job progress, transactional pass, isolate/replay overflow, OOM retry with
      budget reduction and cooldown, unexpected-error solo fallback, commit, step reports, metrics.
- [x] `engine/memory.py`: LoRA parameter counts from module dims, per-adapter state bytes, activation budget,
      `fits()` for admission, single-job guarantee.
- [x] `engine/lora.py`: routed attach (`LoraHost.attached_routes`), same detach guarantees.
- [x] `engine/shared_backend.py` (torch): slots, pass execution, staged gradients, accept/discard/abort,
      batched commit with one sync, export, suspend/resume to CPU.
- [x] `engine/shared_session.py`: device session (encode, slot creation, admission fit, load, suspend).
- [x] `engine/shared_engine.py`: `SharedGpuEngine` (readiness reused from Phase 2, sessions, suspended store).
- [x] `engine/runtime.py`: `shared_session()`, shared warmup, memory stats.
- [x] `engine/factory.py`: picks single or shared engine from settings; never a fake.
- [x] CPU tests: planner, routing, core math with fake backend (normalization, accumulation, remainders,
      epochs), overflow and OOM fault injection, fallback, memory model, config, counters.
- [GPU] GPU tests: routing math (FP32 control), single-adapter equivalence with Phase 2, shared vs alone
      gradients, heterogeneous jobs, isolation (garbage neighbour, canary), base immutability, PEFT export,
      overflow injection, memory budget, OOM recovery, pass-count reduction.

## Phase 4 checklist

- [x] Adaptive estimator: observed seconds per token (EMA) scales remaining-work estimates.
- [x] Scheduler admission API for pools: policy order without overtaking, slot limits, fast extra slot,
      memory predicate, deferral reasons, idle-GPU preference, least-loaded balancing, worker snapshots.
- [x] Within-pool order: least estimated slack first, deterministic tie-breaks.
- [x] `workers/pool_worker.py`: continuous admission between passes, prompt export and `mark_done`, failure
      isolation, worker-level error recovery, throughput reporting, optional preemption.
- [x] Shared preemption: committed-step boundary only, budget, minimum quantum, maximum suspended jobs; off by
      default.
- [x] Scheduler metrics: queue depth by tier, admission delay, deferrals, balance decisions, preemptions and
      resumes, idle time, pass occupancy.
- [x] CPU tests: scheduling scenarios with injectable clocks, admission, balancing, memory deferral, oversize
      fallback, preemption, shutdown, invariants under randomized mixed workloads, API flows with the shared
      fake engine.
- [GPU] GPU tests: dynamic admission on real runtimes, fast arrival during batch work, two-GPU mixed workload,
      shared passes really used.
- [x] Kaggle notebook and generator (`notebooks/phase3_phase4_validation.ipynb`).
- [x] Documentation: AGENTS.md, README.md, architecture, progress, hypotheses, this plan.

## Acceptance gates

A gate is **met** only with the evidence named. "CPU" gates are met now; "GPU" gates need the notebook.

| # | Gate | Evidence | Status |
|---|---|---|---|
| 1 | CPU suite green, no test removed/skipped/weakened | `python -m pytest`: 481 passed, 27 GPU deselected (not counted) | Met (CPU): 482 at the tested commit, 492 after finalization |
| 2 | Exact per-job math in the shared core (normalization, accumulation, remainders, epochs, every row once per step) | `tests/test_shared_core.py` exact `Fraction` reference | Met (CPU) |
| 3 | Fault isolation: overflow, NaN, OOM, unexpected error, commit failure affect only the owning job | `tests/test_shared_core.py`, `tests/test_shared_service.py` | Met (CPU) |
| 4 | Phase 2 path unchanged and still default | `stable` profile, `GpuWorker`, Phase 2 tests; notebook stage 5 | Met on GPU (Kaggle, `7602b6a` + test-only fixes): stage 5, 10 passed |
| 5 | Lone job in shared engine matches Phase 2 trainer | `test_single_job_in_shared_engine_matches_phase2_trainer` (stage 6/8) | Met on GPU (Kaggle, `7602b6a` + test-only fixes): adapter diff 0 |
| 6 | Shared-pass gradients equal per-job reference (fp32 control) and beside neighbours (fp16) | `test_shared_math.py`, `test_step_gradients_beside_heterogeneous_neighbours_match_alone` | Met on GPU (Kaggle, `7602b6a` + test-only fixes): FP32 ≈ 2.064e-7; fp16 B rel 5.0e-3 |
| 7 | Same-GPU isolation: garbage neighbour < 0.03, canary learned only by its job, non-finite neighbour harmless | stage 7 | Met on GPU (Kaggle, `7602b6a` + test-only fixes): garbage −0.001809; canary 6.8011→1.1800; neighbour diff ≈ 0.0003; non-finite 0 |
| 8 | Overflow isolation, memory estimate ≥ measured peak, OOM recovery | stage 9 | Met on GPU (Kaggle, `7602b6a` + test-only fixes): overflow neighbour diff 0; estimate with margin ≥ peak reserved 10.88 GiB (without margin 10.63 GiB: below reserved); 3 OOMs recovered |
| 9 | PEFT loads a shared export; tar has exactly the two files | `test_peft_loads_a_shared_engine_export`, stages 10/11 | Met on GPU (Kaggle, `7602b6a` + test-only fixes): PEFT diff 0; 7/7 and 10/10 valid archives |
| 10 | Dynamic scheduling on 2 GPUs: both used, shared passes happen, fast before long batch | stage 10 | Met on GPU (Kaggle, `7602b6a` + test-only fixes): 10/10 jobs, 5 per GPU, fast done at 4.5–4.9 s |
| 11 | HTTP smoke via `run.sh` with `conservative-shared` | stage 11 | Met on GPU (Kaggle, `7602b6a` + test-only fixes): 7/7 jobs, 94/94 steps, ready 12.1 s (cached model) |
| 12 | Quality: val-loss delta vs single engine < 0.1 per job on all comparison workloads | stage 12 | Met on GPU (Kaggle, `7602b6a` + test-only fixes) locally: max |delta| 0.062 (< 0.1). Official quality gate not yet run |
| 13 | Full `tests/gpu` green | stage 13 | Met on GPU (Kaggle, `7602b6a` + test-only fixes): 27 passed, 329.32 s |
| 14 | Default profile switched to a shared profile | Only after gates 4–13 and a measured gain in stage 12 (H10/H11) | Not done: waits for the official baseline (`notebooks/harness_run.ipynb`) |

## Review findings (four independent passes)

No P0 issue was found in any pass. Findings and their dispositions:

**A. Numerical correctness.** No P0/P1.
- Fixed: `init_loss_scale`/`min_loss_scale` must be powers of two, and min ≤ init (startup validation and tests), because per-pass unscaling is exact only then.
- Fixed: an exception other than OOM in one job's clip/step fails only that job (it used to fail every committing job).
- Documented: under `isolate`, rows accepted before an overflow keep their contribution (equal to Phase 2 up to rounding). Batch composition changes numerics at ULP level. Reported loss is a float64 sum of per-pass fp32 sums.

**B. Isolation and concurrency.** No P0. Routing, ownership, RNG, lock order, auth and stats privacy found sound.
- Fixed (P1): an idle GPU could take the whole queue in one admission call; balance is now re-checked before each further pick, and worker snapshots include the load just admitted. Regression test added.
- Fixed: an error during admission no longer loses already-picked jobs. The worker fails any picked job that never reached `running`. Regression tests added.
- Fixed: a failure while handling finished/failed jobs, or inside preemption, could leave jobs `running` forever. Jobs the worker holds outside the session are tracked and failed on recovery. `_fail` marks the job first and makes every cleanup step best effort. Regression test added.
- Fixed: recovery now closes the session (releases every backend slot, including orphans) and builds a new one.
- Open (P2): `registry.create` before `scheduler.submit` during shutdown; shared preemption does not reserve the freed slot (preemption is off by default).

**C. Memory and recovery.** No P0.
- Fixed: capacity uses free + reserved memory (excludes the CUDA context), not the device total.
- Fixed: OOM-like `RuntimeError`s (cuBLAS alloc) take the OOM path; `empty_cache` after a commit OOM; no `exc_info` logging of failed passes (a retained traceback would pin GPU tensors).
- Open (P1, needs GPU data): the activation constant may underestimate answer-heavy, many-adapter passes (CE temporaries scale with supervised tokens; one logits-gradient branch per segment). Calibrate in stage 9/12 before raising `max_active_adapters`; answer-only logits (Phase 5) removes most of it.
- Open (P1): a single-row OOM caused by neighbours fails the row's job. A solo retry with neighbours suspended is a Phase 5 hardening item; memory admission is the guard.
- Open (P2): an OOM during resume fails the resumed job (preemption off by default).

**D. Performance.** The base runs once per pass for all jobs; one host sync per pass and per commit; admission never blocks a busy pool.
- Recommended after Kaggle validation: make `conservative-shared` the default; try 4–8 slots for tiny/burst-like workloads (memory model is the real limit).
- Deferred to Phase 5: asynchronous export/packaging off the GPU thread; remove the fp32 round-trip cast in LoRA hooks under autocast and the `torch.cat` in routed hooks; create B directly on device; answer-only logits / chunked CE (H3); grouped LoRA matmuls or CUDA graphs for per-segment launch overhead; fused multi-job AdamW (H5); tokenization off the worker thread; pinned-memory collate; packing (H4); the GIL question (H7).

## Finalization after GPU validation (2026-12-04)

- All 14 stages passed on Kaggle at `7602b6a` with local test-only fixes. Two test components polled with client `job_id`s. They are now fixed and covered by `tests/test_http_drivers.py`. Details in `docs/progress.md`.
- The measured "shared-4" comparison mode differed from the `experimental` profile in `balance_margin_s` (5.0 instead of 2.0). The comparison modes now apply each profile's full values from `PROFILES`.
- `/v1/stats` reports the effective non-sensitive configuration (`config`), so runs can verify their profile live.
- Next: the official baseline (`notebooks/harness_run.ipynb`), then Phase 5 (`docs/phase5_backlog.md`).
