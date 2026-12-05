# AGENTS.md: rules for anyone (human or AI) changing this repo

Soup Backend competition entry: cheap fine-tuning of many LoRAs on one frozen Qwen/Qwen3-0.6B, on Kaggle 2 x T4 (15 GB each). Target score: **>= 1.20**, with every API, quality, isolation and delivery check passing.

## Architecture rules

- One uvicorn process (`run.sh`) serves `127.0.0.1:8000`. All state is in memory.
- Layers: `api` (HTTP only) → `core.service.Services` (composition root) → `core` (jobs, registry), `scheduler`, `workers`, `engine`, `adapters`. Routes contain no business logic.
- The engine is injected. `src/engine/factory.py` is the **only** place that picks the production engine, and it must never fall back to a fake. It builds `GpuTrainingEngine`. If the GPU stack is missing, it returns `UnavailableEngine` and the service stays not-ready.
- Keep the GPU engine layered: pure-Python modules (`formatting`, `batching`, `peft_format`, `gpu_engine`) must not import torch, so they stay CPU-testable. Torch lives only in `lora`, `trainer` and `runtime`.
- Formatting and labels must come from soup-cli 0.78.0's own functions (`format_to_messages`, `build_assistant_only_labels`), never from a re-implementation.
- No engine code may use the global RNG (`torch.manual_seed`, `random.*`). Use per-job `torch.Generator` and `random.Random(seed)`.
- Adapters attach to the base model only through `LoraHost.attached(...)`, which always detaches. Never mutate or replace base modules.
- Test doubles live only in `tests/`. Code under `src/` must never import from `tests/` (enforced by a test).
- A job becomes `done` only after its tar archive has been written atomically **and** all steps have been reported (`Job.mark_done` enforces this).
- Lock order is scheduler → job. Never call into the scheduler while holding a job lock.
- Do not add Redis, PostgreSQL, Celery, Docker, Kubernetes or other infrastructure. Keep dependencies minimal and pinned.

## Competition constraints (must hold in every phase)

API (see `docs/requirements.md` for full detail):
- Invalid input returns **400** (never 422).
- Auth failures of any kind, including an unknown job, return an **identical 404**.
- A protected job that is not done returns **409** on `/adapter`.
- `/v1/stats` returns 200 only when the backend is really ready, and never exposes tokens, examples or client IDs.
- `total_steps = ceil(n / batch_size) * epochs`.
- The tar contains exactly `adapter_config.json` and `adapter_model.safetensors` as regular root files, uncompressed.
- Accept the whole valid parameter space (r 4–64 with alpha = 2r, the 7 target modules, lr 1e-4..2e-4, epochs 1–2, batch 1–16, max_len 128–1024, any integer seed, small datasets). Never special-case benchmark scenarios.

Training (Phase 2+):
- Frozen FP16 base model with no lower-bit quantization. LoRA weights and AdamW states in FP32 to start with.
- Per-job independent parameters, gradients, optimizer states and RNG. Every job trains fresh, with no reuse of adapters or results.
- AdamW(0.9, 0.999, eps 1e-8, wd 0.01), per-adapter gradient-norm clipping at 1.0, constant LR, no warmup, no early stopping.
- LoRA dropout 0, Kaiming-uniform A, zero B. Loss weighted over answer tokens only. Formatting via `soup-cli==0.78.0`. Export must be PEFT-compatible.
- Use both GPUs. No network access after readiness. Never read or modify harness files.

## Code conventions

- Python 3.10+ with type hints everywhere and `from __future__ import annotations`.
- Keep modules small and single-purpose; prefer dataclasses and explicit interfaces (ABC or Protocol).
- Inject clocks and engines; do not read globals in logic that is tested.
- Errors returned to clients carry locations and messages only. Never echo submitted values or tokens, and never log tokens or training text.
- Configuration lives in `src/core/config.py` (`SOUP_*` env vars). Mark uncalibrated constants as such.

## Testing rules

- `python -m pytest` must pass on CPU with no CUDA, no model downloads and no heavy ML packages.
- CUDA tests go in `tests/gpu/` with the `gpu` marker. They are deselected by default and run on Kaggle with `python -m pytest tests/gpu --run-gpu -v -s`. Never turn a missing GPU into a pass or a silent skip.
- Never install torch, transformers, peft or soup-cli locally, and never download model weights locally.
- Every contract rule has a test. Bug fixes come with a regression test.
- Use `tests/fakes.FakeEngine` (test-only) for worker/API flows, and a fake clock for scheduler policy.
- GPU and performance validation runs on Kaggle only. Record the results in `docs/hypotheses.md` with how they were measured. **Never invent numbers.** Untested hypotheses stay `Pending`.

## Git workflow

- Use the **Feature Branch Workflow**. `main` holds only stable, reviewed implementations.
- Never implement new features directly on `main`. Each development phase gets its own feature branch (Phase 2: `feat/single-lora-engine`).
- Check the current branch (`git branch --show-current`) before modifying files.
- Use **Conventional Commits** (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`, ...).
- Run all applicable tests before proposing a commit, and report the exact results.
- Never commit, push, merge, rebase or force-push without the user's explicit approval.
- Never commit credentials, model weights, virtual environments, caches, or generated training artifacts (adapters, tars, checkpoints).
- Update the relevant documentation and `docs/progress.md` before completing a phase.
- Merge completed phases into `main` through Pull Requests, and only after the phase's acceptance criteria are satisfied.
- GPU-dependent phases are not fully validated until they have been tested on Kaggle. Until then, mark them CPU-validated only.

## Roadmap

1. **Phase 1: backend foundation** (done). API, auth, job model, scheduler, workers, packaging, CPU tests, docs.
2. **Phase 2: single-job GPU engine** (merged and GPU-validated on Kaggle 2 x T4: smoke test passed, full `tests/gpu` suite 10/10 including the microbatch diagnostics; H9 confirmed within the tested configurations. The official harness has not been run and no competition score exists; see `docs/progress.md`). Persistent FP16 base per GPU, PEFT-equivalent LoRA, soup-cli formatting, answer-only loss, AdamW per spec, exact step and loss reporting, PEFT export, readiness gated on both GPUs, `requirements-gpu.txt`, `notebooks/phase2_smoke.ipynb`. Real-engine preemption stays off until resume equivalence is verified.
3. **Phase 3: shared multi-LoRA engine** (branch `feat/multi-lora-engine`; implemented, CPU-tested, GPU-validated on Kaggle 2 x T4 at commit `7602b6a` plus local test-only fixes (all 14 notebook stages passed; full `tests/gpu` 27/27); official harness not run). Several jobs' rows in one physical forward/backward over the frozen base (routed LoRA hooks), per-job loss normalization, loss scale, accumulator and AdamW; transactional pass/commit with overflow isolation, OOM retry and single-job fallback; memory-aware admission; profiles `stable` (default, Phase 2), `conservative-shared`, `experimental`. Validation: `notebooks/phase3_phase4_validation.ipynb`.
4. **Phase 4: dynamic scheduling** (same branch; implemented, CPU-tested, GPU-validated on Kaggle 2 x T4 at commit `7602b6a` plus local test-only fixes (all 14 notebook stages passed; full `tests/gpu` 27/27); official harness not run). Continuous admission between passes, fast extra slot, least-slack pool order, adaptive estimator, two-GPU load balancing, shared preemption at committed boundaries (off by default), scheduling metrics.
5. **Official baseline** (done by the project owner on commit `f72bf08`):
   - `stable` 1.1746, all gates passed;
   - `experimental` 0, because the isolation gate failed with `/kaggle/working` full; one startup also hit a CUDA error on cuda:1.

   Evidence: `docs/evidence/official_harness_evidence.zip`, `docs/progress.md`.
6. **Phase 5: performance and reliability** (branch `feat/phase5-optimization`; implemented and CPU-tested only. No GPU test or official run yet.)
   - Atomic validated artifacts with storage-failure classification, and async export.
   - Sequential CUDA startup with retries and a process restart.
   - Answer-only logits, the single-segment fast path, adaptive single/shared execution and deadline-count burst ordering.
   - Candidate profiles `optimized-single`, `optimized-shared` and `adaptive-hybrid`.
   - Validation: `notebooks/phase5_validation.ipynb`, then `notebooks/harness_run.ipynb`.
   - Backlog status: `docs/phase5_backlog.md`.
   - GPU-validated on Kaggle (`phase5_validation.ipynb`, all stages; `docs/evidence/phase5_evidence.zip`).
7. **Submission** (`docs/submission.md`). `PRODUCTION_PROFILE` in `src/core/config.py` is what `run.sh` runs on a clean machine.
   - Candidates: `release/adaptive-hybrid` and `release/optimized-single`, each with a pinned `notebooks/submission_*.ipynb`.
   - A candidate becomes the submission only if its official run passes every gate.

## Phase 5 rules

- Every Phase 5 behaviour is a `SOUP_*` setting. `stable`, `conservative-shared` and `experimental` keep the Phase 4 values (`tests/test_phase5_profiles.py`). A candidate becomes the default only after it passes every official gate with a better score than `stable`'s 1.1746.
- `full_logits_ce` is the reference loss. Keep it unchanged and selectable. `answer_only_ce` must use exactly the positions in `supervision.batch_supervision`. `supervision`, `ordering` and the planner stay torch-free.
- An artifact is published only through `ArtifactStore.publish`, which validates, checks space, writes atomically and verifies. A job is `done` only after it returns. Every failure gets a classified reason, and no job may stay `running`.
- The share policy may change only which rows share a physical pass. It must never touch per-job normalization, staging, commit or the optimizer.
- Ordering uses only the service's own estimates and deadlines. Never use scenario names, harness data or benchmark-specific constants.
- Notebooks keep raw harness outputs outside `/kaggle/working` and delete only path-checked run directories. They never copy previous runs.

## Shared-engine rules (Phase 3+)

- The torch-free modules `shared_plan`, `routing`, `shared_core`, `shared_session` and `memory` must not import torch. Torch lives in `shared_backend`, `lora` and `runtime`.
- A job's loss denominator is its own whole-step supervised-token count. Never pool denominators across jobs.
- Optimizer state changes only at commit. `done_steps` advances only after a successful commit. A job never receives rows of step k+1 before step k commits.
- An overflow, NaN, OOM or commit failure may fail or retry only the jobs it belongs to. Never skip a step.
- Loss scales must be powers of two (validated at startup).
- The default profile stays `stable` until an official harness baseline exists for both `stable` and the shared candidate, and the shared profile passes every official gate with a better score.
- Test and notebook HTTP clients use the server-generated `job_id` from `POST /v1/jobs` for every poll and download. The client `job_id` is only a local correlation key (`tests/http_driver.py`, `tests/test_http_drivers.py`).
- Record GPU evidence with its source (`docs/evidence/`, notebook stage, commit) and note any local modification. Cumulative service counters are not single-run measurements.
