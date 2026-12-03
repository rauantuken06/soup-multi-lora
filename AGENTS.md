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
3. **Phase 3: throughput.** Multi-LoRA shared forward/backward (H2), answer-only logits (H3), length-aware packing (H4), fused AdamW (H5). Measure everything.
4. **Phase 4: scheduling.** Calibrate the estimator on T4s, add deadline-aware dispatch and preemption with a real resume path (H6), and balance load across the 2 GPUs.
5. **Phase 5: hardening.** Offline readiness checks, memory guards (OOM recovery means failing one job, never the service), artifact cleanup, and an end-to-end harness dry run.
