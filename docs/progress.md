# Progress log

## Phase 1: Backend foundation (2026-12-03)

Status: **complete (CPU-only)**, merged to `main` through PR #1.

- Implemented the API contract, validation (always 400), uniform-404 bearer auth, the 409 response for adapters that are not ready, and `/v1/stats` readiness gating.
- Implemented the thread-safe job model and registry, the two-tier deterministic scheduler with anti-starvation and a preemption hook, the worker pool, and atomic tar packaging.
- CPU test suite: 144 passed.

## Phase 2: Single-LoRA GPU engine (2026-12-03), branch `feat/single-lora-engine`

Status: **implemented, CPU-validated only. Not yet run on Kaggle.**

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

Next: run `notebooks/phase2_smoke.ipynb` on Kaggle and record the measured numbers here (and in `docs/hypotheses.md` where they apply), then open the Phase 2 PR.
