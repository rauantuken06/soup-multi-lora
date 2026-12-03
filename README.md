# Soup multi-LoRA training backend

A multi-tenant LoRA fine-tuning service for **Qwen/Qwen3-0.6B** on Kaggle with 2 x T4 GPUs.

**Status: Phase 2 (single-LoRA GPU engine) is implemented and GPU-validated on Kaggle 2 x T4 (all CPU and GPU tests pass). The official harness has not been run yet, so no competition score exists.**
- Each GPU keeps one frozen FP16 base model and trains one job at a time with exact competition semantics.
- `/v1/stats` returns 200 only when both GPUs have loaded the model and finished a warmup step.
- On a machine without the GPU stack, the service reports not ready (503).

## Quick start (local, CPU only)

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest                # CPU suite; GPU tests are deselected and listed as NOT run
```

Do not install `requirements-gpu.txt` locally.

## Kaggle (T4 x2)

- **Service:** `bash run.sh` installs pinned dependencies, removes torchao, downloads the model, goes offline, and serves on `127.0.0.1:8000`.
- **Smoke test:** run `notebooks/phase2_smoke.ipynb` (instructions are in its first cell).
- **GPU tests only:** `python -m pytest tests/gpu --run-gpu -v -s`.

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/jobs` | Submit a job → `{job_id, token, tier, deadline}`; 400 on any invalid input |
| GET | `/v1/jobs/{id}` | `Authorization: Bearer <token>` → `{status, done_steps, total_steps, loss, done_at}` |
| GET | `/v1/jobs/{id}/adapter` | Bearer → tar with `adapter_config.json` and `adapter_model.safetensors`; 409 until done |
| GET | `/v1/stats` | 200 only when ready; aggregate counters and per-GPU memory only |

Every auth failure, and every unknown job, returns the same 404.

## Configuration

Set `SOUP_*` environment variables (see `src/core/config.py`). The main ones:
- `SOUP_DATA_DIR`: where artifacts are stored.
- `SOUP_NUM_WORKERS`: default 2, one per GPU.
- `SOUP_MODEL_PATH`: set by `run.sh`.
- `SOUP_MICRO_TOKEN_BUDGET`: default 2048.
- `SOUP_ENGINE_PREEMPTION`: default off.

## Docs

- `AGENTS.md`: rules, constraints, conventions, Git workflow, roadmap
- `docs/requirements.md`: the contract and reference findings
- `docs/architecture.md`: design, engine, scheduling, limitations
- `docs/hypotheses.md`: performance hypotheses and measured results
- `docs/progress.md`: phase log, with what is verified and what is not

Third-party code: soup-cli 0.78.0 (Apache-2.0) is used at runtime for formatting and labels.
