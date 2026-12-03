# Soup multi-LoRA training backend

A multi-tenant LoRA fine-tuning service for **Qwen/Qwen3-0.6B** on Kaggle with 2 x T4 GPUs.

**Status: Phase 1 (backend foundation).** The API, auth, scheduler, workers and artifact packaging are implemented and tested on CPU. The GPU training engine is **not implemented yet**, so the production service reports **not ready** (`/v1/stats` returns 503) and accepts no jobs.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest                # CPU-only test suite
./run.sh                        # serves 127.0.0.1:8000
```

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/jobs` | Submit a job → `{job_id, token, tier, deadline}`; 400 on any invalid input |
| GET | `/v1/jobs/{id}` | `Authorization: Bearer <token>` → `{status, done_steps, total_steps, loss, done_at}` |
| GET | `/v1/jobs/{id}/adapter` | Bearer → tar with `adapter_config.json` and `adapter_model.safetensors`; 409 until done |
| GET | `/v1/stats` | 200 only when ready; aggregate counters only |

Every auth failure, and every unknown job, returns the same 404.

## Configuration

Set `SOUP_*` environment variables (see `src/core/config.py`). The main ones are `SOUP_DATA_DIR` (where artifacts are stored), `SOUP_NUM_WORKERS` (default 2, one per GPU) and `SOUP_BATCH_DEADLINE_S` (default 360).

## Docs

- `AGENTS.md`: rules, constraints, conventions, roadmap
- `docs/requirements.md`: the full contract
- `docs/architecture.md`: design, scheduling policy, limitations
- `docs/hypotheses.md`: performance hypotheses (all Pending)
- `docs/progress.md`: phase log
