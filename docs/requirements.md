# Requirements

Source of truth for the competition contract as understood in Phase 1.
The official harness is never modified, and the service never reads harness files.

## Target

- Multi-tenant LoRA fine-tuning service for **Qwen/Qwen3-0.6B**.
- Hardware: Kaggle, 2 x Tesla T4 (15 GB each). **Both GPUs must be used** in the final implementation.
- Goal: competition score **>= 1.20** while passing all API, quality, isolation and delivery checks.
- Listens on `127.0.0.1:8000`. No network access after the service reports ready.

## API contract

| Endpoint | Auth | Success | Errors |
|---|---|---|---|
| `POST /v1/jobs` | none | 200 `{job_id, token, tier, deadline}` | 400 for any invalid or malformed request (never 422); 503 while the backend is not ready |
| `GET /v1/jobs/{id}` | Bearer | 200 `{status, done_steps, total_steps, loss, done_at}` | 404 (uniform) |
| `GET /v1/jobs/{id}/adapter` | Bearer | 200 uncompressed tar | 404 (uniform), 409 if not done |
| `GET /v1/stats` | none | 200 only when the backend is ready | 503 otherwise |

- `status` is one of `queued | running | done | failed`.
- `total_steps = ceil(len(examples) / batch_size) * epochs`.
- The service generates `job_id` itself; the client-supplied `job_id` is not used as the key, so duplicate client IDs create independent jobs.
- Tokens are 256-bit random values from `secrets`, compared with `hmac.compare_digest`.
- A missing, malformed, wrong or another job's token, or an unknown job ID, all return the identical 404 body `{"detail": "Not Found"}`.
- The adapter tar contains exactly two regular root files: `adapter_config.json` and `adapter_model.safetensors`.
- A job becomes `done` only after the tar has been written and atomically renamed into place.

### Validated parameter space

| Field | Rule |
|---|---|
| `tier` | `"fast"` or `"batch"` |
| `lora.r` | integer 4–64 |
| `lora.alpha` | must equal `2 * r` (an integral float is accepted) |
| `lora.targets` | non-empty, unique, a subset of `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` |
| `train.lr` | number in [1e-4, 2e-4] |
| `train.epochs` | integer 1–2 |
| `train.batch_size` | integer 1–16 |
| `train.max_len` | integer 128–1024 |
| `train.seed` | integer within the range `torch.manual_seed` accepts |
| `examples` | non-empty list of `{instruction: str (non-empty), input?: str or null, output: str (non-empty)}` |

Booleans are never accepted as numbers. Unknown extra fields are ignored. Small datasets (fewer than 32 examples) are valid. The only non-contract limits are configurable abuse guards (`SOUP_MAX_EXAMPLES`, default 100k; `SOUP_MAX_REQUEST_BYTES`, default 256 MiB). No limits are tied to particular benchmark scenarios.

### Deadlines

- Batch: `arrival + 360 s`.
- Fast: `arrival + max(60 s, safety * estimated_work)`. This is a service-side estimate only; the harness computes its own deadlines.

## Training contract (Phase 2+; documented, not implemented)

- Frozen Qwen/Qwen3-0.6B base model with FP16 weights and **no lower-bit quantization**.
- LoRA weights and optimizer states in FP32 (initial design).
- Per-job independence: separate LoRA parameters, gradients, AdamW states and RNG seeds.
- Every job trains fresh. No adapter, partial-result or training-result reuse across jobs.
- AdamW: betas (0.9, 0.999), eps 1e-8, weight decay 0.01.
- Gradient clipping to norm 1.0, **per adapter**.
- Constant learning rate, no warmup, no early stopping.
- LoRA dropout 0. A uses Kaiming-uniform initialization and B is zero-initialized (PEFT default).
- Loss weighted over answer tokens only, matching the reference definition.
- Prompt formatting with `soup-cli==0.78.0`.
- PEFT-compatible `adapter_config.json` and `adapter_model.safetensors`.
- The model and tokenizer must be cached locally before readiness; no downloads after ready.
