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
| `GET /v1/stats` | none | 200 only when the backend is ready (both GPUs loaded and warmed up) | 503 otherwise |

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

## Reference findings (Phase 2)

These were read from the harness kit (`soup_ref.py`, `stand_*.py`, `run_stand.sh`, `contest.json`, `backend-brief-en.pdf`) and from the **source of the soup-cli 0.78.0 wheel**. The wheel was downloaded only to read the source; it was not installed locally. The production service never reads harness files.

| Topic | Reference behavior | Our implementation |
|---|---|---|
| Baseline trainer | `soup train`, `backend: transformers`, `task: sft`, `train_on_responses_only: true`, `quantization: none`, `scheduler: constant`, `warmup_ratio: 0`, `optimizer: adamw_torch`, LoRA dropout 0, `bias: none`, no rsLoRA/DoRA. Soup defaults: `weight_decay 0.01`, `max_grad_norm 1.0`. On T4 it trains in fp16 AMP. | Same hyperparameters; our own loop (see `docs/architecture.md`). |
| Alpaca → messages | `soup_cli.data.formats._convert_alpaca`: user = `f"{instruction}\n{input}".strip()` if input else `instruction`; assistant = `output`. | We call soup's `format_to_messages(row, "alpaca")` directly. |
| Labels | `soup_cli.data.loss_mask.build_assistant_only_labels(messages, tok, max_length=max_len)`. Qwen3's template has no `{% generation %}` markers, so soup takes the fallback path: the token delta between rendering `[user]` and `[user, assistant]` (`add_generation_prompt=False`, `add_special_tokens=False`). That delta is the assistant header, `<think>\n\n</think>\n\n`, the answer, `<|im_end|>` and the trailing newline. Everything else is -100. | We call the same function with the same arguments as the harness's `Fitter.encode` and its evaluation code. |
| Truncation | The first `max_length` tokens of both ids and labels. There is no special EOS handling. | Same (soup's function). |
| Causal shift | Loss compares `logits[:, :-1]` with `labels[:, 1:]`; the token count is `(labels[:,1:] != -100).sum()`. | Same. Step loss = Σ CE / N over the whole logical step. |
| Rows without targets | soup raises `NoCausalLossTargetError` and `soup train` aborts. The harness generator keeps only rows with ≥ 4 shifted targets. | The job fails with `NoSupervisedTokensError` (mirrors the reference; never silently drops rows). |
| Microbatching | `micro_split`: the largest divisor `mb` of `batch_size` with `mb * max_len ≤ 2048`, plus gradient accumulation. | Logical step preserved. Microbatches are packed by **real padded length** ≤ 2048 tokens (never more memory than the reference), and accumulation is token-weighted exactly. |
| Example order | HF `RandomSampler`; the brief says order is free. | `random.Random(seed)` permutation per epoch. |
| Evaluation | `PeftModel.from_pretrained(fp16 base)`, fp16 autocast, mean CE per answer token on 32 held-out rows. | The export is verified by loading it with PEFT on Kaggle. |
| Isolation | A canary and a garbage neighbour across two rounds; repeated jobs (same data and seed) are flagged if they finish suspiciously fast. | Fresh adapter per job, per-job generators; no result cache. |
| Dependencies | `pip install 'soup-cli[train]==0.78.0'`, `pip uninstall -y torchao`. soup 0.78.0 requires transformers ≥ 5.16.1, < 6; peft ≥ 0.20, < 1; trl ≥ 0.29, < 1; torch ≥ 2.6. | `requirements-gpu.txt` + `run.sh`. |

### Unresolved or unverified

1. **Exact library versions used by the reference.** These are unknown. `requirements-gpu.txt` pins the newest versions released before 2026-11-29 within soup's ranges. Not yet verified on Kaggle.
2. **Gradient-accumulation weighting inside HF Trainer/TRL** is assumed token-weighted (`num_items_in_batch`) but was not verified against the transformers source. We implement what the brief mandates: the gradient of the step's token-mean loss.
3. **fp16 overflow handling.** HF's `GradScaler` *skips* an overflowed step. We *recompute* it at half the loss scale, so every step is applied. The quality effect is unmeasured (H8).
4. **Kaggle's torch version** and its compatibility with transformers 5.24.1.
5. **Startup time** (pip install + download + two model loads + warmup) against the 300 s budget.
6. **SDPA backend on T4** with a padding mask (memory-efficient or math). This affects performance only.

## Training contract (Phase 2+)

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
