#!/usr/bin/env bash
# Start the Soup multi-LoRA backend on 127.0.0.1:8000 (Kaggle 2 x T4).
#
#   1. install pinned dependencies (network allowed only before readiness);
#   2. remove torchao (Kaggle's 0.10 breaks PEFT LoRA);
#   3. download Qwen/Qwen3-0.6B into the HF cache;
#   4. switch every HF library to offline mode;
#   5. exec uvicorn (single process). The service loads the model on both
#      GPUs, runs a warmup training step on each, and only then answers
#      GET /v1/stats with 200.
#
# Total budget before readiness: 300 s (not yet measured; see docs/progress.md).
# Dev knobs: SOUP_SKIP_INSTALL=1 skips pip; PYTHON selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
t0=$(date +%s)
log() { echo "[run.sh +$(( $(date +%s) - t0 ))s] $*"; }

if [ "${SOUP_SKIP_INSTALL:-0}" != "1" ]; then
  log "installing pinned dependencies"
  "$PYTHON" -m pip install -q --disable-pip-version-check -r requirements.txt -r requirements-gpu.txt
  "$PYTHON" -m pip uninstall -y -q torchao >/dev/null 2>&1 || true
fi

export HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

MODEL_ID="${SOUP_MODEL_ID:-Qwen/Qwen3-0.6B}"
log "downloading ${MODEL_ID}"
SOUP_MODEL_PATH="$("$PYTHON" - "$MODEL_ID" "${SOUP_MODEL_REVISION:-}" <<'EOF'
import sys
from huggingface_hub import snapshot_download
model_id, revision = sys.argv[1], sys.argv[2] or None
print(snapshot_download(model_id, revision=revision))
EOF
)"
export SOUP_MODEL_PATH SOUP_MODEL_ID="$MODEL_ID"
log "model at ${SOUP_MODEL_PATH}"

# No network after this point.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

log "starting API"
exec "$PYTHON" -m uvicorn src.main:app \
  --host "${SOUP_HOST:-127.0.0.1}" \
  --port "${SOUP_PORT:-8000}" \
  --workers 1 \
  --no-access-log \
  --log-level "${SOUP_LOG_LEVEL:-info}"
