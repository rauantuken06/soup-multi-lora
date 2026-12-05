#!/usr/bin/env bash
# Start the Soup multi-LoRA backend on 127.0.0.1:8000 (Kaggle 2 x T4).
#
#   1. install pinned dependencies (network allowed only before readiness);
#   2. remove torchao (Kaggle's 0.10 breaks PEFT LoRA);
#   3. download Qwen/Qwen3-0.6B into the HF cache;
#   4. switch every HF library to offline mode;
#   5. run uvicorn (single process; bounded restart on startup failure). It loads the model on both
#      GPUs, runs a warmup training step on each, and only then answers
#      GET /v1/stats with 200.
#
# Total budget before readiness: 300 s from the start of this script, shared by install,
# download, GPU startup and restarts (official stable runs: ready in 14-16 s with a warm cache
# and preinstalled pins). A failed GPU startup is retried in a fresh process (loop below).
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

# Startup reliability (Phase 5). If the GPU engine cannot start (e.g. a CUDA driver
# error on one device), the app exits with uvicorn's startup-failure code 3 instead of
# serving 503 forever, and this loop starts a fresh process (fresh CUDA contexts), at
# most SOUP_MAX_STARTS times. Any other exit (normal shutdown, a signal) ends the script
# with that status.
#
# One readiness budget for everything: SOUP_READY_BUDGET_S (harness: 300 s) is counted from
# the start of this script, so pip, the model download, GPU initialization and every restart
# share it. Each attempt gets the remaining time (minus SOUP_READY_MARGIN_S) as its in-process
# startup deadline (SOUP_STARTUP_DEADLINE_S, never more than its configured value); no attempt
# starts with less than SOUP_MIN_ATTEMPT_S left.
export SOUP_EXIT_ON_STARTUP_FAILURE="${SOUP_EXIT_ON_STARTUP_FAILURE:-1}"
MAX_STARTS="${SOUP_MAX_STARTS:-3}"
READY_BUDGET_S="${SOUP_READY_BUDGET_S:-300}"
READY_MARGIN_S="${SOUP_READY_MARGIN_S:-20}"
MIN_ATTEMPT_S="${SOUP_MIN_ATTEMPT_S:-45}"
DEADLINE_CAP_S="${SOUP_STARTUP_DEADLINE_S:-240}"
child=0
forward() {
  if [ "$child" -gt 0 ]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi
  exit 143
}
trap forward TERM INT

attempt=1
while :; do
  elapsed=$(( $(date +%s) - t0 ))
  remaining=$(( READY_BUDGET_S - READY_MARGIN_S - elapsed ))
  if [ "$remaining" -lt "$MIN_ATTEMPT_S" ]; then
    log "only ${remaining}s of the ${READY_BUDGET_S}s readiness budget left (need ${MIN_ATTEMPT_S}s); giving up"
    exit 3
  fi
  deadline=$(( remaining < DEADLINE_CAP_S ? remaining : DEADLINE_CAP_S ))
  export SOUP_STARTUP_DEADLINE_S="$deadline"
  log "starting API (attempt ${attempt}/${MAX_STARTS}, startup deadline ${deadline}s)"
  "$PYTHON" -m uvicorn src.main:app     --host "${SOUP_HOST:-127.0.0.1}"     --port "${SOUP_PORT:-8000}"     --workers 1     --no-access-log     --log-level "${SOUP_LOG_LEVEL:-info}" &
  child=$!
  set +e
  wait "$child"
  rc=$?
  set -e
  child=0
  if [ "$rc" -ne 3 ]; then
    log "API exited with status ${rc}"
    exit "$rc"
  fi
  if [ "$attempt" -ge "$MAX_STARTS" ]; then
    log "GPU engine failed to start ${attempt} time(s); giving up"
    exit 3
  fi
  attempt=$(( attempt + 1 ))
  log "GPU engine failed to start; restarting in a fresh process"
  sleep 2
done
