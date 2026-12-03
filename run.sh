#!/usr/bin/env bash
# Start the Soup multi-LoRA backend on 127.0.0.1:8000.
# Single uvicorn worker process: job state is held in memory and GPU workers
# are managed inside this process.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
exec "$PYTHON" -m uvicorn src.main:app \
  --host "${SOUP_HOST:-127.0.0.1}" \
  --port "${SOUP_PORT:-8000}" \
  --workers 1 \
  --no-access-log \
  --log-level "${SOUP_LOG_LEVEL:-info}"
