#!/usr/bin/env bash
# deploy.sh — Helper for deploying CPL workers to remote hosts.
# Usage:
#   bash scripts/deploy.sh <worker_host> <stage_id> [port] [config]
#
# Prerequisites:
#   - SSH access to the worker host
#   - Python 3.10+ and pip available on the worker
#   - The project directory synced to the worker (e.g. via rsync)

set -euo pipefail

WORKER_HOST="${1:?Usage: deploy.sh <worker_host> <stage_id> [port] [config]}"
STAGE_ID="${2:?Usage: deploy.sh <worker_host> <stage_id> [port] [config]}"
PORT="${3:-50051}"
CONFIG="${4:-configs/qwen2_5_1_5b.yaml}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
REMOTE_DIR="/opt/cpl"

echo "═══════════════════════════════════════════════════════════"
echo "  CPL Worker Deployment"
echo "  Host:     $WORKER_HOST"
echo "  Stage:    $STAGE_ID"
echo "  Port:     $PORT"
echo "  Config:   $CONFIG"
echo "═══════════════════════════════════════════════════════════"

# 1. Sync project files
echo "[1/3] Syncing project files to $WORKER_HOST:$REMOTE_DIR ..."
rsync -az --exclude '__pycache__' --exclude '.git' --exclude '*.egg-info' \
    "$PROJECT_ROOT/" "$WORKER_HOST:$REMOTE_DIR/"

# 2. Install dependencies
echo "[2/3] Installing dependencies on remote host ..."
ssh "$WORKER_HOST" "cd $REMOTE_DIR && pip install -e . 2>&1 | tail -3"

# 3. Start worker
echo "[3/3] Starting worker (stage $STAGE_ID on port $PORT) ..."
ssh "$WORKER_HOST" "cd $REMOTE_DIR && nohup cpl worker \
    --config '$CONFIG' \
    --stage-id $STAGE_ID \
    --port $PORT \
    > /tmp/cpl-worker-stage${STAGE_ID}.log 2>&1 &"

echo ""
echo "Worker started. Check logs: ssh $WORKER_HOST tail -f /tmp/cpl-worker-stage${STAGE_ID}.log"
echo "Health check: grpcurl -plaintext $WORKER_HOST:$PORT cpl.pipeline.PipelineWorker/HealthCheck"
