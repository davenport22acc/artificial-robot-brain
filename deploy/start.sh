#!/bin/bash
# One machine: the brain API and the Sophie worker share localhost.
set -u
cd /app
mkdir -p "$(dirname "${BRAIN_PATH:-/data/robot.npz}")"
port="${PORT:-8080}"

uvicorn brain.service:create_app --factory --host 0.0.0.0 --port "$port" &
api_pid=$!

cleanup() {
  kill "$api_pid" "$worker_pid" 2>/dev/null || true
}
trap cleanup TERM INT
worker_pid=""

for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:${port}/health" >/dev/null; then
    break
  fi
  sleep 1
done

if [ -n "${MAZED_API_KEY:-}" ]; then
  python -m mazed.v4 start &
  worker_pid=$!
fi

wait "$api_pid"
status=$?
cleanup
exit "$status"
