#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT_DIR/.server_pids"
LOG_DIR="$ROOT_DIR/.logs"
mkdir -p "$LOG_DIR"

if [[ -x "/home/qureshi/ml/bin/uvicorn" ]]; then
  UVICORN_BIN="/home/qureshi/ml/bin/uvicorn"
elif command -v uvicorn >/dev/null 2>&1; then
  UVICORN_BIN="$(command -v uvicorn)"
else
  echo "Error: uvicorn not found. Activate your Python environment or set UVICORN_BIN." >&2
  exit 1
fi

# Stop any previously tracked or port-bound instances first.
if [[ -f "$PID_FILE" ]] || ss -tln 2>/dev/null | grep -qE ':(8001|8502)\b'; then
  "$ROOT_DIR/stop_servers.sh" >/dev/null 2>&1 || true
fi

nohup "$UVICORN_BIN" app.backend.main:app \
  --host 127.0.0.1 \
  --port 8001 \
  --app-dir "$ROOT_DIR" \
  >"$LOG_DIR/backend.log" 2>&1 &
BACKEND_PID=$!

nohup bash -c "cd '$ROOT_DIR/app/web' && exec env BACKEND_URL='http://127.0.0.1:8001' npm run dev -- --host 127.0.0.1 --port 8502" \
  >"$LOG_DIR/frontend.log" 2>&1 &
FRONTEND_PID=$!

printf '%s\n%s\n' "$BACKEND_PID" "$FRONTEND_PID" >"$PID_FILE"

echo "Started backend (PID $BACKEND_PID) -> http://127.0.0.1:8001 (log: .logs/backend.log)"
echo "Started web UI  (PID $FRONTEND_PID) -> http://127.0.0.1:8502 (log: .logs/frontend.log)"
echo "Run ./stop_servers.sh to stop both servers."
