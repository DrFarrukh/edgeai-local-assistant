#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$ROOT_DIR/.server_pids"

if [[ -f "$PID_FILE" ]]; then
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    if kill -0 "$pid" 2>/dev/null; then
      pkill -TERM -P "$pid" 2>/dev/null || true
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done <"$PID_FILE"
  rm -f "$PID_FILE"
fi

if command -v fuser >/dev/null 2>&1; then
  fuser -k 8001/tcp 8502/tcp >/dev/null 2>&1 || true
else
  pkill -f "uvicorn app.backend.main:app" 2>/dev/null || true
  pkill -f "vite --host 127.0.0.1 --port 8502" 2>/dev/null || true
fi

echo "Stopped backend (8001) and web UI (8502) servers."
