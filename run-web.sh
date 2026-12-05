#!/usr/bin/env bash
# Launch the FastAPI backend + the modern React web UI (app/web).
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV="${HOME}/lla"
BACKEND_PORT="${BACKEND_PORT:-8001}"
WEB_PORT="${WEB_PORT:-8502}"

if [[ ! -x "${VENV}/bin/uvicorn" ]]; then
  printf 'Missing backend dependencies in %s. Install them with:\n' "$VENV" >&2
  printf '  %s/bin/python -m pip install -r %s/requirements.txt\n' "$VENV" "$PROJECT_DIR" >&2
  exit 1
fi

if [[ ! -d "${PROJECT_DIR}/app/web/node_modules" ]]; then
  printf 'Installing web dependencies (npm install)...\n'
  ( cd "${PROJECT_DIR}/app/web" && npm install )
fi

if ! curl --silent --fail http://localhost:11434/api/tags >/dev/null; then
  printf 'Ollama is not responding at http://localhost:11434. Start Ollama first.\n' >&2
  exit 1
fi

"${VENV}/bin/uvicorn" app.backend.main:app --host 127.0.0.1 --port "${BACKEND_PORT}" --app-dir "$PROJECT_DIR" &
BACKEND_PID=$!
cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
  wait "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

printf 'Backend:  http://127.0.0.1:%s\n' "${BACKEND_PORT}"
printf 'Web UI:   http://127.0.0.1:%s\n' "${WEB_PORT}"
( cd "${PROJECT_DIR}/app/web" && BACKEND_URL="http://127.0.0.1:${BACKEND_PORT}" npm run dev -- --host 127.0.0.1 --port "${WEB_PORT}" )
