#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV="${HOME}/lla"

if [[ ! -x "${VENV}/bin/uvicorn" || ! -x "${VENV}/bin/streamlit" ]]; then
  printf 'Missing app dependencies in %s. Install them with:\n' "$VENV" >&2
  printf '  %s/bin/python -m pip install -r %s/requirements.txt\n' "$VENV" "$PROJECT_DIR" >&2
  exit 1
fi

if ! curl --silent --fail http://localhost:11434/api/tags >/dev/null; then
  printf 'Ollama is not responding at http://localhost:11434. Start Ollama first.\n' >&2
  exit 1
fi

"${VENV}/bin/uvicorn" app.backend.main:app --host 127.0.0.1 --port 8001 --app-dir "$PROJECT_DIR" &
BACKEND_PID=$!
cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
  wait "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

"${VENV}/bin/streamlit" run "${PROJECT_DIR}/app/frontend/app.py"
