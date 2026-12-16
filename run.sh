#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ -z "${PYTHON_BIN:-}" ]]; then
	if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
		PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
	elif [[ -x "$HOME/minh/bin/python" ]]; then
		PYTHON_BIN="$HOME/minh/bin/python"
	else
		PYTHON_BIN="python3"
	fi
fi

API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-0.0.0.0}"
FRONTEND_PORT="${FRONTEND_PORT:-8501}"

"$PYTHON_BIN" -m uvicorn app.main:app \
	--host "$API_HOST" --port "$API_PORT" --workers 1 &
BACKEND_PID=$!

ABSA_API_URL="http://127.0.0.1:${API_PORT}" \
	"$PYTHON_BIN" -m streamlit run app/frontend/streamlit_app.py \
	--server.address "$FRONTEND_HOST" \
	--server.port "$FRONTEND_PORT" \
	--server.fileWatcherType none \
	--server.headless true &
FRONTEND_PID=$!

cleanup() {
	kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
	wait "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

printf 'Backend:  http://127.0.0.1:%s\n' "$API_PORT"
printf 'Frontend: http://127.0.0.1:%s\n' "$FRONTEND_PORT"
wait -n "$BACKEND_PID" "$FRONTEND_PID"