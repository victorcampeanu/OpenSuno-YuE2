#!/bin/bash
# Linux: start the Studio at http://127.0.0.1:7862 (YUE2_PORT overrides). Ctrl+C stops it.
set -e
YUE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$YUE_DIR"
export PYTHONUTF8=1
PORT="${YUE2_PORT:-7862}"
URL="http://127.0.0.1:$PORT"
if curl -fsS -m 2 "$URL/api/config" >/dev/null 2>&1; then
  echo "OpenSuno is already running at $URL"
  command -v xdg-open >/dev/null && xdg-open "$URL" >/dev/null 2>&1 &
  exit 0
fi
if [[ ! -x .venv/bin/python || ! -x .cuda-venv/bin/python ]]; then
  bash "$YUE_DIR/scripts/Install OpenSuno.sh"
fi
.cuda-venv/bin/python app/check_cuda_runtime.py || { echo "Runtime check failed. Run scripts/Install OpenSuno.sh."; exit 1; }
echo "Open $URL in your browser. Keep this terminal open; Ctrl+C stops Studio."
if command -v xdg-open >/dev/null; then
  ( for _ in $(seq 60); do curl -fsS -m 1 "$URL/api/config" >/dev/null 2>&1 && exec xdg-open "$URL"; sleep 1; done ) >/dev/null 2>&1 &
fi
exec .venv/bin/python app/server.py
