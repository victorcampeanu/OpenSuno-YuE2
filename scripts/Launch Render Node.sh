#!/bin/bash
# Linux: start this machine as an OpenSuno render node (port 7863, OPENSUNO_NODE_PORT overrides).
# Set OPENSUNO_NODE_TOKEN to accept connections from other machines (without it, only this machine can connect).
set -e
YUE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$YUE_DIR"
export PYTHONUTF8=1
if [[ ! -x .venv/bin/python || ! -x .cuda-venv/bin/python ]]; then
  bash "$YUE_DIR/scripts/Install OpenSuno.sh"
fi
if [[ -z "$OPENSUNO_NODE_TOKEN" ]]; then
  echo "OPENSUNO_NODE_TOKEN is not set: only this machine can connect. To serve other machines, run:"
  echo "  OPENSUNO_NODE_TOKEN=choose-a-secret \"$YUE_DIR/scripts/Launch Render Node.sh\""
fi
echo "Keep this window open; Ctrl+C stops the render node."
exec .venv/bin/python app/render_node.py
