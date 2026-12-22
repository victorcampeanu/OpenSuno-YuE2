#!/bin/bash
# Linux installer: Studio plus the official PyTorch runtime on an AMD (ROCm) or NVIDIA (CUDA) GPU.
# MLX is Apple-only here, so generation uses the yue2-infer runtime in .cuda-venv.
set -euo pipefail
OPEN_SUNO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$OPEN_SUNO_DIR"
export PATH="$HOME/.local/bin:$PATH"

for binary in ffmpeg ffprobe; do
  command -v "$binary" >/dev/null || { echo "$binary is missing. Install FFmpeg, then rerun."; exit 1; }
done
if ! command -v uv >/dev/null; then
  echo "Installing uv (Python manager) into ~/.local/bin…"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi

# ROCm wheels for AMD unless an NVIDIA driver is present (OPENSUNO_GPU=rocm|cuda overrides).
GPU="${OPENSUNO_GPU:-}"
if [[ -z "$GPU" ]]; then
  if command -v nvidia-smi >/dev/null; then GPU=cuda; else GPU=rocm; fi
fi
if [[ "$GPU" == rocm ]]; then
  INDEX_GEN=https://download.pytorch.org/whl/rocm7.1
  INDEX_COVER=https://download.pytorch.org/whl/rocm6.4
else
  INDEX_GEN=https://download.pytorch.org/whl/cu128
  INDEX_COVER=https://download.pytorch.org/whl/cu128
fi
echo "Installing for $GPU GPUs…"

# Same Pythons as the Mac: 3.12 for the Studio, 3.11 for the Torch environments.
export UV_LINK_MODE=copy
uv python install 3.12 3.11
[[ -x .venv/bin/python ]] || uv venv --seed --python 3.12 .venv
for env in .transcribe-venv .cuda-venv; do
  [[ -x "$env/bin/python" ]] || uv venv --seed --python 3.11 "$env"
done

# Studio: the Mac list without MLX (its Linux wheel is CPU-only and unused).
grep -v '^mlx' requirements/installed.txt > .venv/requirements-linux.txt
uv pip install --python .venv/bin/python -r .venv/requirements-linux.txt

# Cover analysis: same versions as the Mac, GPU Torch wheels.
uv pip install --python .transcribe-venv/bin/python torch==2.8.0 torchaudio==2.8.0 --index-url "$INDEX_COVER"
uv pip install --python .transcribe-venv/bin/python -r requirements/transcriber.txt --index-strategy unsafe-best-match \
  --extra-index-url "$INDEX_COVER"

# Generator: the official upstream runtime.
uv pip install --python .cuda-venv/bin/python torch==2.10.0 --index-url "$INDEX_GEN"
uv pip install --python .cuda-venv/bin/python -r requirements/cuda.txt --index-strategy unsafe-best-match \
  --extra-index-url "$INDEX_GEN"

.cuda-venv/bin/python app/check_cuda_runtime.py
.venv/bin/python -c 'import fastapi, uvicorn, requests, soundfile, tiktoken, multipart'
.transcribe-venv/bin/python -c 'import torch, torchaudio, transformers, scipy, pretty_midi; assert torch.cuda.is_available(), "GPU is unavailable for cover analysis"'
echo "OpenSuno is ready. Run scripts/Launch Studio.sh, then download YuE2 CUDA BF16 in Models."
