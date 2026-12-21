"""Keep MLX's native loader except for its Windows large-file seek limitation."""
import os
import re
from pathlib import Path


def load_weights(path):
    import mlx.core as mx
    path = Path(path)
    if os.name == 'nt' and path.stat().st_size >= 2**31:
        # MLX 0.32.2's native Windows reader reports the wrong size above 2 GiB.
        # Python's reader uses 64-bit offsets. Evaluate before closing it because
        # MLX loads lazily; this changes neither tensor values nor the checkpoint.
        with path.open('rb') as source:
            weights = mx.load(source, format='safetensors')
            mx.eval(weights)
        return weights
    return mx.load(str(path))


TIME_EMBEDDER = {"time_embedder.mlp.0.": "time_embedder.fc1.", "time_embedder.mlp.2.": "time_embedder.fc2."}
CONV_TRANSPOSE = re.compile(r"^layers\.\d+\.layers\.1\.weight_v$")


def rename(key: str) -> str:
    for old, new in TIME_EMBEDDER.items():
        if key.startswith(old):
            return new + key[len(old):]
    return key


def fold_weight_norm(weights: dict, transpose_pattern=CONV_TRANSPOSE) -> dict:
    """decoder.* (g, v) pairs → single MLX-layout conv weights."""
    import mlx.core as mx
    out = {}
    for key, value in weights.items():
        if not key.startswith("decoder.") or key.endswith("weight_g"):
            continue
        key = key[len("decoder."):]
        if key.endswith("weight_v"):
            g = weights["decoder." + key[:-1] + "g"]
            norm = mx.sqrt(mx.sum(value.astype(mx.float32) ** 2, axis=(1, 2), keepdims=True))
            w = g * value / norm
            # torch Conv1d [out,in,k] → mlx [out,k,in]; ConvTranspose1d [in,out,k] → mlx [out,k,in]
            w = w.transpose(1, 2, 0) if transpose_pattern.match(key) else w.transpose(0, 2, 1)
            out[key[:-2]] = w
        else:
            out[key] = value
    return out
