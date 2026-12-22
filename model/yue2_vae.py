"""YuE2 Oobleck VAE decoder in MLX (channels-last; weight norm folded by convert.py)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from weight_io import fold_weight_norm

FRAME = 1920  # samples per latent frame at 48 kHz


class Snake(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.alpha = mx.zeros((ch,))
        self.beta = mx.zeros((ch,))

    def __call__(self, x):
        alpha, beta = mx.exp(self.alpha), mx.exp(self.beta)
        return x + (1.0 / (beta + 1e-9)) * mx.sin(x * alpha) ** 2


class ResidualUnit(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.layers = [Snake(ch), nn.Conv1d(ch, ch, 7, dilation=dilation, padding=3 * dilation),
                       Snake(ch), nn.Conv1d(ch, ch, 1)]

    def __call__(self, x):
        y = x
        for layer in self.layers:
            y = layer(y)
        return x + y


class DecoderBlock(nn.Module):
    def __init__(self, cin, cout, stride, x3=False):
        super().__init__()
        self.layers = [Snake(cin),
                       nn.ConvTranspose1d(cin, cout, 2 * stride, stride=stride, padding=math.ceil(stride / 2),
                                          output_padding=stride % 2 if x3 else 0),
                       *[ResidualUnit(cout, d) for d in (1, 3, 9) * (2 if x3 else 1)]]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class OobleckDecoder(nn.Module):
    def __init__(self, cfg, x3=False, halo=16):
        super().__init__()
        c, mults, strides = cfg["channels"], [1] + list(cfg["c_mults"]), cfg["strides"]
        layers = [nn.Conv1d(cfg["latent_dim"], mults[-1] * c, 7, padding=3)]
        self.halo = halo
        self.tail_trim = 0 if x3 else 64
        if x3:
            layers.extend(ResidualUnit(mults[-1] * c, d) for d in (1, 3, 9))
        for i in range(len(mults) - 1, 0, -1):
            layers.append(DecoderBlock(mults[i] * c, mults[i - 1] * c, strides[i - 1], x3))
        layers += [Snake(mults[0] * c), nn.Conv1d(mults[0] * c, cfg["out_channels"], 7, padding=3, bias=False)]
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def decode_tiled(self, z, core=1024, halo=None):
        """z [T,64] float32 → stereo audio float32, exact tile cores, no crossfade."""
        halo = self.halo if halo is None else halo
        frames, total = z.shape[0], FRAME * z.shape[0] - self.tail_trim
        out = []
        for start in range(0, frames, core):
            end = min(frames, start + core)
            left, right = max(0, start - halo), min(frames, end + halo)
            tile = self(z[None, left:right])[0]
            crop = (start - left) * FRAME
            out.append(tile[crop:crop + min(end * FRAME, total) - start * FRAME])
            mx.eval(out[-1])
        return mx.concatenate(out)


def rs_x3_weights(path):
    """Map Ruach Studio's three pre-block units and six upsampling blocks to MLX."""
    names = {"conv1": "layers.0", "snake1": "layers.10", "conv2": "layers.11"}

    def residual(source, target):
        for i, name in enumerate(("snake1", "conv1", "snake2", "conv2")):
            names[f"{source}.{name}"] = f"{target}.layers.{i}"

    for i in range(3):
        residual(f"pre.{i}", f"layers.{i + 1}")
    for i in range(6):
        block = f"layers.{i + 4}.layers"
        names[f"blocks.{i}.snake1"] = f"{block}.0"
        names[f"blocks.{i}.conv_t1"] = f"{block}.1"
        for j in range(6):
            residual(f"blocks.{i}.units.{j}", f"{block}.{j + 2}")

    weights = {}
    for key, tensor in mx.load(str(path)).items():
        key = key.replace("parametrizations.weight.original0", "weight_g")
        key = key.replace("parametrizations.weight.original1", "weight_v")
        module, leaf = key.rsplit(".", 1)
        weights[f"decoder.{names[module]}.{leaf}"] = tensor
    # The first three residual units also have a layers.1 convolution, but it is forward.
    return fold_weight_norm(weights, re.compile(r"^layers\.[4-9]\.layers\.1\.weight_v$"))


def load_vae(path: Path, on_load=None) -> OobleckDecoder:
    path = Path(path)
    on_load = on_load or (lambda detail: None)
    on_load('Building audio decoder')
    cfg = json.loads((path / "vae_config.json").read_text())
    x3 = cfg.get("release_variant") == "rs-x3-v2"
    decoder = OobleckDecoder(cfg["decoder_config"], x3, cfg.get("decode_halo_frames", 16))
    on_load('Reading audio decoder weights')
    weights = path / "vae.safetensors"
    decoder.load_weights(list(rs_x3_weights(weights).items()) if x3 else str(weights))
    on_load('Preparing audio decoder on GPU')
    mx.eval(decoder.parameters())
    return decoder
