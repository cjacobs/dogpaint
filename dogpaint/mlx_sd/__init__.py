"""MLX versions of the Phase 3 winner: an SD-family U-Net (loaded from a diffusers
checkpoint) and TAESD (mirrored layer by layer from the diffusers module).

MLX convolutions are NHWC, so ``MLXPaintModels`` takes and returns NCHW numpy arrays at
its edges to stay drop-in comparable with the PyTorch and Core AI paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_unflatten

from dogpaint.mlx_sd.config import UNetConfig
from dogpaint.mlx_sd.unet import UNetModel

# --------------------------------------------------------------------------- U-Net


def map_unet_weights(key, value):
    """diffusers U-Net weight name/layout -> vendored MLX U-Net (from mlx-examples)."""
    if "downsamplers" in key:
        key = key.replace("downsamplers.0.conv", "downsample")
    if "upsamplers" in key:
        key = key.replace("upsamplers.0.conv", "upsample")
    for i, src in enumerate(("mid_block.resnets.0", "mid_block.attentions.0",
                             "mid_block.resnets.1")):
        key = key.replace(src, f"mid_blocks.{i}")
    for src, dst in (("to_k", "key_proj"), ("to_out.0", "out_proj"), ("to_q", "query_proj"),
                     ("to_v", "value_proj"), ("ff.net.2", "linear3")):
        key = key.replace(src, dst)
    if "ff.net.0" in key:
        v1, v2 = mx.split(value, 2)
        return [(key.replace("ff.net.0.proj", "linear1"), v1),
                (key.replace("ff.net.0.proj", "linear2"), v2)]
    if "conv_shortcut.weight" in key:
        value = value.squeeze()
    if value.ndim == 4 and ("proj_in" in key or "proj_out" in key):
        value = value.squeeze()
    if value.ndim == 4:
        value = value.transpose(0, 2, 3, 1)
    return [(key, value)]


def load_unet(snapshot: Path, dtype=mx.float16) -> UNetModel:
    """Build the MLX U-Net from a diffusers snapshot directory (``unet/`` inside it)."""
    cfg = json.loads((snapshot / "unet" / "config.json").read_text())
    n = len(cfg["block_out_channels"])
    heads = cfg["attention_head_dim"]
    tl = cfg.get("transformer_layers_per_block", 1)
    model = UNetModel(UNetConfig(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        block_out_channels=cfg["block_out_channels"],
        layers_per_block=[cfg["layers_per_block"]] * n,
        transformer_layers_per_block=[tl] * n if isinstance(tl, int) else tl,
        num_attention_heads=[heads] * n if isinstance(heads, int) else heads,
        cross_attention_dim=[cfg["cross_attention_dim"]] * n,
        norm_num_groups=cfg["norm_num_groups"],
        down_block_types=cfg["down_block_types"],
        up_block_types=cfg["up_block_types"][::-1],
        mid_block=cfg.get("mid_block_type", "UNetMidBlock2DCrossAttn") is not None,
        only_cross_attention=([oca] * n if isinstance(oca := cfg.get("only_cross_attention",
                                                                       False), bool) else oca),
    ))
    weights = mx.load(str(snapshot / "unet" / "diffusion_pytorch_model.safetensors"))
    pairs = [kv for k, v in weights.items() for kv in map_unet_weights(k, v.astype(dtype))]
    model.update(tree_unflatten(pairs))
    mx.eval(model.parameters())
    return model


# --------------------------------------------------------------------------- TAESD


def _conv(t) -> nn.Conv2d:
    c = nn.Conv2d(t.in_channels, t.out_channels, t.kernel_size[0], stride=t.stride[0],
                  padding=t.padding[0], bias=t.bias is not None)
    c.weight = mx.array(t.weight.detach().float().permute(0, 2, 3, 1).numpy())
    if t.bias is not None:
        c.bias = mx.array(t.bias.detach().float().numpy())
    return c


class _TinyBlock(nn.Module):
    def __init__(self, t):
        super().__init__()
        self.convs = [_conv(t.conv[0]), _conv(t.conv[2]), _conv(t.conv[4])]
        self.skip = None if not hasattr(t.skip, "weight") else _conv(t.skip)

    def __call__(self, x):
        h = nn.relu(self.convs[0](x))
        h = nn.relu(self.convs[1](h))
        h = self.convs[2](h)
        return nn.relu(h + (x if self.skip is None else self.skip(x)))


class _Upsample2x(nn.Module):
    def __call__(self, x):
        b, h, w, c = x.shape
        x = mx.broadcast_to(x[:, :, None, :, None, :], (b, h, 2, w, 2, c))
        return x.reshape(b, 2 * h, 2 * w, c)


def _mirror(seq) -> list:
    out = []
    for t in seq:
        name = type(t).__name__
        if name == "Conv2d":
            out.append(_conv(t))
        elif name == "AutoencoderTinyBlock":
            out.append(_TinyBlock(t))
        elif name == "ReLU":
            out.append(nn.ReLU())
        elif name == "Upsample":
            out.append(_Upsample2x())
        else:
            raise TypeError(f"unsupported TAESD layer {name}")
    return out


class TinyAutoencoder(nn.Module):
    """TAESD in MLX, NHWC. ``encode``: [-1,1] image -> latent; ``decode``: the reverse."""

    def __init__(self, torch_ae):
        super().__init__()
        self.enc = _mirror(torch_ae.encoder.layers)
        self.dec = _mirror(torch_ae.decoder.layers)

    def encode(self, x):
        x = (x + 1) / 2
        for layer in self.enc:
            x = layer(x)
        return x

    def decode(self, z):
        x = mx.tanh(z / 3) * 3
        for layer in self.dec:
            x = layer(x)
        return mx.clip(x * 2 - 1, -1, 1)


# --------------------------------------------------------------------------- wrapper


def _nhwc(x: np.ndarray, dtype) -> mx.array:
    return mx.array(np.ascontiguousarray(x.transpose(0, 2, 3, 1))).astype(dtype)


def _nchw(x: mx.array) -> np.ndarray:
    return np.array(x.astype(mx.float32)).transpose(0, 3, 1, 2)


class MLXPaintModels:
    """U-Net + TAESD in MLX with NCHW numpy in/out (same contract as the Core AI path)."""

    def __init__(self, snapshot: Path, torch_ae, text: np.ndarray, dtype=mx.float16,
                 compile: bool = True):
        self.dtype = dtype
        self.unet_model = load_unet(snapshot, dtype)
        self.ae = TinyAutoencoder(torch_ae)
        self.ae.set_dtype(dtype)
        mx.eval(self.ae.parameters())
        self.text = mx.array(text).astype(dtype)
        self._unet = mx.compile(self.unet_model) if compile else self.unet_model
        self._enc = mx.compile(self.ae.encode) if compile else self.ae.encode
        self._dec = mx.compile(self.ae.decode) if compile else self.ae.decode

    # MLX-native (NHWC mx.array) calls, for timing without numpy conversion.
    def unet_nhwc(self, x, t):
        return self._unet(x, t, self.text)

    def encode_nhwc(self, img):
        return self._enc(img)

    def decode_nhwc(self, z):
        return self._dec(z)

    # NCHW numpy calls, for correctness checks against PyTorch / Core AI.
    def unet(self, x: np.ndarray, t: float) -> np.ndarray:
        out = self._unet(_nhwc(x, self.dtype), mx.array([t]).astype(self.dtype), self.text)
        return _nchw(out)

    def encode(self, img: np.ndarray) -> np.ndarray:
        return _nchw(self._enc(_nhwc(img, self.dtype)))

    def decode(self, z: np.ndarray) -> np.ndarray:
        return _nchw(self._dec(_nhwc(z, self.dtype)))
