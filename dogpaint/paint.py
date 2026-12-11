"""The README §3 paint loop: encode the painted patch, noise it to a strength, run 1–2
few-step denoiser passes toward the concept, decode, and feather it back in.

All Phase 3 backbones (SD-Turbo, SDXS, BK-SDM-Tiny + LCM-LoRA) share SD's
``scaled_linear`` ε-prediction schedule, so one sampler serves them all. Multi-step
sampling is consistency-style: predict x₀, re-noise to the next (lower) timestep.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from dogpaint.models import Autoencoder, Backbone, device


def _alphas_cumprod() -> torch.Tensor:
    betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=torch.float64) ** 2
    return torch.cumprod(1 - betas, 0)


ALPHAS = _alphas_cumprod()


def timesteps(strength: float, steps: int) -> list[int]:
    """Evenly spaced timesteps from ``strength`` down, e.g. (0.7, 2) -> [699, 349]."""
    top = round(strength * 1000) - 1
    return [round(top * (steps - i) / steps) for i in range(steps)]


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 (or BxHxWx3) -> float [-1, 1] Bx3xHxW on the device."""
    x = torch.from_numpy(np.asarray(img)).to(device()).float() / 127.5 - 1
    x = x[None] if x.ndim == 3 else x
    return x.permute(0, 3, 1, 2)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1, 1] Bx3xHxW -> uint8 BxHxWx3."""
    x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()


def feather(mask: np.ndarray, radius: float = 0.02) -> np.ndarray:
    """Soft blend weights in [0, 1] from a uint8 mask (radius is a fraction of size)."""
    k = max(3, int(radius * mask.shape[-1]) * 2 + 1)
    return cv2.GaussianBlur((mask > 127).astype(np.float32), (k, k), 0)


@torch.inference_mode()
def sdedit(
    bb: Backbone,
    ae: Autoencoder,
    brush: np.ndarray,
    *,
    strength: float = 0.7,
    steps: int = 1,
    concept: str = "dog",
    seed: int = 0,
) -> np.ndarray:
    """Run the paint loop on a batch of painted patches; returns the *unblended* output."""
    x = to_tensor(brush)
    z0 = ae.encode(x).to(bb.dtype)
    g = torch.Generator("cpu").manual_seed(seed)
    noise = torch.randn(z0.shape, generator=g).to(z0)

    ts = timesteps(strength, steps)
    cond = {k: v.expand(len(z0), *v.shape[1:]) for k, v in bb.cond[concept].items()}
    z = _noise_to(z0, noise, ts[0])
    for i, t in enumerate(ts):
        a = ALPHAS[t].item()
        eps = bb._call(z, torch.full((len(z),), t, device=z.device), cond)
        x0 = (z - (1 - a) ** 0.5 * eps) / a**0.5
        if i + 1 < len(ts):
            fresh = torch.randn(z0.shape, generator=g).to(z0)
            z = _noise_to(x0, fresh, ts[i + 1])
        else:
            z = x0
    return to_uint8(ae.decode(z))


def _noise_to(x0: torch.Tensor, noise: torch.Tensor, t: int) -> torch.Tensor:
    a = ALPHAS[t].item()
    return a**0.5 * x0 + (1 - a) ** 0.5 * noise


def blend(generated: np.ndarray, canvas: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Feather ``generated`` into ``canvas`` under the brush ``mask``."""
    w = feather(mask)[..., None]
    return (w * generated + (1 - w) * canvas).round().astype(np.uint8)
