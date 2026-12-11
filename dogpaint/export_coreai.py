"""Export the Phase 3 winner (SDXS-512 U-Net + TAESD) to Core AI assets.

Static shapes at a fixed patch size (Mac only, so no Neural Engine re-authoring yet).
Follows the pattern in apple/coreai-models' diffusion export:

* thin wrappers that return a plain tensor,
* ``torch.export`` → Core AI decompositions → ``TorchConverter`` → ``save_asset``
  (coreai-torch 0.4 optimizes during conversion; there is no separate ``optimize()``),
* nearest-neighbor 2× upsampling rewritten as ``repeat_interleave``, because the GPU
  backend sends ``interpolate(mode="nearest")`` to the CPU (a round trip per upsample).

Assets go to ``data/coreai/<res>/{unet,taesd_encoder,taesd_decoder}.aimodel``.
Run: ``uv run python -m dogpaint.export_coreai``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import coreai_torch
import torch

from dogpaint.models import DATA, load_autoencoder, load_backbone

OUT = DATA / "coreai"


# --------------------------------------------------------------------------- rewrites


class RepeatUpsample2x(torch.nn.Module):
    """Nearest 2× upsample via ``repeat_interleave`` (identical output, GPU-resident)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2)


def patch_upsampling(module: torch.nn.Module) -> int:
    """Rewrite every nearest 2× upsample in ``module``; returns how many were patched."""
    from diffusers.models.upsampling import Upsample2D

    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Upsample):
            assert child.mode == "nearest" and child.scale_factor in (2, 2.0), child
            setattr(module, name, RepeatUpsample2x())
            n += 1
        elif isinstance(child, Upsample2D) and not child.use_conv_transpose:
            assert child.interpolate and not getattr(child, "norm", None)
            up, conv = RepeatUpsample2x(), child.conv if child.use_conv else torch.nn.Identity()

            def fwd(hidden_states, output_size=None, *args, _up=up, _conv=conv, **kwargs):
                return _conv(_up(hidden_states))

            child.forward = fwd
            n += 1
        else:
            n += patch_upsampling(child)
    return n


# --------------------------------------------------------------------------- wrappers


class UNetWrapper(torch.nn.Module):
    """(latent [1,4,h,w], timestep [1] float, text [1,77,D]) -> ε prediction."""

    def __init__(self, unet: torch.nn.Module):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestep, encoder_hidden_states):
        return self.unet(sample, timestep, encoder_hidden_states, return_dict=False)[0]


class EncoderWrapper(torch.nn.Module):
    """Image in [-1, 1] -> TAESD latent (TAESD's scale factor is 1, no shift)."""

    def __init__(self, ae: torch.nn.Module):
        super().__init__()
        self.ae = ae

    def forward(self, image):
        return self.ae.encode(image, return_dict=False)[0]


class DecoderWrapper(torch.nn.Module):
    """TAESD latent -> image in [-1, 1]."""

    def __init__(self, ae: torch.nn.Module):
        super().__init__()
        self.ae = ae

    def forward(self, latent):
        return self.ae.decode(latent, return_dict=False)[0].clamp(-1, 1)


# --------------------------------------------------------------------------- export


def export_asset(module, args, input_names, output_names, path: Path) -> float:
    """torch.export -> Core AI program -> optimized .aimodel. Returns seconds taken."""
    t0 = time.perf_counter()
    module = module.eval()
    with torch.no_grad():
        ep = torch.export.export(module, args=args)
    ep = ep.run_decompositions(coreai_torch.get_decomp_table())
    program = (coreai_torch.TorchConverter()
               .add_exported_program(ep, input_names=list(input_names),
                                     output_names=list(output_names))
               .to_coreai())
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save_asset(path)
    return time.perf_counter() - t0


def export_all(res: int = 256, backbone: str = "sdxs-512", autoencoder: str = "taesd",
               dtype: torch.dtype = torch.float16) -> dict[str, Path]:
    out = OUT / str(res)
    lat = res // 8

    # Export from CPU copies so tracing never touches MPS state.
    bb = load_backbone(backbone)
    unet = bb.denoiser.to("cpu", dtype)
    text = bb.cond["dog"]["encoder_hidden_states"].to("cpu", dtype)
    ae = load_autoencoder(autoencoder).model.to("cpu", dtype)
    print(f"patched upsamplers: unet={patch_upsampling(unet)}, taesd={patch_upsampling(ae)}")

    jobs = {
        "unet": (UNetWrapper(unet),
                 (torch.randn(1, 4, lat, lat, dtype=dtype), torch.tensor([699.0], dtype=dtype),
                  text), ("sample", "timestep", "encoder_hidden_states"), ("noise_pred",)),
        "taesd_encoder": (EncoderWrapper(ae), (torch.rand(1, 3, res, res, dtype=dtype) * 2 - 1,),
                          ("image",), ("latent",)),
        "taesd_decoder": (DecoderWrapper(ae), (torch.randn(1, 4, lat, lat, dtype=dtype),),
                          ("latent",), ("image",)),
    }
    paths = {}
    for name, (mod, args, ins, outs) in jobs.items():
        p = out / f"{name}.aimodel"
        secs = export_asset(mod, args, ins, outs, p)
        print(f"{name}: {secs:.0f}s -> {p}", flush=True)
        paths[name] = p
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    export_all(ap.parse_args().res)
