"""Registry of candidate backbones and decoders for the model-selection experiments.

Phase 0 only records *what* to compare. Loader functions are added in Phase 2, one per
candidate, so every notebook loads models the same way (same dtype, device, scheduler).

Hugging Face repo ids should be checked when the loaders are written: some of
these projects publish several variants (resolution, VAE, scheduler).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    key: str
    repo: str
    kind: str  # "backbone" | "decoder" | "lora"
    native_res: int | None = None
    notes: str = ""


BACKBONES: dict[str, Candidate] = {
    c.key: c
    for c in [
        Candidate("sd-turbo", "stabilityai/sd-turbo", "backbone", 512,
                  "SD 2.1 ADD-distilled; 1-step baseline; MLX example support"),
        Candidate("sdxs-512", "IDKiro/sdxs-512-0.9", "backbone", 512,
                  "Tiny 1-step U-Net; ships with its own tiny VAE"),
        Candidate("bk-sdm-tiny", "nota-ai/bk-sdm-tiny", "backbone", 512,
                  "Pruned SD 1.4; pair with LCM-LoRA for few-step sampling"),
        Candidate("sana-sprint-0.6b", "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
                  "backbone", 1024, "DiT + 32x DC-AE; check ANE op coverage"),
        Candidate("sdxl-turbo", "stabilityai/sdxl-turbo", "backbone", 512,
                  "Quality upper bound; expected to miss the latency budget"),
    ]
}

DECODERS: dict[str, Candidate] = {
    c.key: c
    for c in [
        Candidate("taesd", "madebyollin/taesd", "decoder", notes="For SD 1.x / 2.x latents"),
        Candidate("taesdxl", "madebyollin/taesdxl", "decoder", notes="For SDXL latents"),
        # Full VAEs and SDXS's tiny VAE are loaded from each backbone's own repo.
    ]
}

LORAS: dict[str, Candidate] = {
    "lcm-sd15": Candidate("lcm-sd15", "latent-consistency/lcm-lora-sdv1-5", "lora",
                          notes="Few-step sampling for SD 1.x-family students"),
}


def device() -> str:
    """Preferred torch device on this machine."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"
