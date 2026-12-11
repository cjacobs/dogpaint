"""Candidate backbones and autoencoders, loaded the same way for every experiment.

Each backbone is wrapped in a :class:`Backbone` with a uniform ``denoise(latents, t)``
call that takes the concept embedding from a precomputed lookup (README §1: no text
encoder at runtime). Each autoencoder is wrapped in an :class:`Autoencoder` with
``encode(images) -> latents`` and ``decode(latents) -> images`` (images in [-1, 1]).
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

DATA = Path(__file__).resolve().parent.parent / "data"
EMBEDDINGS = DATA / "embeddings"

# The paint palette: concept key -> prompt used to build its embedding.
PALETTE = {
    "dog": "a photo of a dog",
    "cat": "a photo of a cat",
    "cloud": "a fluffy white cloud in a blue sky",
}


@dataclass(frozen=True)
class Candidate:
    key: str
    repo: str
    kind: str  # "backbone" | "decoder" | "lora"
    native_res: int | None = None
    notes: str = ""
    family: str = ""  # latent space: "sd" (4ch, /8) or "dcae" (32ch, /32)


BACKBONES: dict[str, Candidate] = {
    c.key: c
    for c in [
        Candidate("sd-turbo", "stabilityai/sd-turbo", "backbone", 512,
                  "SD 2.1 ADD-distilled; 1-step baseline; MLX example support", "sd"),
        Candidate("sdxs-512", "IDKiro/sdxs-512-0.9", "backbone", 512,
                  "Tiny 1-step U-Net (SD 2.1 text encoder); ships with a tiny VAE", "sd"),
        Candidate("bk-sdm-tiny", "nota-ai/bk-sdm-tiny", "backbone", 512,
                  "Pruned SD 1.4, NOT step-distilled (SD 1.5 LCM-LoRA shapes don't match)", "sd"),
        Candidate("sana-sprint-0.6b", "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
                  "backbone", 1024, "DiT + 32x DC-AE; check ANE op coverage", "dcae"),
        Candidate("sdxl-turbo", "stabilityai/sdxl-turbo", "backbone", 512,
                  "Quality upper bound; not downloaded yet (disk space)", "sdxl"),
    ]
}

DECODERS: dict[str, Candidate] = {
    c.key: c
    for c in [
        Candidate("sd-vae", "stabilityai/sd-turbo", "decoder", notes="Full SD 2.x KL VAE",
                  family="sd"),
        Candidate("taesd", "madebyollin/taesd", "decoder", notes="Tiny AE for SD 1.x/2.x",
                  family="sd"),
        Candidate("sdxs-tiny", "IDKiro/sdxs-512-0.9", "decoder",
                  notes="SDXS's own distilled tiny AE", family="sd"),
        Candidate("dc-ae", "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
                  "decoder", notes="Sana's 32x deep-compression AE", family="dcae"),
    ]
}

LORAS: dict[str, Candidate] = {
    "lcm-sd15": Candidate("lcm-sd15", "latent-consistency/lcm-lora-sdv1-5", "lora",
                          notes="Few-step sampling for SD 1.x-family students"),
}


def snapshot_dir(repo: str) -> Path:
    """Local Hugging Face cache directory for ``repo`` (already downloaded)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, allow_patterns=["*.json"]))


def device() -> str:
    """Preferred torch device on this machine."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


def free_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# --------------------------------------------------------------------------- backbones


@dataclass
class Backbone:
    key: str
    denoiser: torch.nn.Module
    latent_channels: int
    vae_factor: int
    dtype: torch.dtype
    cond: dict[str, dict[str, torch.Tensor]]  # concept -> kwargs for the denoiser
    _call: Callable = field(repr=False)
    pipe: object = field(default=None, repr=False)

    def latent_shape(self, res: int, batch: int = 1) -> tuple[int, ...]:
        s = res // self.vae_factor
        return (batch, self.latent_channels, s, s)

    @torch.inference_mode()
    def denoise(self, latents: torch.Tensor, t: torch.Tensor, concept: str = "dog"):
        """One raw denoiser forward pass (no scheduler arithmetic)."""
        return self._call(latents, t, self.cond[concept])

    def n_params(self) -> int:
        return sum(p.numel() for p in self.denoiser.parameters())


def _embeddings(key: str, pipe, encode: Callable[[str], dict]) -> dict[str, dict]:
    """Load cached concept embeddings, computing them with the text encoder if missing."""
    path = EMBEDDINGS / f"{key}.pt"
    cached = torch.load(path) if path.exists() else {}
    missing = [c for c in PALETTE if cached.get(c, {}).get("prompt") != PALETTE[c]]
    if missing:
        with torch.inference_mode():
            for c in missing:
                cached[c] = {"prompt": PALETTE[c],
                             **{k: v.cpu() for k, v in encode(PALETTE[c]).items()}}
        EMBEDDINGS.mkdir(parents=True, exist_ok=True)
        torch.save(cached, path)
    return cached


def load_backbone(key: str, dtype: torch.dtype | None = None, keep_pipe: bool = False
                  ) -> Backbone:
    """Load a backbone with concept embeddings for the palette; drops the text encoder
    once embeddings are cached unless ``keep_pipe`` is set."""
    from diffusers import SanaSprintPipeline, StableDiffusionPipeline

    cand = BACKBONES[key]
    dev = device()

    if cand.family == "sd":
        dtype = dtype or torch.float16
        variant = None if key == "sdxs-512" else "fp16"
        pipe = StableDiffusionPipeline.from_pretrained(
            cand.repo, torch_dtype=dtype, variant=variant, safety_checker=None,
            feature_extractor=None, requires_safety_checker=False).to(dev)

        def encode(prompt):
            emb, _ = pipe.encode_prompt(prompt, dev, 1, do_classifier_free_guidance=False)
            return {"encoder_hidden_states": emb}

        emb = _embeddings(key, pipe, encode)
        cond = {c: {"encoder_hidden_states": v["encoder_hidden_states"].to(dev, dtype)}
                for c, v in emb.items()}
        unet = pipe.unet

        def call(x, t, kw):
            return unet(x, t, **kw, return_dict=False)[0]

        bb = Backbone(key, unet, 4, 8, dtype, cond, call)

    elif cand.family == "dcae":
        dtype = dtype or torch.bfloat16
        pipe = SanaSprintPipeline.from_pretrained(cand.repo, torch_dtype=dtype).to(dev)

        def encode(prompt):
            emb, mask = pipe.encode_prompt(prompt, device=dev)
            return {"encoder_hidden_states": emb, "encoder_attention_mask": mask}

        emb = _embeddings(key, pipe, encode)
        tr = pipe.transformer
        g = torch.tensor([4.5 * tr.config.guidance_embeds_scale], device=dev, dtype=dtype)
        cond = {c: {"encoder_hidden_states": v["encoder_hidden_states"].to(dev, dtype),
                    "encoder_attention_mask": v["encoder_attention_mask"].to(dev),
                    "guidance": g}
                for c, v in emb.items()}

        def call(x, t, kw):
            return tr(x, timestep=t, **kw, return_dict=False)[0]

        bb = Backbone(key, tr, 32, 32, dtype, cond, call)
    else:
        raise ValueError(f"{key}: loader not implemented")

    if keep_pipe:
        bb.pipe = pipe
    else:
        del pipe
        free_memory()
    return bb


# --------------------------------------------------------------------------- autoencoders


@dataclass
class Autoencoder:
    key: str
    model: torch.nn.Module
    family: str
    dtype: torch.dtype
    scale: float = 1.0
    shift: float = 0.0
    kind: str = "kl"  # "kl" | "tiny" | "dc"

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Images in [-1, 1] (B,3,H,W) -> scaled latents."""
        x = x.to(self.model.device, self.dtype)
        if self.kind == "kl":
            z = self.model.encode(x).latent_dist.mode()
        else:
            z = self.model.encode(x, return_dict=False)[0]
        return (z - self.shift) * self.scale

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Scaled latents -> images in [-1, 1]."""
        z = z.to(self.model.device, self.dtype) / self.scale + self.shift
        return self.model.decode(z, return_dict=False)[0].clamp(-1, 1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


def load_autoencoder(key: str, dtype: torch.dtype | None = None) -> Autoencoder:
    from diffusers import AutoencoderDC, AutoencoderKL, AutoencoderTiny

    cand = DECODERS[key]
    dev = device()
    if key == "sd-vae":
        dtype = dtype or torch.float16
        m = AutoencoderKL.from_pretrained(cand.repo, subfolder="vae", variant="fp16",
                                          torch_dtype=dtype)
        ae = Autoencoder(key, m, "sd", dtype, m.config.scaling_factor, 0.0, "kl")
    elif key == "taesd":
        dtype = dtype or torch.float16
        m = AutoencoderTiny.from_pretrained(cand.repo, torch_dtype=dtype)
        ae = Autoencoder(key, m, "sd", dtype, 1.0, 0.0, "tiny")
    elif key == "sdxs-tiny":
        dtype = dtype or torch.float16
        m = AutoencoderTiny.from_pretrained(cand.repo, subfolder="vae", torch_dtype=dtype)
        ae = Autoencoder(key, m, "sd", dtype, 1.0, 0.0, "tiny")
    elif key == "dc-ae":
        dtype = dtype or torch.bfloat16
        m = AutoencoderDC.from_pretrained(cand.repo, subfolder="vae", torch_dtype=dtype)
        ae = Autoencoder(key, m, "dcae", dtype, m.config.scaling_factor, 0.0, "dc")
    else:
        raise ValueError(key)
    ae.model.to(dev).eval()
    return ae
