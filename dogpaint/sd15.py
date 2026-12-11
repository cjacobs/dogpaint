"""Regular (non-distilled) Stable Diffusion 1.5 pipelines for Track A experiments.

One base pipeline is loaded once; variants share its components via ``from_pipe``:

* ``txt2img``   – plain text-to-image (reference: what the prompt alone gives)
* ``img2img``   – mechanism A, SDEdit from the painted colors
* ``seg``       – mechanism B, ControlNet v1.1 segmentation (ADE20K colors)
"""

from __future__ import annotations

import functools

import numpy as np
import torch
from PIL import Image

from dogpaint.models import device, free_memory

SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SEG_CONTROLNET = "lllyasviel/control_v11p_sd15_seg"
NEGATIVE = "low quality, blurry, deformed, distorted, watermark, text"


@functools.cache
def base():
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        SD15, torch_dtype=torch.float16, variant="fp16", safety_checker=None,
        feature_extractor=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device())


@functools.cache
def img2img():
    from diffusers import StableDiffusionImg2ImgPipeline

    return StableDiffusionImg2ImgPipeline.from_pipe(base())


@functools.cache
def seg():
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    cn = ControlNetModel.from_pretrained(SEG_CONTROLNET, torch_dtype=torch.float16,
                                         variant="fp16").to(device())
    return StableDiffusionControlNetPipeline.from_pipe(base(), controlnet=cn)


def unload() -> None:
    for f in (seg, img2img, base):
        f.cache_clear()
    free_memory()


def _gen(seed: int) -> torch.Generator:
    return torch.Generator("cpu").manual_seed(seed)


def _np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))


def txt2img(prompt: str, *, seed: int = 0, steps: int = 25, guidance: float = 7.5,
            negative: str = NEGATIVE, size: int = 512) -> np.ndarray:
    out = base()(prompt, negative_prompt=negative, num_inference_steps=steps,
                 guidance_scale=guidance, height=size, width=size, generator=_gen(seed))
    return _np(out.images[0])


def sdedit(painted: np.ndarray, prompt: str, *, strength: float = 0.75, seed: int = 0,
           steps: int = 25, guidance: float = 7.5, negative: str = NEGATIVE) -> np.ndarray:
    """Mechanism A. ``steps`` is the full schedule; only ``strength × steps`` are run."""
    out = img2img()(prompt, image=Image.fromarray(painted), strength=strength,
                    negative_prompt=negative, num_inference_steps=steps,
                    guidance_scale=guidance, generator=_gen(seed))
    return _np(out.images[0])


def seg_controlnet(ade_map: np.ndarray, prompt: str, *, scale: float = 1.0, seed: int = 0,
                   steps: int = 25, guidance: float = 7.5, negative: str = NEGATIVE,
                   guess_mode: bool = False) -> np.ndarray:
    """Mechanism B. ``ade_map`` is an ADE20K-colored control image (``semantic.to_ade``)."""
    h, w = ade_map.shape[:2]
    out = seg()(prompt, image=Image.fromarray(ade_map), controlnet_conditioning_scale=scale,
                negative_prompt=negative, num_inference_steps=steps, guidance_scale=guidance,
                height=h, width=w, generator=_gen(seed), guess_mode=guess_mode)
    return _np(out.images[0])
