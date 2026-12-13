"""Mechanism C: regional attention ("paint with words" / DenseDiffusion style), training-free.

The text context is the concatenation of a global prompt (the whole scene) and one prompt per
painted concept, each a full 77-token CLIP encoding. Attention logits get additive biases:

Cross-attention (pixel -> text), conditional branch only:
* own concept's tokens:    ``+cross``
* other concepts' tokens:  ``-cross``, or blocked if ``exclusive``
* global-prompt tokens:    blocked for painted pixels if ``exclusive``, else 0.
  Unpainted pixels see only the global prompt.

Self-attention (pixel -> pixel), both CFG branches:
* same region:      ``+self_``
* different region: ``-self_`` (``inf`` blocks across regions)
* unpainted pixels: no bias in either direction

Biases apply for the first ``stop`` fraction of denoising steps (layout forms early), then
attention is free so seams and lighting can be harmonized.

The unconditional branch gets the negative prompt tiled to the same length, which is equivalent
to the plain negative prompt.

``generate_tokens`` is the original paint-with-words variant: one shared scene prompt, and each
region boosts its pixels' attention to its own *words* ("dog") and suppresses words of other
regions, with weight ``w · log(1 + σ) · max(logits)`` (eDiff-I), fading as noise drops.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0
from PIL import Image

from dogpaint import sd15
from dogpaint.semantic import PALETTE, Concept, compose_prompt, present

BLOCK = -1e4  # effectively -inf after softmax, safe in fp16


def _downsample_labels(labels: torch.Tensor, n: int, factor: int) -> torch.Tensor:
    """Majority-vote downsampling of a label map (-1 = unpainted)."""
    one_hot = F.one_hot(labels + 1, n + 1).permute(2, 0, 1).float()
    return F.avg_pool2d(one_hot[None], factor)[0].argmax(0) - 1


@dataclass
class RegionalState:
    labels: torch.Tensor         # [H, W] long at latent resolution; -1 = unpainted
    n_concepts: int
    n_tokens: int = 77
    cross: float = 2.0
    exclusive: bool = True
    self_: float = 0.0
    self_branch: str = "both"    # which CFG branches get the self-attention bias: both | cond
    self_min_tokens: int = 0     # only bias self-attention layers with at least this many tokens
    stop: float = 0.5
    step: int = 0
    n_steps: int = 25
    _cache: dict = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.step < self.stop * self.n_steps

    def _labels_at(self, n_query: int) -> torch.Tensor:
        h, w = self.labels.shape
        rows = math.isqrt(n_query * h // w)
        return _downsample_labels(self.labels, self.n_concepts, h // rows).reshape(-1)

    def cross_bias(self, n_query: int, device, dtype) -> torch.Tensor:
        """[Q, (1 + n_concepts) * n_tokens]"""
        key = ("x", n_query, dtype)
        if key not in self._cache:
            lab = self._labels_at(n_query)
            painted = (lab >= 0)[:, None]
            own = lab[:, None] == torch.arange(self.n_concepts)[None]  # [Q, k]
            other = BLOCK if self.exclusive else -self.cross
            per = torch.where(own, torch.tensor(float(self.cross)), torch.tensor(float(other)))
            per = torch.where(painted, per, torch.tensor(BLOCK))      # unpainted: global only
            glob = torch.where(painted, torch.tensor(BLOCK if self.exclusive else 0.0),
                               torch.tensor(0.0))
            b = torch.cat([glob, per], 1).repeat_interleave(self.n_tokens, dim=1)
            self._cache[key] = b.to(device, dtype)
        return self._cache[key]

    def self_bias(self, n_query: int, device, dtype) -> torch.Tensor:
        """[Q, Q]"""
        key = ("s", n_query, dtype)
        if key not in self._cache:
            lab = self._labels_at(n_query)
            painted = lab >= 0
            both = painted[:, None] & painted[None, :]
            same = lab[:, None] == lab[None, :]
            hard = not math.isfinite(self.self_)
            pos, neg = (0.0, BLOCK) if hard else (float(self.self_), -float(self.self_))
            b = torch.zeros(n_query, n_query)
            b[both & same] = pos
            b[both & ~same] = neg
            self._cache[key] = b.to(device, dtype)
        return self._cache[key]


@dataclass
class TokenState:
    """Paint-with-words state: ``regions`` is [H, W] labels at latent res (-1 unpainted);
    ``token_sets[i]`` are prompt token positions belonging to region ``i``."""

    labels: torch.Tensor
    token_sets: list[list[int]]
    w: float = 0.4
    suppress: bool = True
    sigma: float = 0.0
    stop: float = 1.0
    step: int = 0
    n_steps: int = 25
    n_tokens: int = 77
    _cache: dict = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.step < self.stop * self.n_steps

    def region_matrix(self, n_query: int, device, dtype) -> torch.Tensor:
        """[Q, 77]: +1 where the pixel is in the token's region, -1 (if suppress) where a
        region token's region does not contain the pixel, 0 for unassigned tokens."""
        key = (n_query, dtype)
        if key not in self._cache:
            h, w = self.labels.shape
            rows = math.isqrt(n_query * h // w)
            lab = _downsample_labels(self.labels, len(self.token_sets), h // rows).reshape(-1)
            m = torch.zeros(n_query, self.n_tokens)
            for i, toks in enumerate(self.token_sets):
                inside = (lab == i).float()[:, None]
                val = inside - (1 - inside) * float(self.suppress)
                m[:, toks] = val
            self._cache[key] = m.to(device, dtype)
        return self._cache[key]


class TokenAttnProcessor:
    """Cross-attention with paint-with-words logit bias on the conditional branch."""

    def __init__(self, state: TokenState):
        self.state = state

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, **kwargs):
        b, n, _ = hidden_states.shape
        q, k, v = (attn.to_q(hidden_states), attn.to_k(encoder_hidden_states),
                   attn.to_v(encoder_hidden_states))
        hd = k.shape[-1] // attn.heads
        q, k, v = (t.view(b, -1, attn.heads, hd).transpose(1, 2) for t in (q, k, v))
        st = self.state
        if st.active:
            scores = (q @ k.transpose(-1, -2)) * attn.scale                # [b, h, Q, 77]
            m = st.region_matrix(n, q.device, q.dtype)
            wt = st.w * math.log1p(st.sigma)
            cond = scores[b // 2:]
            scores = torch.cat([scores[: b // 2],
                                cond + wt * cond.amax(-1, keepdim=True) * m], 0)
            out = scores.softmax(-1) @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, -1, attn.heads * hd).to(q.dtype)
        return attn.to_out[1](attn.to_out[0](out))


class RegionalAttnProcessor:
    def __init__(self, state: RegionalState, is_cross: bool):
        self.state, self.is_cross = state, is_cross

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, **kwargs):
        b, n, _ = hidden_states.shape
        ctx = encoder_hidden_states if self.is_cross else hidden_states
        q, k, v = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        hd = k.shape[-1] // attn.heads
        q, k, v = (t.view(b, -1, attn.heads, hd).transpose(1, 2) for t in (q, k, v))

        mask = None
        st = self.state
        if st.active and self.is_cross:
            bias = st.cross_bias(n, q.device, q.dtype)
            mask = torch.zeros(b, 1, n, bias.shape[1], device=q.device, dtype=q.dtype)
            mask[b // 2:] = bias                       # CFG batch is [uncond, cond]
        elif st.active and st.self_ != 0 and n >= st.self_min_tokens:
            bias = st.self_bias(n, q.device, q.dtype)
            if st.self_branch == "cond":
                mask = torch.zeros(b, 1, n, n, device=q.device, dtype=q.dtype)
                mask[b // 2:] = bias
            else:
                mask = bias[None, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(b, -1, attn.heads * hd).to(q.dtype)
        return attn.to_out[1](attn.to_out[0](out))


@contextlib.contextmanager
def regional_processors(unet, state: RegionalState):
    original = unet.attn_processors
    unet.set_attn_processor({name: RegionalAttnProcessor(state, is_cross="attn2" in name)
                             for name in original})
    try:
        yield
    finally:
        unet.set_attn_processor(original)


def concept_prompt(c: Concept) -> str:
    return f"a photo of {c.prompt}"


@torch.inference_mode()
def _encode(pipe, prompts: list[str]) -> torch.Tensor:
    ids = pipe.tokenizer(prompts, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt").input_ids.to(pipe.device)
    return pipe.text_encoder(ids)[0]                                 # [n, 77, 768]


def generate(labels: np.ndarray, *, cross: float = 2.0, exclusive: bool = True,
             self_: float = 0.0, self_branch: str = "both", self_min_tokens: int = 0,
             stop: float = 0.5, global_prompt: str | None = None,
             concept_prompts: dict[str, str] | None = None, seed: int = 0, steps: int = 25,
             guidance: float = 7.5, negative: str = sd15.NEGATIVE,
             palette: list[Concept] = PALETTE) -> np.ndarray:
    """Mechanism C on a label map (``semantic.to_labels``). Returns a uint8 RGB image."""
    pipe = sd15.base()
    concepts = present(labels, palette)
    concept_prompts = concept_prompts or {}
    prompts = [global_prompt or compose_prompt(labels, palette)]
    prompts += [concept_prompts.get(c.key, concept_prompt(c)) for c in concepts]
    emb = _encode(pipe, prompts).reshape(1, -1, pipe.text_encoder.config.hidden_size)
    neg = _encode(pipe, [negative]).repeat(1, len(prompts), 1)

    # Relabel to the order of ``concepts`` (= order of the concept prompts), then downsample to
    # latent resolution.
    rel = np.full(labels.shape, -1, np.int64)
    for i, c in enumerate(concepts):
        rel[labels == palette.index(c)] = i
    lat = _downsample_labels(torch.from_numpy(rel), len(concepts), 8)
    h, w = labels.shape
    state = RegionalState(labels=lat, n_concepts=len(concepts), cross=cross, exclusive=exclusive,
                          self_=self_, self_branch=self_branch,
                          self_min_tokens=self_min_tokens, stop=stop, n_steps=steps)

    def on_step(_pipe, i, _t, kw):
        state.step = i + 1
        return kw

    with regional_processors(pipe.unet, state):
        out = pipe(prompt_embeds=emb, negative_prompt_embeds=neg, num_inference_steps=steps,
                   guidance_scale=guidance, height=h, width=w,
                   generator=torch.Generator("cpu").manual_seed(seed),
                   callback_on_step_end=on_step)
    return np.asarray(out.images[0].convert("RGB"))


def _token_positions(tokenizer, prompt: str, phrases: list[str]) -> list[int]:
    """Positions (in the padded 77-token sequence, BOS = 0) of any of ``phrases`` in ``prompt``."""
    ids = tokenizer(prompt, truncation=True, max_length=tokenizer.model_max_length).input_ids
    found: set[int] = set()
    for ph in phrases:
        sub = tokenizer(ph, add_special_tokens=False).input_ids
        for i in range(len(ids) - len(sub) + 1):
            if sub and ids[i: i + len(sub)] == sub:
                found.update(range(i, i + len(sub)))
    return sorted(found)


def _phrases(c: Concept) -> list[str]:
    words = [c.prompt] + ([c.plural] if c.plural else [])
    out = []
    for w in words:
        for art in ("a ", "an ", "the "):
            w = w.removeprefix(art)
        out.append(w)
    return out


def generate_tokens(labels: np.ndarray, *, w: float = 0.4, suppress: bool = True,
                    stop: float = 1.0, prompt: str | None = None,
                    phrases: dict[str, list[str]] | None = None, seed: int = 0,
                    steps: int = 25, guidance: float = 7.5, negative: str = sd15.NEGATIVE,
                    palette: list[Concept] = PALETTE, control: np.ndarray | None = None,
                    control_scale: float = 0.5, control_end: float = 1.0) -> np.ndarray:
    """Paint-with-words on a label map with one shared prompt (default ``compose_prompt``).

    With ``control`` (an ADE20K map, ``semantic.to_ade``), the segmentation ControlNet also
    steers the layout; paint-with-words applies to the U-Net's cross-attention only.
    """
    pipe = sd15.base() if control is None else sd15.seg()
    concepts = present(labels, palette)
    prompt = prompt or compose_prompt(labels, palette)
    phrases = phrases or {}
    token_sets = [_token_positions(pipe.tokenizer, prompt, phrases.get(c.key, _phrases(c)))
                  for c in concepts]
    rel = np.full(labels.shape, -1, np.int64)
    for i, c in enumerate(concepts):
        rel[labels == palette.index(c)] = i
    lat = _downsample_labels(torch.from_numpy(rel), len(concepts), 8)
    state = TokenState(labels=lat, token_sets=token_sets, w=w, suppress=suppress, stop=stop,
                       n_steps=steps)
    sched = pipe.scheduler

    def on_step(_pipe, i, _t, kw):
        state.step = i + 1
        if i + 1 < len(sched.sigmas):
            state.sigma = float(sched.sigmas[i + 1])
        return kw

    original = pipe.unet.attn_processors
    pipe.unet.set_attn_processor({name: TokenAttnProcessor(state) if "attn2" in name
                                  else AttnProcessor2_0() for name in original})
    try:
        sched.set_timesteps(steps)
        state.sigma = float(sched.sigmas[0])
        h, wd = labels.shape
        extra = {} if control is None else {
            "image": Image.fromarray(control), "controlnet_conditioning_scale": control_scale,
            "control_guidance_end": control_end}
        out = pipe(prompt, negative_prompt=negative, num_inference_steps=steps, **extra,
                   guidance_scale=guidance, height=h, width=wd,
                   generator=torch.Generator("cpu").manual_seed(seed),
                   callback_on_step_end=on_step)
    finally:
        pipe.unet.set_attn_processor(original)
    generate_tokens.last_token_sets = dict(zip([c.key for c in concepts], token_sets))
    return np.asarray(out.images[0].convert("RGB"))
