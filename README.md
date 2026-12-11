# dogpaint: Painting with Semantic Colors

A research project. The question:

> **Can you paint a picture by choosing *what* goes where instead of *which color* goes there?**
>
> The palette holds concepts, not pigments: `dog`, `grass`, `sky`, `cloud`, `water`, … Every stroke
> says "this region is a dog". A diffusion model turns the painted map into an image that
> follows the layout and fills in convincing content.

This is still an exploration. The aim right now is to find out what works, what feels good to paint
with, and how the results fail. How fast it runs and what the eventual app looks like come later,
shaped by what we find. Part 1 covers the research; Part 2 keeps the earlier architecture notes for a
fast, on-device version, deferred until the research tells us it's worth building.

---

# Part 1 — Research (current)

## How we work

* **Notebooks first.** Each idea gets a [marimo](https://marimo.io) notebook in `notebooks/` with a
  paint canvas (`dogpaint/canvas.py`) to try it by hand. Reusable code moves into the `dogpaint`
  package once more than one notebook needs it.
* **Regular, non-distilled models.** Use standard checkpoints with their **text encoder** and
  20–50 sampling steps, so any concept can be typed in and nothing is limited by distillation. A few
  seconds per image is fine.
* **Qualitative first.** Judge by looking: a fixed set of test paintings plus free painting. Add
  metrics only when they answer a question we can't settle by eye.
* **Write down what we learn.** Findings, surprises and dead ends go in `EXPERIMENTS.md` (the plan and
  research log). Choices we commit to go in `results/DECISIONS.md`.

## Research questions

1. **Does it work at all?** Given a painted map of 2–5 concepts, can an off-the-shelf model produce an
   image that respects the regions *and* looks coherent? It should look like one scene, not a collage.
2. **Which mechanism works best?** Several ways to tie a region to a concept exist (below); they differ in
   how tightly they follow the shapes, how well regions blend, and how many concepts they support.
3. **What does a "semantic color" carry?** Only identity ("dog"), or appearance too? For example, does
   painting the dog region brown give a brown dog? Can a stroke carry modifiers ("sleeping dog")?
4. **What about unpainted space?** Should the model invent a background, keep the existing canvas, or
   treat empty space as "anything"?
5. **How should it feel to paint?** Regenerate the whole image or only the edited region? Keep earlier
   content stable while new strokes are added (fixed seeds, inpainting)? What do erasing and
   overpainting mean?
6. **How precise do strokes need to be?** Crude blobs and outlines vs. careful silhouettes: does the
   model fill in a dog's shape from a blob, or need a dog-shaped stroke?

## Mechanisms to compare

All of these run on a standard Stable Diffusion model (SD 1.5 first, for the widest choice of
add-ons; SDXL later if quality needs it):

| Mechanism | How the painted map steers the model | Expected strengths / risks |
| :--- | :--- | :--- |
| **A. SDEdit from the painted image** | Paint flat colors, noise them part-way, denoise with one prompt naming every concept | Simplest baseline; ignores *which* color means what, so concepts may land in the wrong regions |
| **B. Segmentation ControlNet** | A ControlNet trained on ADE20K semantic maps takes the painted map, with each class having a fixed color | Works out of the box; limited to ADE20K's 150 classes and their fixed colors |
| **C. Regional cross-attention** ("paint with words", from eDiff-I) | Each concept's prompt tokens may only attend to pixels in its region | Any concept, no training; needs a custom attention processor; may bleed at boundaries |
| **D. Region-wise denoising** (MultiDiffusion-style) | Each region is denoised with its own prompt, and the predictions are combined per step using the masks | Strong region control; seams between regions; slower (one pass per concept) |
| **E. Region-by-region inpainting** | An inpainting model fills one region at a time with its concept | Natural fit for an incremental painting UI; order-dependent; slow |

Related work worth reading as we go: SpaText (text-to-image with free-form semantic maps), GLIGEN
(grounded generation), ControlNet and T2I-Adapter, and MultiDiffusion.

## Status

* **Done (infrastructure we keep):** uv project, a paint canvas widget for marimo, COCO data tools,
  timing and quality-metric helpers.
* **Done (an early detour):** Phases 1–4 of a *deployment* track. They looked at single-concept "dog"
  brushing with 1-step distilled models, latency budgets, and Core AI/MLX runtimes. It answered some
  speed questions early (recorded in `results/DECISIONS.md`) but skipped the research question above,
  so it is **paused**.
* **Next:** the semantic-painting proof of concept: test paintings, mechanisms A–E, notebooks
  `r01`+. See `EXPERIMENTS.md`.

---

# Part 2 — Later: a fast, on-device paintbrush (deferred)

> These notes came from an early design conversation, before any experiments. They are *hypotheses*
> about how to make semantic painting run in real time on a Mac. They stay here as context. Don't
> build on them until Part 1 shows which mechanism and interaction are worth making fast. What
> the deployment track measured is in `results/DECISIONS.md`.

## Target constraints (as first imagined)

* **Domain:** a fixed palette of "things" like `dog`, `cat`, `cloud`, `erase`.
* **Conditioning:** spatial control (masks, brush strokes, semantic maps, or regional conditioning).
* **Latency:** real-time stroke feedback, i.e. **1–4 step inference**.
* **Runtime:** Apple Silicon Neural Engine and GPU via **Core AI** and **MLX**.

## System architecture: stripping down for speed and control

* **Drop the text encoder at runtime.** With a fixed palette, pre-compute the text embeddings offline
  into a small lookup table. That saves 1–4 GB and all text-encoding time. *(Conflicts with the
  research goal of typing any concept; revisit after Part 1.)*
* **Lightweight spatial conditioning** instead of a full ControlNet:
  * **Inpainting-style input:** noisy latent (4 ch) + canvas latent (4 ch) + brush mask (1 ch) into a
    9-channel input convolution.
  * **T2I-Adapter:** a ~70M-parameter encoder that injects multi-scale features from the strokes.
* **Pruned backbone + TAESD.** A tiny autoencoder decodes in milliseconds instead of tens of
  milliseconds, and at 1–4 steps the decoder otherwise *dominates* latency. Pair it with a small
  backbone (SDXS, BK-SDM-Tiny, …).

## Training and distillation pipeline

1. **Domain fine-tuning (the teacher):** fine-tune a spatially conditioned model on the palette's
   concepts. Training on isolated subjects over neutral backgrounds may stop it from adding
   co-occurring scenery. Concept erasure (UCE, ESD) is an option for unwanted concepts.
2. **Architectural distillation (the student):** a smaller *dense* network trained to match the
   teacher's outputs and intermediate features.
3. **Step distillation (20 → 1–4 steps):** LCM/PCM, DMD2, ADD (SDXL-Turbo style) or progressive
   distillation, with classifier-free guidance baked into the weights.

## Real-time inference loop

1. **Crop** around the active stroke plus a context margin (e.g. 256×256).
2. **Partial denoising (SDEdit):** encode the painted patch, add noise at ~60–75% strength, run 1–2
   steps toward the concept.
3. **Blend** the result back under a feathered brush mask.

## Sparsification vs. distillation

**Dense student distillation is preferred.** Dense tensors map cleanly onto Neural Engine and GPU
matrix kernels with predictable latency. Unstructured pruning rarely speeds anything up without
special sparse kernels. Structured pruning needs recovery fine-tuning, and by then it is converging
toward a smaller dense model anyway.

| Dimension | Sparsification (pruning + fine-tuning) | Knowledge distillation |
| :--- | :--- | :--- |
| **Mechanism** | Zeroes out low-magnitude or inactive weights/heads, then fine-tunes to recover | Trains a smaller dense architecture to mimic the teacher |
| **Hardware speedup** | Rare without special kernels (e.g. 2:4 sparsity); structured pruning faster but less accurate | Immediate on any hardware, since tensors are smaller |
| **Overfitting risk** | High on small datasets unless recovery training is regularized | Lower; soft teacher targets regularize |
| **Best use** | Keeping the exact base architecture on hardware with 2:4 sparse kernels | Maximum throughput and clean deployment |

## Apple Silicon deployment

* **Export** with Core AI (`coreai-torch`, `coreai-build`) and/or MLX; profile on Neural Engine and
  GPU.
* **Quantize** weights (int8, int4 per-block, or palettized), keeping spatial-conditioning
  projections and normalization layers in fp16.
* **Decoder:** a tiny autoencoder (TAESD-style).
