# dogpaint

A real-time **semantic paintbrush**. The user picks a concept from a small palette (for example `dog`, `cat`, `cloud`, or `erase`) and paints rough strokes on a canvas. As the brush moves, a small, specialized diffusion model turns the rough paint inside the stroke into a detailed rendering of that concept, live.

## Goals

1. **Interactive speed.** Results update while the user is still dragging the brush, on a single local GPU or Apple Silicon machine. The model runs in 1–2 denoising steps on a small patch, not a full image.
2. **Stays in the brush and in the domain.** The model draws only the selected concept, only where the user painted, and follows the rough silhouette and colors of the stroke. It must not make up backgrounds, scenery, or other objects (for example, grass and trees around a painted dog).
3. **A fixed concept palette.** Users choose from a short, predefined list of concepts. There is no free-form text prompt.

## Non-goals

- General-purpose text-to-image generation or open-ended prompting.
- Generating or recomposing whole scenes. Edits stay local to the brush stroke.

## Intended approach

The brainstorm proposed the following. These are working assumptions for planning, not settled decisions.

- **Runtime model**
  - Precompute the concept embeddings and drop the text encoder at runtime.
  - Use lightweight spatial conditioning: a 9-channel inpainting-style input (noisy latent, canvas latent, and brush mask) or a T2I-Adapter.
  - Use a small backbone (candidates: BK-SDM-Tiny, SDXS, Sana-0.6B) with the TAESD tiny decoder.
- **Training**, in three stages:
  1. Fine-tune a teacher model on the target domain, using synthetic pairs of crude brush strokes and the objects they represent. Build the pairs from segmented object cutouts placed on neutral backgrounds, so the model never learns which backgrounds go with which objects.
  2. Distill the teacher into a smaller, dense student model. The brainstorm chose distillation over sparsification because a smaller dense model runs faster on any hardware.
  3. Use step distillation (LCD or DMD2) to get down to 1–2 steps, with classifier-free guidance built into the weights.
- **Inference loop**
  1. Crop a patch around the active stroke.
  2. Partially noise the painted patch (about 60–75% strength, SDEdit-style).
  3. Run 1–2 steps conditioned on the chosen concept.
  4. Feather the result back into the canvas using the brush mask.

## Open questions

- Which hardware to target, and the latency budget for each stroke update.
- The first set of concepts, and the datasets to train them from.
- Which kind of spatial conditioning to use: the inpainting-style input or a T2I-Adapter.
- Which base model to start from.
- What `erase` means: restore the canvas, or fill with neutral background.
- Whether an off-the-shelf few-step model (for example SD-Turbo) is good enough for a first prototype before any custom training.

The original brainstorm notes are in [docs/brainstorm-notes.md](docs/brainstorm-notes.md).
