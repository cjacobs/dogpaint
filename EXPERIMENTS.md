# Experiments: Plan and Research Log

Two tracks. **Track A** (active) asks whether painting with semantic colors works and how it should
feel. **Track B** (paused) asked how a fast on-device version could be built. It ran first, and its
results wait in `results/DECISIONS.md` until Track A says what is worth making fast.

Notebooks are **marimo** (`uv run marimo edit notebooks/<name>.py`). Track A notebooks are numbered
`r01`, `r02`, …; Track B's are `00`–`03`.

---

## Track A: Semantic painting proof of concept (active)

### Ground rules

* **Model:** a regular, non-distilled Stable Diffusion with its text encoder: **SD 1.5 at 512×512**
  first, for the broadest choice of ControlNets, adapters and inpainting variants; **SDXL** if quality
  becomes the bottleneck. Use a standard sampler at 20–30 steps, with classifier-free guidance.
* **Speed doesn't matter yet.** A few seconds per image on the M4 Pro is fine. Don't optimize until a
  result is worth optimizing.
* **Judge by eye first.** Every notebook shows the painted map next to the output and has a canvas for
  free painting. Numbers come later and answer specific questions.

### Shared pieces to build (in `dogpaint/`, as notebooks need them)

* **Semantic palette:** a small table of `concept → (display color, prompt text)`, e.g.
  `dog → brown, "a dog"`. Converts a painted RGB map into one mask per concept by nearest palette
  color, tolerating anti-aliased stroke edges.
* **Palette canvas:** a version of `PaintCanvas` with concept buttons instead of a color picker, plus
  an eraser. Painted maps can be saved and reloaded.
* **Test paintings:** 6–10 fixed layouts drawn in code so results are comparable across mechanisms,
  for example:
  sky over grass with a dog in the middle · two dogs · dog and cat side by side · a beach (sky, sea,
  sand) · clouds in a sky · a tiny dog in a big field · a dog-shaped silhouette vs. a crude blob of the
  same size.

### Experiments

| # | Notebook | Question | What it does |
| :--- | :--- | :--- | :--- |
| r01 | `r01_semantic_palette.py` | Does the simplest thing work? | Palette + canvas. Mechanism **A** (SDEdit from the painted colors, one combined prompt) vs. **B** (segmentation ControlNet, with palette concepts mapped to ADE20K classes) on the test paintings |
| r02 | `r02_regional_attention.py` | Can any concept be tied to any region? | Mechanism **C**: cross-attention masking ("paint with words"). Sweep how strongly regions are enforced and for how many steps |
| r03 | `r03_region_denoising.py` | Does per-region denoising give cleaner regions? | Mechanism **D**: MultiDiffusion-style per-region predictions combined by mask each step; look at seams and coherence |
| r04 | `r04_incremental_inpainting.py` | What is it like to paint *incrementally*? | Mechanism **E**: each new stroke inpaints only its region with its concept; earlier content stays put |
| r05 | `r05_compare.py` | Which mechanism wins, and where? | Grid of all mechanisms × test paintings, plus light metrics: **layout agreement** (a semantic segmenter's map of the output vs. the painted map) and **per-region concept score** (CLIP on each region) |

Follow-ups once a mechanism looks promising (README questions 3–6):

* **Appearance:** does the painted color shade the result (a brown vs. a white dog region)? Can a
  concept carry modifiers ("a sleeping dog")?
* **Stroke precision:** blob vs. silhouette vs. outline. Reuse the Phase 1 brush generator to make
  crude versions of real COCO masks.
* **Unpainted space:** invent a background, keep the canvas, or treat it as a "background" concept?
* **Interaction:** whole-image vs. local regeneration, seed locking for stability between strokes,
  erasing and overpainting.

### Research log

Newest first. Record surprises, failures and anything that changes the plan, with links to
notebooks and result images.

* **2026-12-11: r02b, paint-with-words + segmentation ControlNet (C + B).**
  Same notebook (`r02_regional_attention.py`, variant "paint-with-words + ControlNet"); configs
  `CB_*` in `dogpaint/r02.py` (9 paintings × 4 configs × 2 seeds). Paint-with-words (w = 0.4)
  runs on the U-Net's cross-attention; the ControlNet sees the ADE map. In that map, objects are
  either their class (`class`: dog → animal), a no-class hole (`hole`), or painted over with the
  nearest background (`fill`).
  **Best combination so far.**
  * **Layout is now reliable at both seeds.** Horizon, sea/sand bands, mountain outlines and tree
    positions match the paint, and painted clouds appear where painted. Clouds have no ADE class,
    so their placement comes from paint-with-words alone.
  * **`fill`, scale 0.5: natural objects in the right place.** In `two_dogs` both dogs are placed
    at both seeds. `dog_and_cat` seed 0 is correct (dog left, cat right), but seed 1 loses the dog.
    The tiny dog appears near its spot. The beach dog is present.
  * **`class` / `hole`: objects take the painted shape.** This gives a dog in exactly the painted
    pose for the silhouette (tail up). For blobs it gives round dog faces and the frisbee dog again.
    `dog_and_cat` gets both animals on the correct sides at both seeds, but blob-shaped.
    `hole` ≈ `class`.
  * **This makes a natural user-facing knob:** "follow my shape" (`class`) vs. "just put one here"
    (`fill`), possibly per stroke.
  * **Scale 0.8 reintroduces literal shapes** (egg trees, pyramid mountains); 0.5 is the sweet spot.
  * **Sky texture:** boosting "blue sky" fills skies with mackerel-cloud texture, and the sea
    reflects it. With paint-with-words on *object words only* (background left to the ControlNet):
    * Skies become natural again.
    * But the layout loosens: objects grow to fill the frame, and an extra animal appears.
    * Raising the ControlNet scale to 0.7 restores most of the layout (dog left, cat right;
      triangular mountains), with objects still oversized.
    * Painted clouds lose their placement: they have no ADE class, so they need their words boosted.
    * Next to try: boost only things plus concepts without an ADE class, and give stuff a smaller
      weight than things.
  * **Speed:** ~19 s per image (ControlNet adds ~40%).

* **2026-12-11: r02, regional attention (C) on SD 1.5.**
  `notebooks/r02_regional_attention.py`; code in `dogpaint/regional.py`; batch via
  `uv run python -m dogpaint.r02` (9 paintings × 4 configs × 2 seeds → `data/r02/`, compared
  against r01's prompt-only / A / B images with the same prompts and seeds).
  **Short answer: paint-with-words is the first mechanism that puts *which* object *where*,
  while staying photographic. But the control is soft.**
  * **Paint-with-words, w = 0.4 (eDiff-I default) is the sweet spot.** It uses one scene prompt;
    each region boosts its own words by `w·log(1+σ)·max(logits)`.
    * `dog_and_cat` seed 0: dog left, cat right, as painted. Neither A nor B could do this.
      Seed 1: the cat is placed right, but the dog is small.
    * `two_dogs`: two dogs in roughly the painted spots, both seeds.
    * Trees land at the sides, and the sky/sea/sand bands and mountain band follow the paint.
  * **The weight range is narrow.**
    * w = 0.2 is nearly identical to prompt-only.
    * w = 0.6 already turns hazy and washed out, with streaky clouds and odd props.
    * w ≥ 1 breaks into texture soup (smoke tests).
    * Out-of-region suppression does almost nothing, because the BOS token dominates attention anyway.
  * **Soft control:** objects come out smaller than painted and sit only near their blob, and the
    tiny dog is sometimes lost. Stroke *shape* is ignored: the silhouette painting gives a generic
    dog, not the painted pose. Boosting "blue sky" over the sky region tends to fill it with
    mackerel-cloud texture.
  * **Separate prompts per region (each region sees only "a photo of a dog" for the first half of
    the steps):** coherent images with good background layout, but objects often go missing
    (one dog of two, the dog of dog+cat, the beach dog in seed 1). A small region attending only to
    a full-sentence prompt doesn't reliably make the object. Diagnostic: red/blue halves land exactly
    where painted, so the masks are right; the failure is semantic, not spatial. In this exclusive
    mode the `cross` boost is a no-op, because softmax ignores a constant shift.
  * **Biasing self-attention (DenseDiffusion-style) failed on plain SD 1.5:**
    * Low-resolution layers produce magenta skies and smeared blobs.
    * Applying it to the conditional branch only is catastrophic, because CFG amplifies the
      difference between the branches.
    * High-resolution layers only is harmless but has no effect.
    (The DenseDiffusion paper scales its bias by the score range and adds a time decay; not tried.)
  * **Speed:** paint-with-words computes cross-attention by hand; it's ~13 s per image, the same as
    plain txt2img.

  **What this suggests:**
  1. **Two complementary controls:** B (seg ControlNet, low scale) is good at *stuff* layout;
     paint-with-words is good at *object identity and rough placement*. Combining them, using
     ControlNet for the background classes and PwW tokens for things, is the obvious next test.
  2. **Position is controllable; size and shape are not.** If the app's promise is "paint a dog
     *here*", that works. "Paint *this* dog shape" needs A or B with an accurate silhouette, or the
     region-wise denoising of D.
  3. **For D (MultiDiffusion-style):** the separate-prompt failure (small regions don't make
     objects) is a warning. D should let object regions borrow context from the whole image
     (bootstrapping / background mixing in the early steps).

* **2026-12-11: r01, SDEdit (A) vs. segmentation ControlNet (B) on SD 1.5.**
  `notebooks/r01_semantic_palette.py`; batch via `uv run python -m dogpaint.r01` (9 test paintings ×
  prompt-only, A at strength 0.6/0.75/0.9, B at scale 0.5/1.0 × 2 seeds → `data/r01/`).
  **Short answer to "does it work at all?": yes for the background, not yet for objects.**
  * **B lays out the background well.** Sky, grass, sea, sand, mountains and trees land where they
    were painted and look photographic. That already reads as "painting a scene".
  * **B at full scale takes shapes literally.** Every crude shape becomes an object of that
    shape: elliptical trees → green eggs or topiary, triangular mountains → white pyramids, dog
    blobs → a dog *inside* a round frisbee, plate or pool float. At scale 0.5 this mostly goes away:
    the dogs are natural and roughly where painted, at the cost of looser outlines.
  * **B rewards shape-accurate strokes.** The dog *silhouette* gave a convincing dog matching the
    painted pose at both scales, so for B the stroke has to look like the thing.
  * **B can't tell dog from cat.** Both are ADE `animal`, so which animal goes where comes only from
    the prompt. In `dog_and_cat` you get two cats, or a cat and a blue ball. `cloud` has no ADE class
    and is dropped; clouds still appear, because the prompt asks for them, but not where painted.
  * **A turns flat paint into flat illustrations.** At 0.6 almost nothing changes. At 0.75 every
    painting becomes clean vector-style clip art that follows the layout exactly: cartoon dogs,
    cartoon trees, cartoon mountains (appealing in its own right). At 0.9 it becomes photographic,
    but objects drift, grow, or vanish (the cat disappears, two dogs merge). There's no strength that
    gives both photographic *and* faithful.
  * **Small objects work everywhere.** `tiny_dog` gives a small dog near the painted spot for every
    mechanism.
  * **Unpainted canvas:** with A at 0.9 it becomes more field; with B (black = "no class") it becomes
    plausible ground such as pavement or steps. Neither leaves it alone.
  * **Speed (FYI):** SD 1.5 is ~0.3 s per U-Net step at 512 px, ~2.5× slower than SD 2.1-based
    models. Likely cause: head dims of 40/80/160 missing the fast attention path on MPS. With
    guidance, it's ~16–27 s per image. Fine for now.

  **What this suggests:**
  1. **Things and stuff need different treatment.** Background regions can be crude. Objects need
     either an accurate shape, or a mechanism where the region says *where* the object is without
     dictating its *outline*. That's what regional attention (C) and region-wise denoising (D)
     promise, so they are the next experiments.
  2. **Per-concept identity matters.** A fixed label set (ADE) can't express "dog here, cat there".
     Mechanisms keyed on text per region (C, D, E) avoid this.
  3. **Worth trying cheaply in B:** per-concept control strength (strong for stuff, weak for things),
     and ending control partway through sampling.
  4. **A could become a style.** "Flat paint → clean illustration" at 0.75 might be a feature
     ("illustration mode"), not just a failure.

* **2026-12-11: Direction change.** Track B was moving toward distillation, compression and runtime
  choices before we knew whether semantic painting works or how it should behave. Track B is paused,
  and Track A starts with full, non-distilled models.
* **2026-12-11 (from Track B, Phase 3): single-concept brushing with a 1-step model.** Painting a
  crude dog-colored blob and asking SDXS for "a photo of a dog" produced a recognizable dog only about
  a third of the time. The common failures say something about the research problem itself:
  * **It ignores the shape.** The model draws *a* dog (often a front-facing head shot) instead of
    the painted pose, and the mask then crops it. → Shape adherence needs real spatial conditioning,
    not just a starting image (mechanisms B–E).
  * **It wants to paint a scene.** Outside the stroke it generates sky, grass or a studio backdrop.
    → Painting a *whole* scene of concepts, as Track A does, may suit the model better than isolated
    objects on blank canvas.
  * **Low-contrast strokes fail.** Gray-on-gray blobs become unrelated objects. → With SDEdit, the
    painted colors matter as much as the prompt (README question 3).

---

## Track B: Deployment feasibility (paused 2026-12-11)

Single-concept "dog" brushing with 1-step distilled models, aimed at a real-time Mac app. Details and
numbers are in `results/DECISIONS.md`.

| Phase | Notebook / code | Outcome |
| :--- | :--- | :--- |
| 0. Setup | `00_env_check.py` | uv project, timing harness |
| 1. Data + brush generator | `01_brush_generator.py`, `dogpaint/brush.py` | 200-dog eval set with synthetic crude brushes (reusable for Track A stroke-precision tests) |
| 2. Latency sweep | `02_latency.py` | SDXS-512 + TAESD ≈ 36 ms per update at 256 px on PyTorch MPS; Sana and full VAE far too slow |
| 3. Zero-training quality | `03_sdedit_quality.py` | Best 1-step result: dog detected in 34% of samples (vs. 79% for real dogs); failure modes in the research log above |
| 4. Runtimes (partial) | `dogpaint/export_coreai.py`, `dogpaint/mlx_sd/`, `dogpaint/compress.py` | fp16 at 256 px: Core AI Neural Engine 28.5 ms, Core AI GPU 36 ms, MLX 42 ms; compression sweep not run |

**If resumed:** finish Phase 4 (compression sweep, and image quality of the Neural Engine's lower-precision
output), then Phase 5 (conditioning approach). Both should be re-scoped around whatever mechanism Track A
picks. A fixed palette with no text encoder, and a 1-step model, may not survive Track A's findings.
