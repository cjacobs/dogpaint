# Real-Time, Domain-Constrained Semantic Paintbrush Architecture

Notes on building a fast, specialized diffusion model for interactive semantic image editing without out-of-domain hallucinations.

---

## 1. System Architecture: Stripping Down for Speed & Control

A standard text-to-image diffusion pipeline is too slow and open-ended for live brushing. Simplify it into three lightweight components:

* **Drop the Text Encoder at Runtime:** Since the paint application has a fixed palette of "things" (e.g., `dog`, `cat`, `cloud`, `erase`), pre-compute the CLIP/T5 text embeddings once offline and save them as a small lookup dictionary (`embeddings.pt`, a few kilobytes). This eliminates 1–4 GB of VRAM overhead and reduces text-encoding latency to zero.
* **Lightweight Spatial Conditioning (T2I-Adapter or Inpaint Mask):** Instead of a full ControlNet (which duplicates half the U-Net), use one of the following:
  * **Concatenated Mask + Latent (Inpainting style):** Feed the noisy latent (`4ch`), the current canvas latent (`4ch`), and the user's binary brush mask (`1ch`) directly into a 9-channel input convolutional layer.
  * **T2I-Adapter:** A compact (~70M parameter) external encoder that injects multi-scale features from the user's rough brush strokes into the U-Net/DiT.
* **Pruned Backbone + TAESD (Tiny AutoEncoder):**
  * Replace the standard VAE decoder (~30–50ms per frame) with **TAESD** (Tiny AutoEncoder for Stable Diffusion), which decodes latents in **~1–2ms** with nearly identical visual quality for live painting.
  * Use an architecturally pruned backbone (such as **BK-SDM-Tiny**, **SDXS**, or **Sana-0.6B**) so each denoising step completes in a few milliseconds.

---

## 2. Training & Distillation Pipeline

To achieve both **strict domain boundaries** (drawing only target objects with no hallucinated backgrounds) and **real-time inference speed (1–4 steps)**, train across three stages:

### Stage 1: Strict Domain Fine-Tuning (The Teacher)
* **Dataset Construction:** Take segmented cutouts of your target classes (e.g., dogs from COCO/OpenImages) and composite them onto **solid neutral/transparent backgrounds** or existing canvas crops. Pair these with synthetic "crude brush" versions created via heavy morphological dilation, Gaussian blur, and color quantization of the ground-truth mask/image.
* **Preventing Hallucinations:** Training exclusively on isolated subjects over neutral/alpha backgrounds with tight brush masks prevents the model from learning co-occurrence priors (e.g., placing dogs on grass next to trees).
* **Concept Erasure / Negative Guidance:** Optionally apply **Unified Concept Editing (UCE)** or **ESD (Erased Stable Diffusion)** on unwanted background concepts, or bake negative prompts into the distilled weights.

### Stage 2: Architectural Pruning + Knowledge Distillation (The Student)
* Drop redundant middle blocks from the fine-tuned teacher (or initialize a smaller student architecture like BK-SDM-Tiny or SD-Turbo).
* Train the student to match both the teacher's predicted noise/velocity ($\mathcal{L}_{\text{KD}}$) and intermediate feature maps ($\mathcal{L}_{\text{feat}}$) on synthetic brush-to-object pairs.

### Stage 3: Step Distillation (20 Steps → 1–2 Steps)
* Apply **Latent Consistency Distillation (LCD)** or **DMD2 (Distribution Matching Distillation)** on top of the narrow student model.
* Bake Classifier-Free Guidance (`guidance_scale ~ 1.5–2.0`) directly into the distilled weights during this phase to avoid doubling the batch size during inference.

---

## 3. Real-Time Inference Loop (Interactive Canvas)

When the user drags a brush across the canvas, run inference locally rather than processing the entire image:

1. **Bounding-Box Crop:** Compute the bounding box around the active brush stroke plus a small context margin (e.g., a `256x256` or `512x512` patch).
2. **SDEdit / Partial Denoising:** Encode the user's rough painted patch via TAESD, add noise corresponding to ~60–75% strength (retaining the user's rough silhouette and colors while generating fine texture/detail), and run **1–2 consistency steps** conditioned on the target concept embedding (e.g., `"dog"`).
3. **Alpha Blend Back:** Feather the decoded patch back onto the main canvas using the smoothed brush mask.

---

## 4. Sparsification vs. Distillation Summary

| Dimension | Sparsification (Pruning + Fine-Tuning) | Knowledge Distillation |
| :--- | :--- | :--- |
| **Mechanism** | Zeroes out low-magnitude or inactive weights/heads, then fine-tunes to recover accuracy. | Trains a smaller dense architecture to mimic the fine-tuned teacher. |
| **Hardware Speedup** | Unstructured sparsity saves memory but rarely speeds up inference without specialized kernels (e.g., 2:4 semi-structured sparsity). Structured pruning is faster but degrades accuracy more. | Immediate speedup on any hardware (GPUs, Apple Silicon, mobile/edge) because tensors are natively smaller. |
| **Overfitting Risk** | High on small constrained datasets unless recovery training is heavily regularized. | Lower, as soft teacher predictions regularize training across augmented inputs. |
| **Best Use Case** | Retaining the exact base architecture on hardware that accelerates 2:4 sparse matrix multiplication. | Maximum throughput, lowest VRAM footprint, and clean deployment without custom sparse runtimes. |
