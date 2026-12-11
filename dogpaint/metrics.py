"""Quality metrics for the paint loop (Phase 3).

All metrics take uint8 HxWx3 images and uint8 HxW masks (0/255) and return one row per
sample. ``Scorer`` loads the three models once (CLIP ViT-L/14, Mask R-CNN v2, LPIPS-Alex).

* ``clip_p_dog``   – CLIP zero-shot P("dog") against distractor prompts (on the blend)
* ``clip_sim``     – raw CLIP cosine similarity to "a photo of a dog" (on the blend)
* ``dog_found``    – Mask R-CNN found a dog (score ≥ 0.5)
* ``dog_iou``      – IoU of the detected dog mask with the true silhouette
* ``dog_fill``     – fraction of the brush stroke covered by the detected dog
                     (low = "a small dog drawn inside the blob")
* ``other_objs``   – non-dog objects detected that lie mostly (≥70%) outside the dog and
                     its true silhouette: hallucinated props, not the dog misclassified
* ``leakage``      – mean |change| outside the stroke in the *unblended* output, 0–1
* ``lpips``        – perceptual distance of the blend to the ground-truth cutout
"""

from __future__ import annotations

import numpy as np
import torch

from dogpaint.models import device

DOG_LABEL = 18  # COCO category id in torchvision's detection label space
PROMPTS = [
    "a photo of a dog",
    "a photo of a cat",
    "a photo of another animal",
    "blobs of flat paint on a gray background",
    "an abstract shape",
    "a blurry photo",
]


def _features(out) -> torch.Tensor:
    """transformers 5 returns a model output from get_*_features; older versions a tensor."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class Scorer:
    def __init__(self, det_threshold: float = 0.5):
        import lpips
        from torchvision.models.detection import (
            MaskRCNN_ResNet50_FPN_V2_Weights,
            maskrcnn_resnet50_fpn_v2,
        )
        from transformers import CLIPModel, CLIPProcessor

        dev = device()
        self.thr = det_threshold
        self.det = maskrcnn_resnet50_fpn_v2(
            weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval().to(dev)
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(dev)
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.lpips = lpips.LPIPS(net="alex", verbose=False).eval().to(dev)
        with torch.inference_mode():
            t = self.proc(text=PROMPTS, return_tensors="pt", padding=True).to(dev)
            e = _features(self.clip.get_text_features(**t))
            self.text = e / e.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def _clip(self, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.proc(images=list(imgs), return_tensors="pt").to(device())
        e = _features(self.clip.get_image_features(**x))
        e = e / e.norm(dim=-1, keepdim=True)
        logits = 100 * e @ self.text.T
        return logits.softmax(-1)[:, 0].cpu().numpy(), (e @ self.text[0]).cpu().numpy()

    @torch.inference_mode()
    def _detect(self, imgs: np.ndarray) -> list[dict]:
        x = [torch.from_numpy(i).to(device()).permute(2, 0, 1).float() / 255 for i in imgs]
        out = []
        for d in self.det(x):
            keep = d["scores"] >= self.thr
            labels, masks = d["labels"][keep], d["masks"][keep, 0] > 0.5
            dog = masks[labels == DOG_LABEL].any(0) if (labels == DOG_LABEL).any() else None
            out.append({"dog": None if dog is None else dog.cpu().numpy(),
                        "others": masks[labels != DOG_LABEL].cpu().numpy()})
        return out

    @torch.inference_mode()
    def _lpips(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ta = torch.from_numpy(a).to(device()).permute(0, 3, 1, 2).float() / 127.5 - 1
        tb = torch.from_numpy(b).to(device()).permute(0, 3, 1, 2).float() / 127.5 - 1
        return self.lpips(ta, tb).flatten().cpu().numpy()

    def score(
        self,
        blended: np.ndarray,       # B,H,W,3 what the user sees
        stroke: np.ndarray,        # B,H,W brush mask
        gt_mask: np.ndarray,       # B,H,W true silhouette
        target: np.ndarray,        # B,H,W,3 ground-truth cutout
        raw: np.ndarray | None = None,  # B,H,W,3 unblended output (for leakage)
        background: float = 0.5,
    ) -> list[dict]:
        p_dog, sim = self._clip(blended)
        dets = self._detect(blended)
        lp = self._lpips(blended, target)
        rows = []
        for i, d in enumerate(dets):
            s, g = stroke[i] > 127, gt_mask[i] > 127
            dog = d["dog"]
            if dog is None:
                iou = fill = 0.0
            else:
                iou = float((dog & g).sum() / max(1, (dog | g).sum()))
                fill = float((dog & s).sum() / max(1, s.sum()))
            # A non-dog detection that mostly overlaps the dog is a misclassification of
            # the dog itself ("sheep"); only objects mostly *outside* it are props.
            subject = g if dog is None else (g | dog)
            props = sum(1 for m in d["others"]
                        if (m & subject).sum() < 0.3 * max(1, m.sum()))
            leak = np.nan
            if raw is not None and (~s).any():
                leak = float(np.abs(raw[i][~s] / 255.0 - background).mean())
            rows.append({"clip_p_dog": float(p_dog[i]), "clip_sim": float(sim[i]),
                         "dog_found": dog is not None, "dog_iou": iou, "dog_fill": fill,
                         "other_objs": props, "leakage": leak, "lpips": float(lp[i])})
        return rows
