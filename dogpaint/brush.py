"""Synthetic crude-brush generator (Phase 1).

Turns a COCO instance (image + mask) into a training/eval sample:

* ``target``  – the object cut out and composited onto a neutral background
* ``brush``   – what a user might paint: a blobby, few-color silhouette on that background
* ``mask``    – the brush-stroke mask (dilated, ragged version of the true mask)
* ``gt_mask`` – the true object mask, for silhouette-adherence metrics

Everything is a square crop around the object, resized to ``res``. Tune the parameters
interactively in ``notebooks/01_brush_generator.py``.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"
COCO = DATA / "coco"


# --------------------------------------------------------------------------- COCO subset


def load_instances(
    category: str = "dog",
    split: str = "val2017",
    *,
    min_area_frac: float = 0.05,
    max_per_image: int = 1,
    exclude_truncated: bool = True,
) -> list[dict]:
    """Non-crowd instances of ``category`` covering at least ``min_area_frac`` of the image.

    Returns plain dicts (image info + annotation) sorted by annotation id, so the selection
    is deterministic. ``exclude_truncated`` drops objects whose bbox touches the image
    border, since a cut-off silhouette is a poor brush target.
    """
    from pycocotools.coco import COCO as CocoApi

    coco = CocoApi(str(COCO / "annotations" / f"instances_{split}.json"))
    cat_ids = coco.getCatIds(catNms=[category])
    out: list[dict] = []
    for img_id in sorted(coco.getImgIds(catIds=cat_ids)):
        img = coco.loadImgs(img_id)[0]
        anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id, catIds=cat_ids, iscrowd=False))
        W, H = img["width"], img["height"]
        anns = [a for a in anns if a["area"] >= min_area_frac * W * H]
        if exclude_truncated:
            anns = [a for a in anns if not _touches_border(a["bbox"], W, H)]
        anns.sort(key=lambda a: -a["area"])
        for a in anns[:max_per_image]:
            out.append({"image": img, "ann": a, "split": split})
    out.sort(key=lambda r: r["ann"]["id"])
    return out


def _touches_border(bbox, w: int, h: int, tol: float = 2) -> bool:
    x, y, bw, bh = bbox
    return x <= tol or y <= tol or x + bw >= w - tol or y + bh >= h - tol


def eval_records(n: int = 200, category: str = "dog") -> list[dict]:
    """The fixed eval set: all qualifying val2017 instances, topped up from the *end* of the
    train2017 list. Training code must exclude ``train_holdout_ids()``.
    """
    val = load_instances(category, "val2017")
    if len(val) >= n:
        return val[:n]
    train = load_instances(category, "train2017")
    return val + train[-(n - len(val)):]


def train_holdout_ids(n: int = 200, category: str = "dog") -> set[int]:
    """Annotation ids of train2017 instances reserved for evaluation."""
    return {r["ann"]["id"] for r in eval_records(n, category) if r["split"] == "train2017"}


def fetch_image(record: dict) -> Image.Image:
    """Load an image from the local cache, downloading it from cocodataset.org if missing."""
    img = record["image"]
    path = COCO / record["split"] / img["file_name"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(img["coco_url"], path)
    return Image.open(path).convert("RGB")


def instance_mask(record: dict) -> np.ndarray:
    """Binary (H, W) uint8 mask for the record's annotation."""
    from pycocotools import mask as mask_utils

    img, ann = record["image"], record["ann"]
    h, w = img["height"], img["width"]
    seg = ann["segmentation"]
    rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w)) if isinstance(seg, list) else seg
    return mask_utils.decode(rle).astype(np.uint8)


# --------------------------------------------------------------------------- brush synthesis


@dataclass
class BrushParams:
    res: int = 256
    margin: float = 0.15          # context margin around the object bbox (fraction of bbox)
    background: float = 0.5       # neutral gray level for the canvas
    dilate: float = 0.04          # mask dilation radius (fraction of crop size)
    edge_blur: float = 0.04       # blur before re-thresholding, rounds off detail
    edge_noise: float = 0.25      # random raggedness of the stroke edge (0 = smooth)
    n_colors: int = 3             # palette size of the painted blob
    color_blur: float = 0.08      # how much colors bleed into blobs (fraction of crop size)

    def as_dict(self) -> dict:
        return asdict(self)


def _odd(x: float) -> int:
    k = max(1, round(x))
    return k if k % 2 else k + 1


def square_crop(image: np.ndarray, mask: np.ndarray, margin: float, res: int):
    """Square crop around the mask's bbox (+margin), padded with edge pixels, resized."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * (1 + 2 * margin))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    top, left = cy - side // 2, cx - side // 2

    pad = side  # generous padding so the crop never leaves the array
    img_p = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    msk_p = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    sl = np.s_[top + pad: top + pad + side, left + pad: left + pad + side]
    img_c = cv2.resize(img_p[sl], (res, res), interpolation=cv2.INTER_AREA)
    msk_c = cv2.resize(msk_p[sl], (res, res), interpolation=cv2.INTER_NEAREST)
    return img_c, msk_c


def crude_mask(mask: np.ndarray, p: BrushParams, rng: np.random.Generator) -> np.ndarray:
    """Dilated, rounded, ragged version of ``mask`` — what a quick brush stroke covers."""
    res = mask.shape[0]
    r = max(1, int(p.dilate * res))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m = cv2.dilate(mask, kernel).astype(np.float32)

    if p.edge_noise > 0:  # low-frequency noise makes the edge wobble like a hand stroke
        noise = rng.standard_normal((res // 16 + 1, res // 16 + 1)).astype(np.float32)
        noise = cv2.resize(noise, (res, res), interpolation=cv2.INTER_CUBIC)
        m = m + p.edge_noise * noise * 0.5

    k = _odd(p.edge_blur * res)
    m = cv2.GaussianBlur(m, (k, k), 0)
    return (m > 0.5).astype(np.uint8)


def paint_colors(image: np.ndarray, obj_mask: np.ndarray, p: BrushParams) -> np.ndarray:
    """Few-color, blurred version of the object: the colors a user would roughly paint."""
    pix = image[obj_mask > 0].reshape(-1, 3).astype(np.float32)
    if len(pix) < p.n_colors:
        return np.full_like(image, image[obj_mask > 0].mean(0) if len(pix) else 128)

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(pix, p.n_colors, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    quant = np.zeros_like(image, dtype=np.float32)
    quant[obj_mask > 0] = centers[labels.ravel()]

    # Normalized blur: smear colors into blobs without darkening toward the outside.
    k = _odd(p.color_blur * image.shape[0])
    w = cv2.GaussianBlur(obj_mask.astype(np.float32), (k, k), 0)[..., None]
    c = cv2.GaussianBlur(quant, (k, k), 0)
    blob = c / np.maximum(w, 1e-3)

    # Snap back to the palette so the result stays flat-colored, like paint.
    d = ((blob[..., None, :] - centers[None, None]) ** 2).sum(-1)
    return centers[d.argmin(-1)].astype(np.uint8)


def make_sample(
    image: Image.Image | np.ndarray,
    mask: np.ndarray,
    p: BrushParams | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build one (target, brush, mask, gt_mask) sample. Arrays are uint8, HxWx3 or HxW."""
    p = p or BrushParams()
    rng = np.random.default_rng(seed)
    img, gt = square_crop(np.asarray(image), mask, p.margin, p.res)

    bg = np.full_like(img, int(p.background * 255))
    target = np.where(gt[..., None] > 0, img, bg)

    stroke = crude_mask(gt, p, rng)
    colors = paint_colors(img, gt, p)
    # Pixels inside the stroke but outside the object take the nearest object color.
    if gt.any():
        _, idx = cv2.distanceTransformWithLabels(
            (1 - gt).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(gt == 0)
        src = np.argwhere(gt > 0)
        lut = np.zeros(idx.max() + 1, dtype=np.int64)
        # distanceTransformWithLabels labels each zero pixel of its input (= object pixels).
        lut[idx[gt > 0]] = np.arange(len(src))
        nearest = src[lut[idx[ys, xs]]]
        colors[ys, xs] = colors[nearest[:, 0], nearest[:, 1]]
    brush = np.where(stroke[..., None] > 0, colors, bg)

    return {"target": target, "brush": brush, "mask": stroke * 255, "gt_mask": gt * 255,
            "image": img}


# --------------------------------------------------------------------------- eval set


def build_eval_set(
    out_dir: Path,
    p: BrushParams,
    n: int = 200,
    category: str = "dog",
) -> Path:
    """Write ``n`` deterministic samples as PNGs plus ``index.json`` (with ``p``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = eval_records(n, category)
    rows = []
    for i, rec in enumerate(records):
        s = make_sample(fetch_image(rec), instance_mask(rec), p, seed=i)
        stem = f"{i:04d}"
        for k, arr in s.items():
            Image.fromarray(arr).save(out_dir / f"{stem}_{k}.png")
        rows.append({"idx": i, "stem": stem, "split": rec["split"],
                     "image_id": rec["image"]["id"], "ann_id": rec["ann"]["id"]})
    (out_dir / "index.json").write_text(
        json.dumps({"params": p.as_dict(), "category": category,
                    "samples": rows}, indent=1))
    return out_dir


def load_eval_set(out_dir: Path) -> tuple[BrushParams, list[dict[str, np.ndarray]]]:
    meta = json.loads((out_dir / "index.json").read_text())
    samples = []
    for row in meta["samples"]:
        s = {k: np.asarray(Image.open(out_dir / f"{row['stem']}_{k}.png"))
             for k in ("target", "brush", "mask", "gt_mask", "image")}
        samples.append({**row, **s})
    return BrushParams(**meta["params"]), samples
