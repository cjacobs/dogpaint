"""Semantic palette: brush colors that stand for concepts (Track A).

A *painted map* is an RGB image where each pixel is either the canvas background or one
palette concept's display color. ``to_labels`` turns it into an integer label map;
the mechanisms in the r-notebooks turn labels into masks, prompts or control images.

The display colors are naturalistic (sky is blue, grass green) because mechanism A
(SDEdit) starts from the painted pixels themselves. Mechanism B (segmentation
ControlNet) re-renders the labels in ADE20K's class colors via ``to_ade``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BACKGROUND = (128, 128, 128)  # unpainted canvas
UNPAINTED = -1

_ADE = json.loads((Path(__file__).parent / "ade20k_palette.json").read_text())
# The ControlNet card's palette has black (background) first, then the 150 ADE classes.
ADE_LABELS: list[str] = _ADE["labels"]
ADE_COLORS = np.array(_ADE["palette"][1:], dtype=np.uint8)


@dataclass(frozen=True)
class Concept:
    key: str
    color: tuple[int, int, int]   # display / painting color
    prompt: str                   # phrase used in prompts
    ade: str | None = None        # closest ADE20K class, for the segmentation ControlNet
    thing: bool = False           # countable object (dog) vs. "stuff" (grass, sky)
    plural: str | None = None     # for things painted as several separate blobs

    @property
    def ade_color(self) -> tuple[int, int, int] | None:
        if self.ade is None:
            return None
        return tuple(int(c) for c in ADE_COLORS[ADE_LABELS.index(self.ade)])


PALETTE: list[Concept] = [
    Concept("sky", (110, 170, 235), "blue sky", "sky"),
    Concept("cloud", (245, 245, 245), "white clouds", None),       # no ADE class
    Concept("mountain", (120, 105, 95), "mountains", "mountain"),
    Concept("tree", (35, 95, 40), "trees", "tree"),
    Concept("grass", (95, 175, 60), "green grass", "grass"),
    Concept("sea", (30, 90, 170), "the sea", "sea"),
    Concept("sand", (225, 200, 140), "sandy beach", "sand"),
    Concept("dog", (140, 85, 40), "a dog", "animal", thing=True, plural="dogs"),
    Concept("cat", (235, 140, 40), "a cat", "animal", thing=True, plural="cats"),  # ADE: as dog
]
BY_KEY = {c.key: c for c in PALETTE}


# --------------------------------------------------------------------------- labels


def to_labels(painted: np.ndarray, palette: list[Concept] = PALETTE, clean: int = 5
              ) -> np.ndarray:
    """RGB painted map -> int16 labels (index into ``palette``, or ``UNPAINTED``).

    Each pixel takes the nearest of the palette colors and the background color, so
    anti-aliased stroke edges snap to a neighbor. A median filter of size ``clean`` removes
    the thin seams that blends of two colors would otherwise leave.
    """
    colors = np.array([BACKGROUND] + [c.color for c in palette], dtype=np.int32)
    d = ((painted[..., None, :3].astype(np.int32) - colors[None, None]) ** 2).sum(-1)
    lab = d.argmin(-1).astype(np.uint8)
    if clean > 1:
        lab = cv2.medianBlur(lab, clean)
    return lab.astype(np.int16) - 1


def from_labels(labels: np.ndarray, palette: list[Concept] = PALETTE) -> np.ndarray:
    """Labels -> RGB painted map in display colors."""
    colors = np.array([BACKGROUND] + [c.color for c in palette], dtype=np.uint8)
    return colors[labels + 1]


def masks(labels: np.ndarray, palette: list[Concept] = PALETTE) -> dict[str, np.ndarray]:
    """Concept key -> boolean mask, for concepts present in ``labels``."""
    return {c.key: labels == i for i, c in enumerate(palette) if (labels == i).any()}


def present(labels: np.ndarray, palette: list[Concept] = PALETTE) -> list[Concept]:
    """Concepts present, things first, then by area (largest first)."""
    areas = {i: int((labels == i).sum()) for i in range(len(palette))}
    found = [palette[i] for i, a in areas.items() if a > 0]
    return sorted(found, key=lambda c: (not c.thing, -areas[palette.index(c)]))


_NUMBERS = {2: "two", 3: "three", 4: "four", 5: "five"}


def count_blobs(labels: np.ndarray, index: int, min_frac: float = 0.002) -> int:
    """Separate painted blobs of one concept, ignoring specks below ``min_frac`` of the image."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((labels == index).astype(np.uint8))
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_frac * labels.size).sum())


def _thing_phrase(c: Concept, n: int) -> str:
    if n <= 1 or c.plural is None:
        return c.prompt
    return f"{_NUMBERS.get(n, 'several')} {c.plural}"


def compose_prompt(labels: np.ndarray, palette: list[Concept] = PALETTE,
                   template: str = "a photo of {things}{stuff}") -> str:
    """One prompt naming every painted concept, e.g. 'a photo of two dogs, green grass, blue sky'.

    Things come first (counted by separate blobs), then stuff, largest area first.
    """
    cs = present(labels, palette)
    things = [_thing_phrase(c, count_blobs(labels, palette.index(c))) for c in cs if c.thing]
    stuff = [c.prompt for c in cs if not c.thing]
    t = " and ".join(things)
    s = ", ".join(stuff)
    if t and s:
        s = ", " + s
    return template.format(things=t, stuff=s).strip()


def to_ade(labels: np.ndarray, palette: list[Concept] = PALETTE, things: str = "class"
           ) -> tuple[np.ndarray, list[str]]:
    """Labels -> ADE20K-colored control image. Unpainted and concepts without an ADE class
    become black (no class). Returns the image and the keys that had no ADE class.

    ``things`` says what countable objects become in the map:
    ``"class"`` their ADE class (dog -> animal), ``"hole"`` black (no class, left to another
    mechanism), ``"fill"`` the nearest surrounding stuff (as if the object weren't there).
    """
    if things != "class":
        thing_idx = [i for i, c in enumerate(palette) if c.thing]
        is_thing = np.isin(labels, thing_idx)
        if things == "fill" and is_thing.any() and (~is_thing).any():
            from scipy.ndimage import distance_transform_edt

            _, (iy, ix) = distance_transform_edt(is_thing, return_indices=True)
            labels = labels[iy, ix]
        else:
            labels = np.where(is_thing, UNPAINTED, labels)
    out = np.zeros((*labels.shape, 3), np.uint8)
    dropped = []
    for i, c in enumerate(palette):
        m = labels == i
        if not m.any():
            continue
        if c.ade_color is None:
            dropped.append(c.key)
        else:
            out[m] = c.ade_color
    return out, dropped


# --------------------------------------------------------------------------- test paintings


def _canvas(size: int) -> np.ndarray:
    return np.full((size, size, 3), BACKGROUND, np.uint8)


def _fill(img, key, *, rect=None, ellipse=None, poly=None, mask=None):
    color = BY_KEY[key].color
    if rect is not None:
        x0, y0, x1, y1 = rect
        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
    if ellipse is not None:
        (cx, cy), (ax, ay) = ellipse
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, color, -1)
    if poly is not None:
        cv2.fillPoly(img, [np.array(poly, np.int32)], color)
    if mask is not None:
        img[mask] = color
    return img


def _dog_silhouette(size: int, box: tuple[int, int, int, int]) -> np.ndarray | None:
    """A real dog silhouette (from the Phase 1 eval set) scaled into ``box``, if available."""
    from dogpaint.brush import DATA

    p = DATA / "eval" / "dog_256" / "0000_gt_mask.png"  # side-on running dog, tail up
    if not p.exists():
        return None
    from PIL import Image

    m = np.asarray(Image.open(p)) > 127
    ys, xs = np.nonzero(m)
    m = m[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.uint8)
    x0, y0, x1, y1 = box
    m = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
    out = np.zeros((size, size), bool)
    out[y0:y1, x0:x1] = m
    return out


def test_paintings(size: int = 512) -> dict[str, np.ndarray]:
    """Fixed layouts so results are comparable across mechanisms (see EXPERIMENTS.md)."""
    s = size / 512

    def S(*v):
        return tuple(round(x * s) for x in v)

    out = {}

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 230))
    _fill(img, "grass", rect=S(0, 230, 511, 511))
    _fill(img, "dog", ellipse=(S(256, 330), S(110, 70)))
    out["dog_field_blob"] = img

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 230))
    _fill(img, "grass", rect=S(0, 230, 511, 511))
    sil = _dog_silhouette(size, S(140, 210, 380, 440))
    if sil is not None:
        _fill(img, "dog", mask=sil)
        out["dog_field_silhouette"] = img

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 220))
    _fill(img, "grass", rect=S(0, 220, 511, 511))
    _fill(img, "dog", ellipse=(S(150, 340), S(85, 60)))
    _fill(img, "dog", ellipse=(S(370, 360), S(85, 60)))
    out["two_dogs"] = img

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 220))
    _fill(img, "grass", rect=S(0, 220, 511, 511))
    _fill(img, "dog", ellipse=(S(150, 350), S(90, 65)))
    _fill(img, "cat", ellipse=(S(375, 360), S(70, 55)))
    out["dog_and_cat"] = img

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 200))
    _fill(img, "sea", rect=S(0, 200, 511, 320))
    _fill(img, "sand", rect=S(0, 320, 511, 511))
    _fill(img, "dog", ellipse=(S(300, 410), S(80, 50)))
    out["beach"] = img

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 511))
    _fill(img, "cloud", ellipse=(S(130, 90), S(90, 35)))
    _fill(img, "cloud", ellipse=(S(380, 140), S(110, 40)))
    _fill(img, "mountain", poly=[S(0, 360), S(120, 230), S(220, 320), S(340, 200),
                                 S(511, 340), S(511, 400), S(0, 400)])
    _fill(img, "grass", rect=S(0, 400, 511, 511))
    out["clouds_mountains"] = img

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 170))
    _fill(img, "grass", rect=S(0, 170, 511, 511))
    _fill(img, "dog", ellipse=(S(330, 360), S(28, 18)))
    out["tiny_dog"] = img

    img = _canvas(size)
    _fill(img, "sky", rect=S(0, 0, 511, 300))
    _fill(img, "tree", ellipse=(S(90, 200), S(90, 130)))
    _fill(img, "tree", ellipse=(S(430, 190), S(100, 140)))
    _fill(img, "grass", rect=S(0, 300, 511, 511))
    _fill(img, "dog", ellipse=(S(260, 390), S(90, 55)))
    out["trees_dog"] = img

    img = _canvas(size)
    _fill(img, "dog", ellipse=(S(256, 270), S(150, 100)))
    out["dog_unpainted_bg"] = img

    return out
