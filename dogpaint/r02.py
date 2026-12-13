"""r02 batch grid: mechanism C (regional attention), alone and combined with B, on the test
paintings.

Same paintings, prompts and seeds as r01, so r01's prompt-only / A / B images are the baseline.
Writes ``data/r02/<painting>/<config>_s<seed>.jpg``. Run: ``uv run python -m dogpaint.r02``.
"""

from __future__ import annotations

import time

from PIL import Image

from dogpaint import regional
from dogpaint.brush import DATA
from dogpaint.semantic import test_paintings, to_ade, to_labels

OUT = DATA / "r02"
SEEDS = (0, 1)



def pww_controlnet(labels, *, things: str, scale: float, w: float = 0.4, **kw):
    """C + B: paint-with-words for identity/placement, seg ControlNet for layout. ``things``
    is how objects appear in the ControlNet map (see ``semantic.to_ade``)."""
    ade, _ = to_ade(labels, things=things)
    return regional.generate_tokens(labels, w=w, control=ade, control_scale=scale, **kw)


# name -> (function, kwargs)
CONFIGS = {
    "C_pww_w02": (regional.generate_tokens, {"w": 0.2}),
    "C_pww_w04": (regional.generate_tokens, {"w": 0.4}),
    "C_pww_w06": (regional.generate_tokens, {"w": 0.6}),
    "C_sep_stop05": (regional.generate, {"exclusive": True, "stop": 0.5}),
    "CB_fill_c05": (pww_controlnet, {"things": "fill", "scale": 0.5}),
    "CB_fill_c08": (pww_controlnet, {"things": "fill", "scale": 0.8}),
    "CB_class_c05": (pww_controlnet, {"things": "class", "scale": 0.5}),
    "CB_hole_c05": (pww_controlnet, {"things": "hole", "scale": 0.5}),
}


def run(paintings: dict | None = None, configs=CONFIGS, seeds=SEEDS) -> None:
    paintings = paintings or test_paintings()
    for name, painted in paintings.items():
        labels = to_labels(painted)
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        for cfg, (fn, kw) in configs.items():
            for seed in seeds:
                path = d / f"{cfg}_s{seed}.jpg"
                if path.exists():
                    continue
                t0 = time.perf_counter()
                Image.fromarray(fn(labels, seed=seed, **kw)).save(path, quality=92)
                print(f"{name} {cfg} s{seed}: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    run()
