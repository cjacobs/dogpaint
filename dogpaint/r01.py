"""r01 batch grid: mechanisms A (SDEdit) and B (segmentation ControlNet) on the test paintings.

Writes images to ``data/r01/<painting>/<config>_s<seed>.jpg`` and an index to
``data/r01/index.json``. Run: ``uv run python -m dogpaint.r01``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

from PIL import Image

from dogpaint import sd15
from dogpaint.brush import DATA
from dogpaint.semantic import compose_prompt, test_paintings, to_ade, to_labels

OUT = DATA / "r01"
SEEDS = (0, 1)


@dataclass(frozen=True)
class Config:
    name: str       # e.g. "A_s075"
    mechanism: str  # "prompt" | "A" | "B"
    param: float    # SDEdit strength or ControlNet scale (0 for prompt-only)


CONFIGS = [
    Config("prompt", "prompt", 0.0),
    Config("A_s060", "A", 0.60),
    Config("A_s075", "A", 0.75),
    Config("A_s090", "A", 0.90),
    Config("B_c050", "B", 0.50),
    Config("B_c100", "B", 1.00),
]


def generate(cfg: Config, painted, labels, prompt: str, seed: int):
    if cfg.mechanism == "prompt":
        return sd15.txt2img(prompt, seed=seed)
    if cfg.mechanism == "A":
        return sd15.sdedit(painted, prompt, strength=cfg.param, seed=seed)
    ade, _ = to_ade(labels)
    return sd15.seg_controlnet(ade, prompt, scale=cfg.param, seed=seed)


def run(paintings: dict | None = None, configs=CONFIGS, seeds=SEEDS) -> dict:
    paintings = paintings or test_paintings()
    index = {"configs": [asdict(c) for c in configs], "seeds": list(seeds), "paintings": {}}
    for name, painted in paintings.items():
        labels = to_labels(painted)
        prompt = compose_prompt(labels)
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(painted).save(d / "painted.png")
        Image.fromarray(to_ade(labels)[0]).save(d / "ade.png")
        index["paintings"][name] = {"prompt": prompt, "dropped_from_ade": to_ade(labels)[1]}
        for cfg in configs:
            for seed in seeds:
                path = d / f"{cfg.name}_s{seed}.jpg"
                if path.exists():
                    continue
                t0 = time.perf_counter()
                img = generate(cfg, painted, labels, prompt, seed)
                Image.fromarray(img).save(path, quality=92)
                print(f"{name} {cfg.name} s{seed}: {time.perf_counter() - t0:.1f}s", flush=True)
        (OUT / "index.json").write_text(json.dumps(index, indent=1))
    return index


if __name__ == "__main__":
    run()
