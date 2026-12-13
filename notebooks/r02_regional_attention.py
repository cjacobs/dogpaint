import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json

    import marimo as mo
    import numpy as np
    from PIL import Image

    from dogpaint import regional, sd15
    from dogpaint.canvas import SemanticCanvas, from_data_url, png_data_url
    from dogpaint.r01 import OUT as R01
    from dogpaint.r02 import CONFIGS, pww_controlnet
    from dogpaint.r02 import OUT as R02
    from dogpaint.semantic import PALETTE, compose_prompt, present, test_paintings, to_labels

    return (
        CONFIGS,
        Image,
        PALETTE,
        R01,
        R02,
        SemanticCanvas,
        compose_prompt,
        from_data_url,
        json,
        mo,
        np,
        png_data_url,
        present,
        pww_controlnet,
        regional,
        sd15,
        test_paintings,
        to_labels,
    )


@app.cell
def _(mo):
    mo.md("""
    # r02: Regional attention (mechanism C)

    **Question:** r01 showed that layout-from-pixels (SDEdit) and layout-from-classes
    (segmentation ControlNet) both struggle with *objects*. Can we steer *where each concept's
    text acts* instead, keeping every region tied to its own words?

    Two variants, both training-free on plain SD 1.5:

    * **Paint-with-words (`C_pww_w*`)**: one shared scene prompt (*"a photo of a dog and a cat,
      green grass, blue sky"*). In each cross-attention layer, pixels inside a region get a
      boost on the attention logits of that region's *words* ("dog"), and pixels outside get a
      penalty. The boost is `w · log(1+σ) · max(logits)` (eDiff-I), so it is strongest
      early, when the layout forms, and fades as the noise drops.
    * **Separate prompts (`C_sep`)**: each region attends only to its own prompt
      (*"a photo of a dog"*) for the first half of the steps; unpainted pixels see the scene
      prompt.

    * **Paint-with-words + ControlNet (`CB_*`)**: paint-with-words places the objects, and the
      segmentation ControlNet (scale 0.5/0.8) lays out the background. In the ControlNet map,
      objects are either their ADE class (`class`), a no-class hole (`hole`), or painted over
      with the surrounding background (`fill`, so the ControlNet doesn't dictate their shape).

    Baseline columns come from r01: the same prompt and seeds with no layout (`prompt`),
    SDEdit (`A_s075`) and segmentation ControlNet (`B_c050`).
    """)
    return


@app.cell
def _(CONFIGS, R02, json, mo):
    _idx = json.loads((R02.parent / "r01" / "index.json").read_text())
    names = list(_idx["paintings"])
    prompts = {k: v["prompt"] for k, v in _idx["paintings"].items()}
    baseline = ["r01/prompt", "r01/A_s075", "r01/B_c050", "r01/B_c100"]
    pick_paintings = mo.ui.multiselect(names, value=names[:4], label="paintings")
    pick_configs = mo.ui.multiselect(baseline + [f"r02/{c}" for c in CONFIGS],
                                     value=["r01/prompt", "r01/B_c050", "r02/C_pww_w04",
                                            "r02/CB_fill_c05", "r02/CB_class_c05"],
                                     label="configs")
    pick_seed = mo.ui.dropdown(["0", "1"], value="0", label="seed")
    mo.hstack([pick_paintings, pick_configs, pick_seed], justify="start", gap=2, wrap=True)
    return pick_configs, pick_paintings, pick_seed, prompts


@app.cell
def _(Image, R01, R02, mo, np, pick_configs, pick_paintings, pick_seed, prompts):
    def _tile(p):
        return np.asarray(Image.open(p).convert("RGB").resize((256, 256))) if p.exists() \
            else np.full((256, 256, 3), 230, np.uint8)

    def _path(name, cfg):
        exp, c = cfg.split("/")
        return (R01 if exp == "r01" else R02) / name / f"{c}_s{pick_seed.value}.jpg"

    _rows = [
        mo.vstack([
            mo.md(f"**{_n}** · *{prompts[_n]}*"),
            mo.image(np.concatenate([_tile(R01 / _n / "painted.png")]
                                    + [_tile(_path(_n, c)) for c in pick_configs.value], 1)),
        ])
        for _n in pick_paintings.value
    ]
    mo.vstack([mo.md("Columns: painted · " + " · ".join(pick_configs.value)), *_rows])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Control: plain text-to-image

    A standard SD 1.5 generation from a prompt alone, with no painting and no regional tricks.
    Use it to see what the model does with a prompt by itself, at the same seed, steps and
    guidance as a painted run.
    """)
    return


@app.cell
def _(mo):
    t2i_prompt = mo.ui.text_area(value="a photo of a dog and a cat, green grass, blue sky",
                                 label="prompt", full_width=True, rows=2)
    t2i_negative = mo.ui.text(value="low quality, blurry, deformed, distorted, watermark, text",
                              label="negative prompt", full_width=True)
    t2i_steps = mo.ui.slider(10, 50, step=5, value=25, label="steps")
    t2i_guidance = mo.ui.slider(1.0, 12.0, step=0.5, value=7.5, label="guidance")
    t2i_seed = mo.ui.number(0, 10_000, value=0, label="seed")
    t2i_go = mo.ui.run_button(label="Generate (≈13 s)")
    mo.vstack([t2i_prompt, t2i_negative,
               mo.hstack([t2i_steps, t2i_guidance, t2i_seed, t2i_go], justify="start", gap=2)])
    return t2i_go, t2i_guidance, t2i_negative, t2i_prompt, t2i_seed, t2i_steps


@app.cell
def _(mo, sd15, t2i_go, t2i_guidance, t2i_negative, t2i_prompt, t2i_seed, t2i_steps):
    mo.stop(not t2i_go.value, mo.md("_Enter a prompt, then Generate._"))
    with mo.status.spinner("generating…"):
        _img = sd15.txt2img(t2i_prompt.value, negative=t2i_negative.value,
                            seed=int(t2i_seed.value), steps=t2i_steps.value,
                            guidance=t2i_guidance.value)
    mo.image(_img, width=512)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Paint your own

    Pick a concept and paint (**Fill all** floods the canvas, handy for a background), or load
    a test painting and edit it. The prompt is rebuilt from the painting; for paint-with-words
    each concept's words must appear in it.
    """)
    return


@app.cell
def _(PALETTE, SemanticCanvas, mo, test_paintings):
    tests = test_paintings()
    canvas = mo.ui.anywidget(SemanticCanvas.from_palette(PALETTE))
    load_pick = mo.ui.dropdown(list(tests), value="dog_and_cat", label="test painting")
    load_btn = mo.ui.run_button(label="Load into canvas")
    return canvas, load_btn, load_pick, tests


@app.cell
def _(canvas, load_btn, load_pick, png_data_url, tests):
    if load_btn.value:
        canvas.widget.init_png = png_data_url(tests[load_pick.value])
    return


@app.cell
def _(mo):
    variant = mo.ui.radio(["paint-with-words + ControlNet", "paint-with-words",
                           "separate prompts"], value="paint-with-words + ControlNet",
                          label="variant")
    things = mo.ui.radio(["fill", "class", "hole"], value="fill",
                         label="objects in ControlNet map (fill = natural shape, "
                               "class/hole = follow painted shape)")
    cscale = mo.ui.slider(0.0, 1.5, step=0.1, value=0.5, label="ControlNet scale")
    w = mo.ui.slider(0.0, 1.0, step=0.05, value=0.4, label="PwW weight w")
    stop = mo.ui.slider(0.1, 1.0, step=0.1, value=1.0,
                        label="stop (fraction of steps with regional bias)")
    steps = mo.ui.slider(10, 50, step=5, value=25, label="steps")
    guidance = mo.ui.slider(1.0, 12.0, step=0.5, value=7.5, label="guidance")
    seed = mo.ui.number(0, 10_000, value=0, label="seed")
    go = mo.ui.run_button(label="Generate (≈15 s)")
    return cscale, go, guidance, seed, steps, stop, things, variant, w


@app.cell
def _(canvas, compose_prompt, from_data_url, mo, present, to_labels):
    painted = from_data_url(canvas.value.get("png", ""))
    labels = to_labels(painted) if painted is not None else None
    auto_prompt = compose_prompt(labels) if labels is not None and present(labels) else ""
    prompt = mo.ui.text_area(value=auto_prompt, label="scene prompt", full_width=True, rows=2)
    return labels, painted, prompt


@app.cell
def _(
    canvas,
    cscale,
    go,
    guidance,
    load_btn,
    load_pick,
    mo,
    prompt,
    seed,
    steps,
    stop,
    things,
    variant,
    w,
):
    mo.hstack([
        mo.vstack([mo.hstack([load_pick, load_btn], justify="start"), canvas]),
        mo.vstack([variant, w, things, cscale, stop, steps, guidance, seed, prompt, go]),
    ], justify="start", gap=3, widths=[1, 1])
    return


@app.cell
def _(
    cscale,
    go,
    guidance,
    labels,
    mo,
    np,
    painted,
    prompt,
    pww_controlnet,
    regional,
    seed,
    steps,
    stop,
    things,
    variant,
    w,
):
    mo.stop(not go.value or labels is None, mo.md("_Paint or load a painting, then Generate._"))
    _kw = {"seed": int(seed.value), "steps": steps.value, "guidance": guidance.value,
           "stop": stop.value}
    with mo.status.spinner("generating…"):
        if variant.value == "paint-with-words + ControlNet":
            _img = pww_controlnet(labels, things=things.value, scale=cscale.value, w=w.value,
                                  prompt=prompt.value, **_kw)
            _note = f"region words: {regional.generate_tokens.last_token_sets}"
        elif variant.value == "paint-with-words":
            _img = regional.generate_tokens(labels, w=w.value, prompt=prompt.value, **_kw)
            _note = f"region words: {regional.generate_tokens.last_token_sets}"
        else:
            _img = regional.generate(labels, global_prompt=prompt.value, **_kw)
            _note = "each region attends only to its own prompt"
    mo.vstack([mo.image(np.concatenate([painted, _img], 1)), mo.md(_note)])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Observations

    Findings go in the research log in `EXPERIMENTS.md` (Track A).
    """)
    return


if __name__ == "__main__":
    app.run()
