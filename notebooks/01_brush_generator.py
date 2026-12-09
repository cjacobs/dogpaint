import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import numpy as np

    from dogpaint.brush import (
        DATA,
        BrushParams,
        build_eval_set,
        eval_records,
        fetch_image,
        instance_mask,
        make_sample,
    )
    return (BrushParams, DATA, Path, build_eval_set, eval_records, fetch_image,
            instance_mask, make_sample, mo, np)


@app.cell
def _(mo):
    mo.md("""
    # Phase 1 — Crude-brush generator

    Tune how a "user brush stroke" is synthesized from a COCO dog mask. The goal is
    strokes that look like what a person would quickly paint: blobby silhouette, a
    few flat colors, no fine detail. Columns: **photo · target · brush · stroke mask**.
    """)
    return


@app.cell
def _(eval_records):
    records = eval_records()
    return (records,)


@app.cell
def _(BrushParams, mo):
    d = BrushParams()
    controls = mo.ui.dictionary({
        "margin": mo.ui.slider(0.0, 0.5, step=0.05, value=d.margin, label="context margin"),
        "dilate": mo.ui.slider(0.0, 0.12, step=0.005, value=d.dilate, label="dilate"),
        "edge_blur": mo.ui.slider(0.0, 0.12, step=0.005, value=d.edge_blur, label="edge blur"),
        "edge_noise": mo.ui.slider(0.0, 1.0, step=0.05, value=d.edge_noise, label="edge noise"),
        "n_colors": mo.ui.slider(1, 8, step=1, value=d.n_colors, label="colors"),
        "color_blur": mo.ui.slider(0.0, 0.25, step=0.01, value=d.color_blur, label="color blur"),
        "background": mo.ui.slider(0.0, 1.0, step=0.05, value=d.background, label="background"),
    })
    start = mo.ui.number(0, 190, step=6, value=0, label="first sample")
    seed = mo.ui.number(0, 1000, value=0, label="noise seed")
    mo.hstack([controls.vstack(), mo.vstack([start, seed])], justify="start", gap=4)
    return controls, seed, start


@app.cell
def _(BrushParams, controls, fetch_image, instance_mask, make_sample, mo, np, records,
      seed, start):
    params = BrushParams(res=256, **controls.value)

    def row(i):
        rec = records[i]
        s = make_sample(fetch_image(rec), instance_mask(rec), params, seed=seed.value + i)
        m = np.repeat(s["mask"][..., None], 3, 2)
        return np.concatenate([s["image"], s["target"], s["brush"], m], 1)

    idx = range(start.value, min(start.value + 6, len(records)))
    mo.hstack([mo.image(row(i), width=512) for i in idx], wrap=True)
    return (params,)


@app.cell
def _(mo):
    build = mo.ui.run_button(label="Write eval set (200 samples) with these params")
    build
    return (build,)


@app.cell
def _(DATA, build, build_eval_set, mo, params):
    mo.stop(not build.value, mo.md("_Eval set not written in this session._"))
    out = build_eval_set(DATA / "eval" / "dog_256", params)
    mo.md(f"Wrote eval set to `{out}`")
    return


if __name__ == "__main__":
    app.run()
