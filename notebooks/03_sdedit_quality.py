import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import functools

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    from dogpaint.brush import DATA, load_eval_set
    from dogpaint.canvas import PaintCanvas, to_arrays
    from dogpaint.latency import RESULTS
    from dogpaint.models import free_memory, load_autoencoder, load_backbone
    from dogpaint.paint import blend, sdedit
    from dogpaint.phase3 import OUT, config_name, summarize

    return (
        DATA,
        OUT,
        PaintCanvas,
        RESULTS,
        alt,
        blend,
        config_name,
        free_memory,
        functools,
        load_autoencoder,
        load_backbone,
        load_eval_set,
        mo,
        np,
        pl,
        sdedit,
        summarize,
        to_arrays,
    )


@app.cell
def _(mo):
    mo.md("""
    # Phase 3: Zero-training quality of the paint loop

    Every eval sample's crude brush is encoded, noised to a **strength**, denoised in
    1–2 steps toward "a photo of a dog", decoded, and feathered back under the brush
    mask. No training. The question is how close off-the-shelf weights get, and *how*
    they fail.

    Two calibration rows bound every metric: **`__brush__`** (the raw paint, no model)
    and **`__target__`** (the real dog cutout). Run the sweep with
    `uv run python -m dogpaint.phase3`.
    """)


@app.cell
def _(RESULTS, pl, summarize):
    raw = pl.read_parquet(RESULTS / "phase3.parquet")
    summary = summarize(raw)
    lat = pl.read_parquet(RESULTS / "latency.parquet").filter(pl.col("res") == 256)
    return lat, raw, summary


@app.cell
def _(mo):
    mo.md("""
    ## Metrics

    | Metric | Meaning | Better |
    | :-- | :-- | :-- |
    | `dog_iou` | Mask R-CNN dog mask vs. true silhouette | ↑ |
    | `dog_fill` | Share of the stroke the detected dog covers (low = small dog in a blob) | ↑ |
    | `dog_found_rate` | Share of samples where any dog is detected | ↑ |
    | `clip_p_dog` | CLIP zero-shot P(dog) vs. cat / other animal / paint blobs / blur | ↑ |
    | `hallucination_rate` | Share of samples with a non-dog object outside the dog | ↓ |
    | `leakage` | Mean change outside the stroke *before* blending (0–1) | ↓ |
    | `lpips` | Perceptual distance to the real cutout (loose: many dogs are valid) | ↓ |
    """)


@app.cell
def _(mo, summary):
    metric = mo.ui.dropdown(
        ["dog_iou", "dog_fill", "dog_found_rate", "clip_p_dog", "hallucination_rate",
         "leakage", "lpips"], value="dog_iou", label="quality metric")
    ae_pick = mo.ui.dropdown(["taesd", "sdxs-tiny"], value="taesd", label="autoencoder")
    backbones = sorted(b for b in summary["backbone"].unique() if not b.startswith("__"))
    mo.hstack([metric, ae_pick], justify="start", gap=2)
    return ae_pick, backbones, metric


@app.cell
def _(ae_pick, alt, backbones, lat, metric, mo, pl, summary):
    # Quality vs. latency: each point is one (backbone, strength, steps) config.
    pts = summary.filter(pl.col("autoencoder") == ae_pick.value).join(
        lat.select("backbone", "autoencoder", "steps", "total_ms"),
        on=["backbone", "autoencoder", "steps"], how="left")
    calib = summary.filter(pl.col("backbone").str.starts_with("__"))

    palette = ["#257de0", "#f47230", "#00b894"]
    color = alt.Color("backbone:N", title="Backbone",
                      scale=alt.Scale(domain=backbones, range=palette[: len(backbones)]))
    base = alt.Chart(pts).encode(
        x=alt.X("total_ms:Q", title="End-to-end ms per update (MPS, 256 px)",
                scale=alt.Scale(zero=True)),
        y=alt.Y(f"{metric.value}:Q", title=metric.value),
        color=color,
        tooltip=["backbone", "strength", "steps", alt.Tooltip("total_ms:Q", format=".1f"),
                 alt.Tooltip(f"{metric.value}:Q", format=".3f")],
    )
    lines = base.mark_line(strokeWidth=2).encode(detail="steps:N",
                                                 order=alt.Order("strength:Q"))
    dots = base.mark_point(filled=True, size=90, stroke="#ffffff", strokeWidth=2).encode(
        shape=alt.Shape("steps:N", title="Steps"))
    labels = base.transform_filter(alt.datum.strength == 0.8).mark_text(
        align="left", dx=8, fontSize=11, color="#666666").encode(
        text=alt.Text("strength:Q", format="s=.1f"))
    ref = alt.Chart(calib).mark_rule(strokeDash=[4, 3], color="#c2c2c2").encode(
        y=f"{metric.value}:Q")
    ref_lbl = alt.Chart(calib).mark_text(align="right", dx=-4, dy=-6, fontSize=11,
                                         color="#666666").encode(
        y=f"{metric.value}:Q", x=alt.value(560), text="backbone:N")
    budget = alt.Chart(pl.DataFrame({"x": [50]})).mark_rule(
        color="#191919", strokeDash=[4, 3]).encode(x="x:Q")

    chart = (ref + ref_lbl + budget + lines + dots + labels).properties(
        width=560, height=360,
        title=f"{metric.value} vs. latency (lines connect strengths 0.5→0.8)")
    mo.vstack([
        mo.ui.altair_chart(chart),
        mo.md(f"Dashed gray lines: `__target__` = {calib.filter(pl.col('backbone') == '__target__')[metric.value].item():.3f}, "
              f"`__brush__` = {calib.filter(pl.col('backbone') == '__brush__')[metric.value].item():.3f}. "
              "Black dashed line: the 50 ms budget."),
    ])


@app.cell
def _(mo, pl, summary):
    mo.vstack([
        mo.md("## All configs (mean over 200 samples)"),
        mo.ui.table(summary.drop("config").with_columns(pl.selectors.float().round(3)),
                    selection=None, page_size=25),
    ])


@app.cell
def _(backbones, mo):
    mo.md("## Image grid")
    g_bb = mo.ui.multiselect(backbones, value=backbones, label="backbones")
    g_ae = mo.ui.dropdown(["taesd", "sdxs-tiny"], value="taesd", label="autoencoder")
    g_s = mo.ui.multiselect(["0.5", "0.6", "0.7", "0.8"], value=["0.6", "0.8"], label="strength")
    g_n = mo.ui.dropdown(["1", "2"], value="1", label="steps")
    g_start = mo.ui.number(0, 192, step=8, value=0, label="first sample")
    g_sort = mo.ui.dropdown(["sample order", "worst dog_iou first", "best dog_iou first"],
                            value="sample order", label="order")
    mo.hstack([g_bb, g_ae, g_s, g_n, g_start, g_sort], justify="start", gap=2, wrap=True)
    return g_ae, g_bb, g_n, g_s, g_sort, g_start


@app.cell
def _(
    DATA,
    OUT,
    config_name,
    g_ae,
    g_bb,
    g_n,
    g_s,
    g_sort,
    g_start,
    load_eval_set,
    mo,
    np,
    pl,
    raw,
):
    from PIL import Image

    _, samples = load_eval_set(DATA / "eval" / "dog_256")
    configs = [config_name(b, g_ae.value, float(s), int(g_n.value))
               for b in g_bb.value for s in sorted(g_s.value)]

    stems = [s["stem"] for s in samples]
    if g_sort.value != "sample order" and configs:
        order = (raw.filter(pl.col("config").is_in(configs)).group_by("stem")
                 .agg(pl.col("dog_iou").mean())
                 .sort("dog_iou", descending=g_sort.value.startswith("best")))
        stems = order["stem"].to_list()
    by_stem = {s["stem"]: s for s in samples}
    shown = stems[g_start.value: g_start.value + 8]

    def tile(path):
        return np.asarray(Image.open(path)) if path.exists() else np.zeros((256, 256, 3), np.uint8)

    header = ["brush", "target"] + [c.replace("__", " · ") for c in configs]
    rows = []
    for st in shown:
        s = by_stem[st]
        imgs = [s["brush"], s["target"]] + [tile(OUT / c / f"{st}.jpg") for c in configs]
        rows.append(np.concatenate(imgs, 1))
    mo.vstack([
        mo.md("Columns: " + " | ".join(f"`{h}`" for h in header)),
        mo.image(np.concatenate(rows, 0)) if rows else mo.md("_nothing selected_"),
    ])


@app.cell
def _(mo):
    mo.md("""
    ## Try it by hand

    Paint on the gray canvas; each time you lift the brush, the selected model turns
    the stroke into a dog. The first stroke after changing the model takes a few
    seconds to load it.
    """)


@app.cell
def _(PaintCanvas, backbones, mo):
    canvas = mo.ui.anywidget(PaintCanvas())
    live_bb = mo.ui.dropdown(backbones, value=backbones[0], label="backbone")
    live_ae = mo.ui.dropdown(["taesd", "sdxs-tiny"], value="taesd", label="autoencoder")
    live_s = mo.ui.slider(0.3, 0.95, step=0.05, value=0.7, label="strength")
    live_n = mo.ui.dropdown(["1", "2"], value="1", label="steps")
    live_concept = mo.ui.dropdown(["dog", "cat", "cloud"], value="dog", label="concept")
    return canvas, live_ae, live_bb, live_concept, live_n, live_s


@app.cell
def _(free_memory, functools, load_autoencoder, load_backbone):
    @functools.lru_cache(maxsize=1)
    def get_backbone(key):
        free_memory()
        return load_backbone(key)

    @functools.lru_cache(maxsize=2)
    def get_ae(key):
        return load_autoencoder(key)

    return get_ae, get_backbone


@app.cell
def _(
    blend,
    canvas,
    get_ae,
    get_backbone,
    live_ae,
    live_bb,
    live_concept,
    live_n,
    live_s,
    mo,
    np,
    sdedit,
    to_arrays,
):
    import time

    arrs = to_arrays(canvas.value.get("png", ""))
    if arrs is None or not arrs[1].any():
        result = mo.md("_Paint something._")
    else:
        brush, mask = arrs
        bb, ae = get_backbone(live_bb.value), get_ae(live_ae.value)
        t0 = time.perf_counter()
        raw_out = sdedit(bb, ae, brush[None], strength=live_s.value,
                         steps=int(live_n.value), concept=live_concept.value)[0]
        ms = (time.perf_counter() - t0) * 1000
        result = mo.vstack([
            mo.image(np.concatenate([blend(raw_out, brush, mask), raw_out], 1), width=1024),
            mo.md(f"blended · unblended (shows what leaks outside the stroke) · {ms:.0f} ms"),
        ])
    mo.hstack([
        mo.vstack([canvas, live_bb, live_ae, live_s, live_n, live_concept]),
        result,
    ], justify="start", gap=2)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
