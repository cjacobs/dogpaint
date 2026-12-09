import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import polars as pl

    from dogpaint.latency import RESULTS, end_to_end, main
    return RESULTS, alt, end_to_end, main, mo, pl


@app.cell
def _(mo):
    mo.md("""
    # Phase 2: Latency sweep (PyTorch MPS, M4 Pro, batch 1)

    Each stage is timed separately (median of 20 runs after warmup, GPU-synchronized)
    and summed into end-to-end time per **backbone × autoencoder × patch size × steps**.
    A fused run of SDXS + TAESD at 256 came in ~2 ms *under* the summed estimate, so
    these totals are slightly conservative.

    Re-running the sweep takes ~5 minutes and reloads every model.
    """)
    return


@app.cell
def _(mo):
    rerun = mo.ui.run_button(label="Re-run sweep")
    rerun
    return (rerun,)


@app.cell
def _(RESULTS, main, pl, rerun):
    if rerun.value:
        main()
    stages = pl.read_parquet(RESULTS / "latency_stages.parquet")
    return (stages,)


@app.cell
def _(mo):
    budget = mo.ui.slider(20, 200, step=5, value=50, label="budget (ms)")
    res = mo.ui.multiselect(["256", "512"], value=["256"], label="patch size")
    steps = mo.ui.multiselect(["1", "2"], value=["1", "2"], label="steps")
    show_full_vae = mo.ui.checkbox(value=False, label="include full SD VAE")
    mo.hstack([budget, res, steps, show_full_vae], justify="start", gap=2)
    return budget, res, show_full_vae, steps


@app.cell
def _(alt, budget, end_to_end, mo, pl, res, show_full_vae, stages, steps):
    e2e = end_to_end(stages).filter(
        pl.col("res").cast(pl.Utf8).is_in(res.value)
        & pl.col("steps").cast(pl.Utf8).is_in(steps.value)
    )
    if not show_full_vae.value:
        e2e = e2e.filter(pl.col("autoencoder") != "sd-vae")
    e2e = e2e.with_columns(
        combo=pl.format("{} + {} @{} · {} step", "backbone", "autoencoder", "res", "steps"),
        fits=pl.col("total_ms") <= budget.value,
    )

    long = e2e.unpivot(index=["combo", "total_ms"], on=["encode_ms", "denoise_ms", "decode_ms"],
                       variable_name="stage", value_name="ms").with_columns(
        pl.col("stage").str.replace("_ms", ""))

    order = e2e.sort("total_ms")["combo"].to_list()
    stage_order = ["encode", "denoise", "decode"]
    color = alt.Color("stage:N", sort=stage_order, title="Stage",
                      scale=alt.Scale(domain=stage_order,
                                      range=["#257de0", "#f47230", "#00b894"]))
    bars = alt.Chart(long).mark_bar(
        cornerRadiusEnd=4, height=14, stroke="#ffffff", strokeWidth=2
    ).encode(
        y=alt.Y("combo:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("ms:Q", stack=True, title="Milliseconds per stroke update"),
        color=color,
        order=alt.Order("stage_idx:Q"),
        tooltip=["combo:N", "stage:N", alt.Tooltip("ms:Q", format=".1f"),
                 alt.Tooltip("total_ms:Q", format=".1f", title="total")],
    ).transform_calculate(
        stage_idx="indexof(['encode','denoise','decode'], datum.stage)"
    )
    rule = alt.Chart(pl.DataFrame({"x": [budget.value]})).mark_rule(
        color="#191919", strokeDash=[4, 3], strokeWidth=1.5).encode(x="x:Q")
    label = rule.mark_text(align="left", dx=4, dy=-6, color="#666666", fontSize=11).encode(
        text=alt.value(f"budget {budget.value} ms"), y=alt.value(0))

    chart = (bars + rule + label).properties(
        width=560, height=max(120, 22 * len(order)),
        title="End-to-end latency by stage (lower is better)")
    mo.vstack([
        mo.ui.altair_chart(chart),
        mo.ui.table(e2e.select("backbone", "autoencoder", "res", "steps", "encode_ms",
                               "denoise_ms", "decode_ms", "total_ms", "fits")
                    .with_columns(pl.selectors.ends_with("_ms").round(1))
                    .sort("total_ms"), selection=None),
    ])
    return


@app.cell
def _(mo, pl, stages):
    mo.vstack([
        mo.md("## Raw stage timings"),
        mo.ui.table(stages.select("name", "stage", "res", "median_ms", "p90_ms", "params_m",
                                  "dtype").with_columns(pl.selectors.float().round(1)),
                    selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
