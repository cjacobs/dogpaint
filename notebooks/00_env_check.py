import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import platform

    import coremltools
    import diffusers
    import marimo as mo
    import mlx.core as mx
    import polars as pl
    import torch

    from dogpaint.bench import time_fn
    from dogpaint.models import BACKBONES, DECODERS, device
    return (BACKBONES, DECODERS, coremltools, device, diffusers, mo, mx, pl, platform,
            time_fn, torch)


@app.cell
def _(coremltools, device, diffusers, mo, mx, platform, torch):
    mo.md(f"""
    # Environment check

    | | |
    | :-- | :-- |
    | Machine | {platform.machine()} / macOS {platform.mac_ver()[0]} |
    | torch | {torch.__version__} (device: **{device()}**) |
    | diffusers | {diffusers.__version__} |
    | MLX | {mx.__version__} (default: {mx.default_device()}) |
    | coremltools | {coremltools.__version__} |
    """)
    return


@app.cell
def _(mo):
    size = mo.ui.slider(512, 4096, step=512, value=2048, label="matmul size")
    size
    return (size,)


@app.cell
def _(mx, pl, size, time_fn, torch):
    # Sanity-check the timing harness on both GPU backends with an fp16 matmul.
    n = size.value
    a = torch.randn(n, n, device="mps", dtype=torch.float16)
    b = torch.randn(n, n, device="mps", dtype=torch.float16)
    xa = mx.random.normal((n, n)).astype(mx.float16)
    xb = mx.random.normal((n, n)).astype(mx.float16)

    rows = [
        time_fn(lambda: a @ b, name="torch-mps", backend="torch", n=n).row(),
        time_fn(lambda: mx.eval(xa @ xb), name="mlx", backend="mlx", n=n).row(),
    ]
    df = pl.DataFrame(rows).with_columns(
        tflops=(2 * pl.col("n") ** 3 / (pl.col("median_ms") / 1000) / 1e12).round(2)
    )
    df
    return


@app.cell
def _(BACKBONES, DECODERS, mo, pl):
    mo.vstack([
        mo.md("## Candidates registered for Phase 2"),
        pl.DataFrame([vars(c) for c in [*BACKBONES.values(), *DECODERS.values()]]),
    ])
    return


if __name__ == "__main__":
    app.run()
