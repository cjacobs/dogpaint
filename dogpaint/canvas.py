"""A minimal paint canvas as an anywidget, for trying strokes by hand in marimo.

The widget syncs the canvas as a PNG data URL (``png``) whenever a stroke ends.
``to_arrays`` turns that into the (brush image, stroke mask) pair the paint loop uses.
"""

from __future__ import annotations

import base64
import io

import anywidget
import numpy as np
import traitlets
from PIL import Image

_ESM = r"""
function render({ model, el }) {
  const size = model.get("size");
  const bg = model.get("background");
  const wrap = document.createElement("div");
  wrap.style.cssText = "display:flex;flex-direction:column;gap:8px;align-items:flex-start";

  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  canvas.style.cssText = `width:${size * 2}px;height:${size * 2}px;cursor:crosshair;` +
    "border:1px solid #c2c2c2;border-radius:4px;touch-action:none;image-rendering:pixelated";
  const ctx = canvas.getContext("2d");
  const clear = () => { ctx.fillStyle = bg; ctx.fillRect(0, 0, size, size); sync(); };

  const bar = document.createElement("div");
  bar.style.cssText = "display:flex;gap:8px;align-items:center;font:13px system-ui";
  const color = Object.assign(document.createElement("input"), { type: "color", value: "#8a5a32" });
  const width = Object.assign(document.createElement("input"),
    { type: "range", min: 4, max: 60, value: 24 });
  const btn = Object.assign(document.createElement("button"), { textContent: "Clear" });
  btn.onclick = clear;
  bar.append("Color", color, "Brush", width, btn);

  let drawing = false, last = null;
  const pos = (e) => {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * size / r.width, (e.clientY - r.top) * size / r.height];
  };
  const line = (a, b) => {
    ctx.strokeStyle = color.value; ctx.lineWidth = +width.value;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  };
  function sync() { model.set("png", canvas.toDataURL("image/png")); model.save_changes(); }
  canvas.onpointerdown = (e) => { drawing = true; last = pos(e); line(last, last);
                                  canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = (e) => { if (!drawing) return; const p = pos(e); line(last, p); last = p; };
  canvas.onpointerup = canvas.onpointercancel = () => { if (drawing) { drawing = false; sync(); } };

  // Keep anti-aliasing off the stroke edge so the mask is crisp.
  ctx.imageSmoothingEnabled = false;
  clear();
  wrap.append(canvas, bar);
  el.append(wrap);
}
export default { render };
"""


class PaintCanvas(anywidget.AnyWidget):
    _esm = _ESM
    size = traitlets.Int(256).tag(sync=True)
    background = traitlets.Unicode("#808080").tag(sync=True)
    png = traitlets.Unicode("").tag(sync=True)


def to_arrays(png: str, background: int = 128, tol: int = 6
              ) -> tuple[np.ndarray, np.ndarray] | None:
    """Data URL -> (RGB uint8 image, uint8 0/255 stroke mask), or None if empty."""
    if not png:
        return None
    img = Image.open(io.BytesIO(base64.b64decode(png.split(",", 1)[1]))).convert("RGB")
    arr = np.asarray(img)
    mask = (np.abs(arr.astype(int) - background).max(-1) > tol).astype(np.uint8) * 255
    return arr, mask
