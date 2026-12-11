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


_SEMANTIC_ESM = r"""
function render({ model, el }) {
  const size = model.get("size");
  const scale = model.get("display_scale");
  const bg = model.get("background");
  const palette = model.get("palette");          // [{key, color}]
  const wrap = document.createElement("div");
  wrap.style.cssText = "display:flex;flex-direction:column;gap:8px;align-items:flex-start";

  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  canvas.style.cssText = `width:${size * scale}px;height:${size * scale}px;cursor:crosshair;` +
    "border:1px solid #c2c2c2;border-radius:4px;touch-action:none";
  const ctx = canvas.getContext("2d");

  let current = palette.length ? palette[0].color : "#8a5a32";
  const swatches = document.createElement("div");
  swatches.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;font:13px system-ui";
  const buttons = [];
  const select = (color, btn) => {
    current = color;
    buttons.forEach((b) => (b.style.outline = "none"));
    btn.style.outline = "2px solid #191919";
  };
  for (const p of [...palette, { key: "eraser", color: bg }]) {
    const b = document.createElement("button");
    b.textContent = p.key;
    b.style.cssText = "display:flex;align-items:center;gap:6px;padding:4px 8px;" +
      "border:1px solid #c2c2c2;border-radius:6px;background:#fff;cursor:pointer;outline-offset:1px";
    const chip = document.createElement("span");
    chip.style.cssText = `width:14px;height:14px;border-radius:3px;background:${p.color};` +
      "border:1px solid rgba(0,0,0,.2)";
    b.prepend(chip);
    b.onclick = () => select(p.color, b);
    buttons.push(b);
    swatches.append(b);
  }
  select(current, buttons[0]);

  const bar = document.createElement("div");
  bar.style.cssText = "display:flex;gap:8px;align-items:center;font:13px system-ui";
  const width = Object.assign(document.createElement("input"),
    { type: "range", min: 4, max: 120, value: 40 });
  const fill = Object.assign(document.createElement("button"), { textContent: "Fill all" });
  const clearBtn = Object.assign(document.createElement("button"), { textContent: "Clear" });
  bar.append("Brush", width, fill, clearBtn);

  function sync() { model.set("png", canvas.toDataURL("image/png")); model.save_changes(); }
  const clear = () => { ctx.fillStyle = bg; ctx.fillRect(0, 0, size, size); sync(); };
  clearBtn.onclick = clear;
  fill.onclick = () => { ctx.fillStyle = current; ctx.fillRect(0, 0, size, size); sync(); };

  // Load a painting pushed from Python (e.g. a test painting) into the canvas.
  const load = () => {
    const src = model.get("init_png");
    if (!src) return;
    const img = new Image();
    img.onload = () => { ctx.drawImage(img, 0, 0, size, size); sync(); };
    img.src = src;
  };
  model.on("change:init_png", load);

  let drawing = false, last = null;
  const pos = (e) => {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * size / r.width, (e.clientY - r.top) * size / r.height];
  };
  const line = (a, b) => {
    ctx.strokeStyle = current; ctx.lineWidth = +width.value;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  };
  canvas.onpointerdown = (e) => { drawing = true; last = pos(e); line(last, last);
                                  canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = (e) => { if (!drawing) return; const p = pos(e); line(last, p); last = p; };
  canvas.onpointerup = canvas.onpointercancel = () => { if (drawing) { drawing = false; sync(); } };

  clear();
  load();
  wrap.append(swatches, canvas, bar);
  el.append(wrap);
}
export default { render };
"""


class SemanticCanvas(anywidget.AnyWidget):
    """Paint with concepts: one button per palette concept, plus an eraser.

    Strokes are anti-aliased by the browser; ``semantic.to_labels`` snaps edge pixels to
    the nearest concept. Set ``init_png`` (a PNG data URL, see ``png_data_url``) to load a
    painting, e.g. a test painting to edit.
    """

    _esm = _SEMANTIC_ESM
    size = traitlets.Int(512).tag(sync=True)
    display_scale = traitlets.Float(1.0).tag(sync=True)
    background = traitlets.Unicode("#808080").tag(sync=True)
    palette = traitlets.List(traitlets.Dict()).tag(sync=True)
    init_png = traitlets.Unicode("").tag(sync=True)
    png = traitlets.Unicode("").tag(sync=True)

    @classmethod
    def from_palette(cls, palette, **kw) -> SemanticCanvas:
        hexes = ["#" + "".join(f"{v:02x}" for v in c.color) for c in palette]
        return cls(palette=[{"key": c.key, "color": h} for c, h in zip(palette, hexes)], **kw)


def png_data_url(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def from_data_url(png: str) -> np.ndarray | None:
    """PNG data URL -> RGB uint8 array (None if empty)."""
    if not png:
        return None
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(png.split(",", 1)[1]))).convert("RGB"))


def to_arrays(png: str, background: int = 128, tol: int = 6
              ) -> tuple[np.ndarray, np.ndarray] | None:
    """Data URL -> (RGB uint8 image, uint8 0/255 stroke mask), or None if empty."""
    if not png:
        return None
    img = Image.open(io.BytesIO(base64.b64decode(png.split(",", 1)[1]))).convert("RGB")
    arr = np.asarray(img)
    mask = (np.abs(arr.astype(int) - background).max(-1) > tol).astype(np.uint8) * 255
    return arr, mask
