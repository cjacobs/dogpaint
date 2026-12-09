"""Synthetic crude-brush generator (Phase 1).

Turns a ground-truth mask + image into a rough "user brush stroke" via morphological
dilation, Gaussian blur and color quantization, and composites cutouts onto neutral
backgrounds. Tuned interactively in notebooks/01_brush_generator.py.
"""
