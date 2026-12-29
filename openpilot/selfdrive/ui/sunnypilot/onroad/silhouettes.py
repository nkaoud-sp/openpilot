"""Vehicles from above, front up, drawn to scale: what the car tracker shows at the screen's edges.

Drawn here instead of loaded, so there is no picture file that can be missing. White paint takes the colour of the tint.
"""
import numpy as np

SIZES = {"car": (4.7, 1.8), "van": (5.5, 2.0), "truck": (10.0, 2.5), "motorcycle": (2.1, 0.8)}  # Length and width, m.
ENLARGED = {"motorcycle": 1.4}  # To scale it would be too narrow to notice.
EDGE = 0.13  # m of dark edge all around: keeps a white vehicle visible against a bright sky.
FINER = 4  # Drawn this many times larger, then averaged: smooth edges.
PAINT, SHADE, GLASS, DARK = 255, 215, 45, 15


def drawn_size(kind: str) -> tuple[float, float]:
  """Length and width on the screen in m of road, without the dark edge."""
  length, width = SIZES[kind]
  return length * ENLARGED.get(kind, 1.0), width * ENLARGED.get(kind, 1.0)


def _outside(x, y, middle, length, width, corner, taper=0.0):
  """Distance in m outside a rounded box. `taper`: how much narrower each side is at the front end."""
  half = width / 2 - taper * np.clip(0.5 - (y - middle) / length, 0, 1)
  dx, dy = np.abs(x) - half + corner, np.abs(y - middle) - length / 2 + corner
  return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - corner


def _parts(kind: str, x, y):
  """(shade, distance outside) from the bottom layer up. `y` is m behind the middle, `x` m to the side."""
  def box(shade, front, back, width, corner, taper=0.0, aside=0.0):
    return shade, _outside(np.abs(x) - aside if aside else x, y, (front + back) / 2, back - front, width, corner, taper)

  if kind == "car":
    return [box(PAINT, -1.0, -0.8, 2.15, 0.08), box(PAINT, -2.35, 2.35, 1.8, 0.6), box(GLASS, -0.8, 1.55, 0.13, 0.05, aside=0.76),
            box(GLASS, -1.45, -0.6, 1.42, 0.16, -0.12), box(GLASS, 1.5, 2.05, 1.3, 0.16, 0.05)]
  if kind == "van":
    return [box(PAINT, -1.45, -1.25, 2.35, 0.08), box(PAINT, -2.75, 2.75, 2.0, 0.5), *(
              box(GLASS, front, front + 0.9, 0.13, 0.05, aside=0.86) for front in (-1.1, 0.0, 1.1)),
            box(GLASS, -1.95, -1.15, 1.62, 0.15, -0.1), box(GLASS, 2.25, 2.55, 1.5, 0.12)]
  if kind == "truck":
    return [box(PAINT, -4.05, -3.8, 2.95, 0.1), box(DARK, -2.7, -1.9, 2.0, 0.05), box(PAINT, -5.0, -2.45, 2.4, 0.55),
            box(GLASS, -4.55, -3.95, 2.0, 0.15, -0.1), box(PAINT, -2.1, 5.0, 2.5, 0.1), *(
              box(SHADE, line, line + 0.09, 1.9, 0.02) for line in (-0.6, 0.8, 2.2, 3.6))]
  return [box(DARK, -1.05, -0.35, 0.2, 0.1), box(DARK, 0.35, 1.05, 0.24, 0.1), box(PAINT, -0.6, 0.85, 0.34, 0.16),
          box(PAINT, -0.55, -0.43, 0.8, 0.06), box(PAINT, -0.12, 0.33, 0.62, 0.2), (GLASS, np.hypot(x, y + 0.02) - 0.17)]


def silhouette(kind: str, pixels_per_m: float) -> np.ndarray:
  """RGBA picture of the vehicle with its dark edge."""
  zoom = ENLARGED.get(kind, 1.0)
  length, width = drawn_size(kind)
  mirrors = 0.0 if kind == "motorcycle" else 0.45
  rows, columns = (max(int(np.ceil((size + 2 * EDGE) * pixels_per_m)), 1) for size in (length, width + mirrors))
  y, x = np.mgrid[:rows * FINER, :columns * FINER]
  x, y = (((v + 0.5) / FINER - size / 2) / pixels_per_m / zoom for v, size in ((x, columns), (y, rows)))
  shade, painted, edged = np.zeros(x.shape), np.zeros(x.shape, bool), np.zeros(x.shape, bool)
  for value, outside in _parts(kind, x, y):
    shade[outside <= 0] = value
    painted |= outside <= 0
    edged |= outside <= EDGE / zoom
  alpha = np.where(painted, 1.0, 0.55 * edged)
  alpha, light = (v.reshape(rows, FINER, columns, FINER).mean((1, 3)) for v in (alpha, alpha * np.where(painted, shade, 0)))
  light = light / np.maximum(alpha, 1e-6)
  return np.dstack([light] * 3 + [alpha * 255]).round().astype(np.uint8)
