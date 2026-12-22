"""Dependency-free polygon mask and normalization lookup for V-ASM preprocessing.

Matches OpenCV's fillPoly on integer vertices except for rare single-pixel edge
differences; the tests measure that tolerance against OpenCV on the default regions.
"""
import numpy as np

CHANNELS = np.arange(3)


def _bresenham(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
  dx, dy = abs(x1 - x0), -abs(y1 - y0)
  sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
  err = dx + dy
  h, w = mask.shape
  while True:
    if 0 <= y0 < h and 0 <= x0 < w:
      mask[y0, x0] = 255
    if x0 == x1 and y0 == y1:
      return
    e2 = 2 * err
    if e2 >= dy:
      err += dy
      x0 += sx
    if e2 <= dx:
      err += dx
      y0 += sy


def fill_polygon(mask: np.ndarray, points) -> None:
  """Set mask pixels to 255 inside and on the edges of the polygon (integer vertices, mask coordinates)."""
  pts = np.asarray(points, np.int64)
  h, w = mask.shape
  n = len(pts)
  for y in range(h):
    xs = []
    for i in range(n):
      (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
      if y0 == y1:
        continue
      lo, hi = (y0, y1) if y0 < y1 else (y1, y0)
      if lo <= y < hi:
        xs.append(x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    xs.sort()
    for a, b in zip(xs[0::2], xs[1::2], strict=False):
      left, right = int(np.ceil(a)), int(np.floor(b))
      if left <= right:
        mask[y, max(left, 0):min(right, w - 1) + 1] = 255
  for i in range(n):
    (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
    _bresenham(mask, int(x0), int(y0), int(x1), int(y1))


def normalize(image: np.ndarray, table: np.ndarray, out: np.ndarray) -> np.ndarray:
  """Per-channel uint8 lookup, the same as cv2.LUT with a (1, 256, 3) table."""
  np.copyto(out, table[0][image, CHANNELS])
  return out
