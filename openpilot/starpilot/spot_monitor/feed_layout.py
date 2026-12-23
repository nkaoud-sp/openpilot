"""Detection feed geometry and timing: which window shows, where, and how it crops. Pure; no drawing."""
from dataclasses import dataclass

import numpy as np

from openpilot.starpilot.spot_monitor.policy import Annotation, polygon_pixels

HOLD_NS = 1_000_000_000  # A feed stays up one second after its warning clears.
MIN_FRACTION = 0.25  # A panel is never smaller than a quarter of its corner in either dimension.
# Which camera side feeds each display side, and whether the view is mirrored (only the cabin is).
CAMERA_SIDE = {"cabin": {"left": "right", "right": "left"}, "front": {"left": "left", "right": "right"},
               "road": {"left": "left", "right": "right"}}
MIRRORED = {"cabin": True, "front": False, "road": False}


@dataclass(frozen=True)
class Rect:
  x: float
  y: float
  w: float
  h: float


class FeedHold:
  """Active while its warning is on, then for HOLD_NS after it clears."""

  def __init__(self) -> None:
    self._last_active_ns: int | None = None

  def update(self, active: bool, now_ns: int) -> bool:
    if active:
      self._last_active_ns = now_ns
      return True
    return self._last_active_ns is not None and 0 <= now_ns - self._last_active_ns <= HOLD_NS


def top_source(road_showing: bool, front_showing: bool) -> str | None:
  """Top corners: road camera wins over the wide front camera when both are showing."""
  if road_showing:
    return "road"
  if front_showing:
    return "front"
  return None


def window_box(annotation: Annotation, lane: str, display: str, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
  """The detection window's bounding box in the displayed frame, as (x, y, w, h); None when it has no outline."""
  points = polygon_pixels(annotation, CAMERA_SIDE[lane][display], frame_w, frame_h)
  if len(points) < 3:
    return None
  xs = np.array([x for x, _ in points])
  ys = np.array([y for _, y in points])
  x0, x1 = int(xs.min()), int(xs.max())
  y0, y1 = int(ys.min()), int(ys.max())
  if MIRRORED[lane]:  # The displayed cabin image is flipped, so the window moves too.
    x0, x1 = frame_w - x1, frame_w - x0
  x0, y0 = max(0, x0), max(0, y0)
  x1, y1 = min(frame_w, x1), min(frame_h, y1)
  if x1 <= x0 or y1 <= y0:
    return None
  return x0, y0, x1 - x0, y1 - y0


def panel_rect(corner: Rect, box_w: float, box_h: float, *, anchor_x: str, anchor_y: str) -> Rect:
  """Largest panel with the window's proportions that fits its corner, stretched up to at least MIN_FRACTION of it."""
  aspect = box_w / box_h
  if corner.w / corner.h > aspect:
    h, w = corner.h, corner.h * aspect
  else:
    w, h = corner.w, corner.w / aspect
  w, h = max(w, corner.w * MIN_FRACTION), max(h, corner.h * MIN_FRACTION)
  x = corner.x if anchor_x == "left" else corner.x + corner.w - w
  y = corner.y if anchor_y == "top" else corner.y + corner.h - h
  return Rect(x, y, w, h)


def crop_mapping(panel: Rect, box: tuple[int, int, int, int], frame_w: int, frame_h: int) -> tuple[Rect, np.ndarray]:
  """Where the whole frame must be drawn so the window fills the panel, and the matrix that places it there."""
  bx, by, bw, bh = box
  sx, sy = panel.w / bw, panel.h / bh
  dst = Rect(panel.x - bx * sx, panel.y - by * sy, frame_w * sx, frame_h * sy)
  zx, zy = dst.w / panel.w, dst.h / panel.h
  tx = (2 * (dst.x - panel.x) - (panel.w - dst.w)) / panel.w
  ty = (2 * (dst.y - panel.y) - (panel.h - dst.h)) / panel.h
  return dst, np.array([[zx, 0.0, tx], [0.0, zy, ty], [0.0, 0.0, 1.0]])
