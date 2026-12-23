"""Pure annotation draft shared by the native setup screen and its tests."""
import json

from openpilot.starpilot.spot_monitor.policy import decode_annotation
from openpilot.starpilot.spot_monitor.preferences import Preferences


LANES = ("cabin", "front")


class AnnotationDraft:
  """One camera's regions being edited. The other camera's saved regions are carried through unchanged."""

  def __init__(self, preferences: Preferences, lane: str = "cabin"):
    if lane not in LANES:
      raise ValueError("Unknown V-ASM camera")
    self.lane = lane
    self.enabled = preferences.enabled
    self.confidence = preferences.confidence
    self.confirmation = preferences.smooth_seconds
    self.points = {"left": [], "right": []}
    own = preferences.annotation if lane == "cabin" else preferences.wide_annotation
    self._other = preferences.wide_annotation if lane == "cabin" else preferences.annotation
    if own is not None:
      for display, camera in self._pairs():
        polygon = getattr(own, f"camera_{camera}")
        # The cabin preview is mirrored; the front wide view is not. Draft vertices use display coordinates.
        if polygon:
          self.points[display] = [(1 - x, y) for x, y in polygon] if lane == "cabin" else list(polygon)

  def _pairs(self) -> tuple[tuple[str, str], ...]:
    """(display, camera) per side: the cabin is mirrored, so its camera-left shows on the display-right."""
    return (("left", "right"), ("right", "left")) if self.lane == "cabin" else (("left", "left"), ("right", "right"))

  def preferences(self, width: int, height: int) -> Preferences:
    annotation = None
    if any(self.points.values()):
      data = {"version": 1, "width": width, "height": height}
      for display, camera in self._pairs():
        if self.lane == "cabin":
          data[f"poly_{camera}"] = [[(1 - x) * width, y * height] for x, y in self.points[display]]
        else:
          data[f"poly_{camera}"] = [[x * width, y * height] for x, y in self.points[display]]
      annotation = decode_annotation(json.dumps(data))
    cabin, wide = (annotation, self._other) if self.lane == "cabin" else (self._other, annotation)
    if self.enabled and cabin is None and wide is None:
      raise ValueError("Draw at least one window region before enabling")
    return Preferences(self.enabled, cabin, self.confidence, self.confirmation, wide)
