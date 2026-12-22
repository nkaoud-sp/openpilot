"""Pure annotation draft shared by the native setup screen and its tests."""
import json

from openpilot.starpilot.spot_monitor.policy import decode_annotation
from openpilot.starpilot.spot_monitor.preferences import Preferences


class AnnotationDraft:
  def __init__(self, preferences: Preferences):
    self.enabled = preferences.enabled
    self.confidence = preferences.confidence
    self.confirmation = preferences.smooth_seconds
    self.points = {"left": [], "right": []}
    if preferences.annotation is not None:
      for display, camera in (("left", "right"), ("right", "left")):
        polygon = getattr(preferences.annotation, f"camera_{camera}")
        # The cabin preview is mirrored. Draft vertices use display coordinates.
        self.points[display] = [(1 - x, y) for x, y in polygon] if polygon else []

  def preferences(self, width: int, height: int) -> Preferences:
    annotation = None
    if any(self.points.values()):
      data = {"version": 1, "width": width, "height": height}
      for display, camera in (("left", "right"), ("right", "left")):
        data[f"poly_{camera}"] = [[(1 - x) * width, y * height] for x, y in self.points[display]]
      annotation = decode_annotation(json.dumps(data))
    if self.enabled and annotation is None:
      raise ValueError("Draw at least one window region before enabling")
    return Preferences(self.enabled, annotation, self.confidence, self.confirmation)
