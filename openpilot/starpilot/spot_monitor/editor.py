"""Pure annotation draft shared by the native setup screen and its tests."""
import json

from openpilot.starpilot.spot_monitor.policy import decode_annotation
from openpilot.starpilot.spot_monitor.preferences import LANE_FIELDS, LANES, Preferences


class AnnotationDraft:
  """One camera's regions being edited. Every other camera's saved regions and switches are carried through unchanged."""

  def __init__(self, preferences: Preferences, lane: str = "cabin"):
    if lane not in LANES:
      raise ValueError("Unknown V-ASM camera")
    self.lane = lane
    # This camera's own switch; the master switch and the other cameras are carried through unchanged.
    self.enabled = preferences.lane_flag(lane)
    self._master = preferences.enabled
    self._others = {other: (preferences.regions(other), preferences.lane_flag(other)) for other in LANES if other != lane}
    # This camera's own confidence and confirm; every camera's values are carried through a save.
    # Other cameras keep their saved values exactly; None still means "follow the cabin".
    self._cabin_tuning = preferences.tuning("cabin")
    self._saved_tuning = {each: (getattr(preferences, f"{each}_confidence", None),
                                 getattr(preferences, f"{each}_smooth_seconds", None)) for each in ("front", "road")}
    self.confidence, self.confirmation = preferences.tuning(lane)
    self.points = {"left": [], "right": []}
    own = preferences.regions(lane)
    if own is not None:
      for display, camera in self._pairs():
        polygon = getattr(own, f"camera_{camera}")
        # The cabin preview is mirrored; the road views are not. Draft vertices use display coordinates.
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
    if self.enabled and annotation is None:
      raise ValueError("Draw this camera's window regions before enabling it")
    cabin_conf, cabin_smooth = (self.confidence, self.confirmation) if self.lane == "cabin" else \
        self._cabin_tuning
    fields = {"enabled": self._master, "confidence": cabin_conf, "smooth_seconds": cabin_smooth}
    for each in ("front", "road"):
      if each == self.lane:
        conf, smooth = self.confidence, self.confirmation
        # Matching the cabin means following it, so only different values are stored.
        conf = None if conf == cabin_conf else conf
        smooth = None if smooth == cabin_smooth else smooth
      else:
        conf, smooth = self._saved_tuning[each]
      fields[f"{each}_confidence"] = conf
      fields[f"{each}_smooth_seconds"] = smooth
    for lane in LANES:
      if lane == self.lane:
        regions, flag = annotation, self.enabled
      else:
        regions, flag = self._others[lane]
      fields[LANE_FIELDS[lane][0]] = regions
      fields[LANE_FIELDS[lane][1]] = bool(flag)
    return Preferences(**fields)
