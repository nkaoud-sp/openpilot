"""Live camera views of the detection windows, shown in the screen corners while a V-ASM warning is active."""
import time

import raylib_nb as rl

from openpilot.cereal.visionipc import VisionStreamType
from openpilot.selfdrive.ui.onroad.cameraview import CameraView
from openpilot.starpilot.spot_monitor.feed_layout import FeedHold, Rect, crop_mapping, panel_rect, top_source, window_box

STREAMS = {"cabin": VisionStreamType.VISION_STREAM_CABIN, "front": VisionStreamType.VISION_STREAM_WIDE_ROAD,
           "road": VisionStreamType.VISION_STREAM_NARROW_ROAD}
SIDES = ("left", "right")


class _WindowView(CameraView):
  """The whole camera frame, drawn scaled so one detection window fills a panel. The panel clips the rest."""

  def __init__(self, stream: VisionStreamType):
    super().__init__("camerad", stream)
    self.matrix = None

  def _calc_frame_matrix(self, rect: rl.Rectangle):
    if self.matrix is not None:
      return self.matrix
    return super()._calc_frame_matrix(rect)


class DetectionFeeds:
  def __init__(self):
    self._views: dict[str, _WindowView] = {}
    self._holds = {(lane, side): FeedHold() for lane in STREAMS for side in SIDES}
    self._plan: list[tuple[str, str, str]] = []  # (camera, display side, vertical corner)
    self._regions = {}
    self._enabled = False

  def update(self, vasm) -> None:
    """Decide which feeds show. Top corners take road over wide; the bottom corners show the cabin."""
    self._enabled = vasm.show_feeds
    self._regions = vasm.regions
    now_ns = time.monotonic_ns()
    warnings = {"cabin": (vasm.left, vasm.right), "front": (vasm.front_left, vasm.front_right),
                "road": (vasm.road_left, vasm.road_right)}
    showing = {(lane, side): self._holds[(lane, side)].update(on, now_ns)
               for lane, pair in warnings.items() for side, on in zip(SIDES, pair, strict=True)}
    plan = []
    for side in SIDES:
      top = top_source(showing[("road", side)], showing[("front", side)])
      if top is not None:
        plan.append((top, side, "top"))
      if showing[("cabin", side)]:
        plan.append(("cabin", side, "bottom"))
    self._plan = plan

  def _view(self, lane: str) -> _WindowView:
    if lane not in self._views:
      self._views[lane] = _WindowView(STREAMS[lane])  # Created on first use only, to keep camera clients few.
    return self._views[lane]

  def render(self, rect: rl.Rectangle) -> None:
    if not self._enabled or not self._plan:
      return
    half_w, half_h = rect.width / 2, rect.height / 2
    for lane, side, vertical in self._plan:
      region = self._regions.get(lane)
      view = self._view(lane)
      if region is None or view.frame is None:
        # No frame yet: draw once to receive one; the window shows on a later tick.
        view.matrix = None
        view.render(rl.Rectangle(rect.x, rect.y, 1, 1))
        continue
      frame_w, frame_h = view.frame.width, view.frame.height
      box = window_box(region, lane, side, frame_w, frame_h)
      if box is None:
        continue
      corner = Rect(rect.x + (half_w if side == "right" else 0), rect.y + (half_h if vertical == "bottom" else 0),
                    half_w, half_h)
      panel = panel_rect(corner, box[2], box[3], anchor_x=side, anchor_y="top" if vertical == "top" else "bottom")
      _, view.matrix = crop_mapping(panel, box, frame_w, frame_h)
      rl.begin_scissor_mode(int(panel.x), int(panel.y), int(panel.w), int(panel.h))
      view.render(rl.Rectangle(panel.x, panel.y, panel.w, panel.h))
      rl.end_scissor_mode()
      view.matrix = None
