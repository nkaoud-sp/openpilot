"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import raylib_nb as rl

from openpilot.selfdrive.ui.mici.onroad.hud_renderer import HudRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.blind_spot_indicators import BlindSpotIndicators
from openpilot.selfdrive.ui.sunnypilot.onroad.gps_info import GpsInfoRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.tracker_indicators import TrackerIndicators
from openpilot.selfdrive.ui.sunnypilot.onroad.vasm_indicators import VASMIndicators
from openpilot.selfdrive.ui.sunnypilot.onroad.detection_feeds import DetectionFeeds
from openpilot.selfdrive.ui.ui_state import ui_state


class HudRendererSP(HudRenderer):
  def __init__(self):
    super().__init__()
    self.blind_spot_indicators = BlindSpotIndicators()
    self.gps_info_renderer = GpsInfoRenderer(font_size=17, width=158, padding=6)
    self.vasm_indicators = VASMIndicators()
    self.tracker_indicators = TrackerIndicators()
    self.detection_feeds = DetectionFeeds()
    self._sp_engaged: bool = False

  def _update_state(self) -> None:
    super()._update_state()
    self.blind_spot_indicators.update()
    self.vasm_indicators.update(ui_state.vasm)
    self.tracker_indicators.update(ui_state.tracker)
    self.detection_feeds.update(ui_state.vasm)

    sp_engaged = ui_state.engaged
    if sp_engaged != self._sp_engaged:
      self._chestnut_fade_time = rl.get_time() if sp_engaged else 0
    self._sp_engaged = sp_engaged

  def _render(self, rect: rl.Rectangle) -> None:
    super()._render(rect)
    # alerts and the momentary set speed / personality text need this space
    if ui_state.show_gps_info and self._can_draw_top_icons and not (self.is_cruise_set and self.drawing_top_icons()):
      self.gps_info_renderer.render(rect.x + rect.width - 46, rect.y + 6)  # left of the confidence ball
    self.blind_spot_indicators.render(rect)
    self.vasm_indicators.render(rect)
    self.tracker_indicators.render(rect)
    self.detection_feeds.render(rect)
