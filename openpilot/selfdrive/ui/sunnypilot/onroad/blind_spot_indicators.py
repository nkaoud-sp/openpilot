"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import raylib_nb as rl

from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.sunnypilot.onroad.tracker_bars import TrackerBars

# Car BSM stays amber. All camera-based warnings use red edge bars, with their
# vertical position identifying the camera source.
CAR_COLOR = rl.Color(255, 176, 0, 255)
CAMERA_COLOR = rl.Color(255, 40, 40, 255)
CAMERA_BAR_WIDTH = 14
CAMERA_ALPHA = 0.75


def _load_icon(*, flip: bool) -> rl.Texture | None:
  try:
    texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128, flip_x=flip)
  except Exception:  # a missing or unreadable icon must not stop the HUD
    return None
  return texture if texture is not None and texture.width > 0 else None


class BlindSpotIndicators:
  def __init__(self, *, car_icon: bool = True):
    """`car_icon`: draw the car's own BSM here. Off where TurnSignalController already shows it beside the speed."""
    # The icon may be missing or an unpulled LFS pointer. Then the amber car icon is skipped; the red edge bars still work.
    self._txt_blind_spot_left = _load_icon(flip=False) if car_icon else None
    self._txt_blind_spot_right = _load_icon(flip=True) if car_icon else None

    self._car_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._car_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._vasm_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._vasm_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._front_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._front_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._road_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._road_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)

    self._tracker_bars = TrackerBars(1 / gui_app.target_fps)

  def update(self) -> None:
    # Independent indications: the car's BSM is the amber icon; cameras use
    # red edge zones. Multiple sources can show at once.
    CS = ui_state.sm['carState']
    self._car_left_filter.update(1.0 if CS.leftBlindspot else 0.0)
    self._car_right_filter.update(1.0 if CS.rightBlindspot else 0.0)
    shown = ui_state.vasm.show_edge_bars
    tracker = ui_state.tracker
    self._tracker_bars.update(tracker.cars if tracker.show_cars else [])
    # A car V-Tracker warns about is drawn where it is. Its warnings without a position use V-ASM's fixed bar; only one of the two runs.
    left = tracker.show_cars and tracker.left and not self._tracker_bars.warns(left=True)
    right = tracker.show_cars and tracker.right and not self._tracker_bars.warns(left=False)
    self._vasm_left_filter.update(1.0 if left or (shown and ui_state.vision_asm_left) else 0.0)
    self._vasm_right_filter.update(1.0 if right or (shown and ui_state.vision_asm_right) else 0.0)
    self._front_left_filter.update(1.0 if shown and ui_state.vision_front_left else 0.0)
    self._front_right_filter.update(1.0 if shown and ui_state.vision_front_right else 0.0)
    self._road_left_filter.update(1.0 if shown and ui_state.vision_road_left else 0.0)
    self._road_right_filter.update(1.0 if shown and ui_state.vision_road_right else 0.0)

  def _draw(self, texture: rl.Texture, x: int, y: int, filter_: FirstOrderFilter, color: rl.Color) -> None:
    if filter_.x > 0.01:
      tinted = rl.Color(color.r, color.g, color.b, int(color.a * filter_.x))
      rl.draw_texture_ex(texture, rl.Vector2(x, y), 0.0, 1.0, tinted)

  def render(self, rect: rl.Rectangle) -> None:
    BLIND_SPOT_MARGIN_X = 20  # Distance from edge of screen
    BLIND_SPOT_Y_OFFSET = 100  # Distance from top of screen
    y = int(rect.y + BLIND_SPOT_Y_OFFSET)
    left_x = int(rect.x + BLIND_SPOT_MARGIN_X)
    right_width = self._txt_blind_spot_right.width if self._txt_blind_spot_right is not None else 0
    right_x = int(rect.x + rect.width - BLIND_SPOT_MARGIN_X - right_width)

    self._draw_side(self._txt_blind_spot_left, left_x, y, self._car_left_filter, self._vasm_left_filter)
    self._draw_side(self._txt_blind_spot_right, right_x, y, self._car_right_filter, self._vasm_right_filter)
    self._draw_camera_bars(rect)
    self._tracker_bars.render(rect)

  def _draw_camera_bars(self, rect: rl.Rectangle) -> None:
    """Draw camera warnings in three equal vertical zones on both screen edges."""
    zone_height = rect.height / 3
    # Top: narrow road camera. Middle: front wide camera. Bottom: cabin V-ASM.
    zones = ((self._road_left_filter, self._road_right_filter, 0),
             (self._front_left_filter, self._front_right_filter, 1),
             (self._vasm_left_filter, self._vasm_right_filter, 2))
    for left_filter, right_filter, zone in zones:
      top = rect.y + zone * zone_height
      self._draw_bar(left_filter, rect.x, top, zone_height)
      self._draw_bar(right_filter, rect.x + rect.width - CAMERA_BAR_WIDTH, top, zone_height)

  @staticmethod
  def _draw_bar(filter_: FirstOrderFilter, x: float, y: float, height: float) -> None:
    if filter_.x > 0.01:
      bar = rl.Rectangle(x, y, CAMERA_BAR_WIDTH, height)
      rl.draw_rectangle_rounded(bar, 0.5, 8, rl.Color(CAMERA_COLOR.r, CAMERA_COLOR.g, CAMERA_COLOR.b,
                                                      int(255 * CAMERA_ALPHA * filter_.x)))

  def _draw_side(self, texture: rl.Texture | None, x: int, y: int, car: FirstOrderFilter, vasm: FirstOrderFilter) -> None:
    # The amber icon is reserved for the vehicle's BSM. Cabin V-ASM uses the
    # bottom red edge zone instead of sharing the icon position.
    if ui_state.blindspot and texture is not None:
      self._draw(texture, x, y, car, CAR_COLOR)
