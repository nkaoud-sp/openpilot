"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import raylib_nb as rl

from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.common.filter_simple import FirstOrderFilter

# Car BSM is amber; V-ASM camera warnings are blue so the source is obvious.
CAR_COLOR = rl.Color(255, 176, 0, 255)
VASM_COLOR = rl.Color(60, 150, 255, 255)
VASM_BUFFER_ALPHA = 0.3  # Solid blue halo behind the icon, so V-ASM shows whatever the icon's own colors are.
BUFFER_PAD = 14
# Front wide camera warnings: a green bar on the outer screen edge, so it is never confused with the cabin's blue halo.
FRONT_COLOR = rl.Color(0, 220, 140, 255)
FRONT_BAR_WIDTH = 14
FRONT_ALPHA = 0.6
# Main narrow road camera: a magenta bar on the same edge, below the front bar.
ROAD_COLOR = rl.Color(255, 80, 200, 255)
ROAD_GAP = 8


class BlindSpotIndicators:
  def __init__(self):
    self._txt_blind_spot_left: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128)
    self._txt_blind_spot_right: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128, flip_x=True)

    self._car_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._car_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._vasm_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._vasm_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._front_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._front_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._road_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._road_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)

  def update(self) -> None:
    # Independent indications: the car's BSM is the icon, V-ASM is the blue halo. Both can show at once.
    CS = ui_state.sm['carState']
    self._car_left_filter.update(1.0 if CS.leftBlindspot else 0.0)
    self._car_right_filter.update(1.0 if CS.rightBlindspot else 0.0)
    shown = ui_state.vasm.show_indicators  # The indicators sub-toggle hides every V-ASM halo and bar.
    self._vasm_left_filter.update(1.0 if shown and ui_state.vision_asm_left else 0.0)
    self._vasm_right_filter.update(1.0 if shown and ui_state.vision_asm_right else 0.0)
    self._front_left_filter.update(1.0 if shown and ui_state.vision_front_left else 0.0)
    self._front_right_filter.update(1.0 if shown and ui_state.vision_front_right else 0.0)
    self._road_left_filter.update(1.0 if shown and ui_state.vision_road_left else 0.0)
    self._road_right_filter.update(1.0 if shown and ui_state.vision_road_right else 0.0)

  def _draw(self, texture: rl.Texture, x: int, y: int, filter_: FirstOrderFilter, color: rl.Color) -> None:
    if filter_.x > 0.01:
      tinted = rl.Color(color.r, color.g, color.b, int(color.a * filter_.x))
      rl.draw_texture_ex(texture, rl.Vector2(x, y), 0.0, 1.0, tinted)

  def render(self, rect: rl.Rectangle) -> None:
    if not ui_state.blindspot:
      return

    BLIND_SPOT_MARGIN_X = 20  # Distance from edge of screen
    BLIND_SPOT_Y_OFFSET = 100  # Distance from top of screen
    y = int(rect.y + BLIND_SPOT_Y_OFFSET)
    left_x = int(rect.x + BLIND_SPOT_MARGIN_X)
    right_x = int(rect.x + rect.width - BLIND_SPOT_MARGIN_X - self._txt_blind_spot_right.width)

    self._draw_side(self._txt_blind_spot_left, left_x, y, self._car_left_filter, self._vasm_left_filter)
    self._draw_side(self._txt_blind_spot_right, right_x, y, self._car_right_filter, self._vasm_right_filter)
    self._draw_front(rect, y)
    self._draw_road(rect, y)

  def _draw_road(self, rect: rl.Rectangle, y: int) -> None:
    height = self._txt_blind_spot_left.height
    top = y + height + ROAD_GAP
    for filter_, x in ((self._road_left_filter, rect.x), (self._road_right_filter, rect.x + rect.width - FRONT_BAR_WIDTH)):
      if filter_.x > 0.01:
        bar = rl.Rectangle(x, top, FRONT_BAR_WIDTH, height)
        rl.draw_rectangle_rounded(bar, 0.5, 8, rl.Color(ROAD_COLOR.r, ROAD_COLOR.g, ROAD_COLOR.b,
                                                        int(255 * FRONT_ALPHA * filter_.x)))

  def _draw_front(self, rect: rl.Rectangle, y: int) -> None:
    # Unmirrored front view: display-left is the front-left corner.
    height = self._txt_blind_spot_left.height
    for filter_, x in ((self._front_left_filter, rect.x), (self._front_right_filter, rect.x + rect.width - FRONT_BAR_WIDTH)):
      if filter_.x > 0.01:
        bar = rl.Rectangle(x, y, FRONT_BAR_WIDTH, height)
        rl.draw_rectangle_rounded(bar, 0.5, 8, rl.Color(FRONT_COLOR.r, FRONT_COLOR.g, FRONT_COLOR.b,
                                                       int(255 * FRONT_ALPHA * filter_.x)))

  def _draw_side(self, texture: rl.Texture, x: int, y: int, car: FirstOrderFilter, vasm: FirstOrderFilter) -> None:
    if vasm.x > 0.01:
      halo = rl.Rectangle(x - BUFFER_PAD, y - BUFFER_PAD, texture.width + 2 * BUFFER_PAD, texture.height + 2 * BUFFER_PAD)
      rl.draw_rectangle_rounded(halo, 0.3, 8, rl.Color(VASM_COLOR.r, VASM_COLOR.g, VASM_COLOR.b,
                                                      int(255 * VASM_BUFFER_ALPHA * vasm.x)))
    # The car's amber icon only. V-ASM is the blue halo alone, with no icon.
    self._draw(texture, x, y, car, CAR_COLOR)
