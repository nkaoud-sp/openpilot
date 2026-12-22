"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import raylib_nb as rl

from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.selfdrive.ui.sunnypilot.vasm_state import CAR_BSM, VISION_ASM, indicator_source
from openpilot.system.ui.lib.application import gui_app
from openpilot.common.filter_simple import FirstOrderFilter

# Car BSM is amber; V-ASM camera warnings are blue so the source is obvious.
CAR_COLOR = rl.Color(255, 176, 0, 255)
VASM_COLOR = rl.Color(60, 150, 255, 255)
VASM_BUFFER_ALPHA = 0.3  # Solid blue halo behind the icon, so V-ASM shows whatever the icon's own colors are.
BUFFER_PAD = 14
WHITE = rl.Color(255, 255, 255, 255)


class BlindSpotIndicators:
  def __init__(self):
    self._txt_blind_spot_left: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128)
    self._txt_blind_spot_right: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128, flip_x=True)

    self._car_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._car_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._vasm_left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._vasm_right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)

  def update(self) -> None:
    CS = ui_state.sm['carState']
    left = indicator_source(CS.leftBlindspot, ui_state.vision_asm_left)
    right = indicator_source(CS.rightBlindspot, ui_state.vision_asm_right)

    self._car_left_filter.update(1.0 if left == CAR_BSM else 0.0)
    self._vasm_left_filter.update(1.0 if left == VISION_ASM else 0.0)
    self._car_right_filter.update(1.0 if right == CAR_BSM else 0.0)
    self._vasm_right_filter.update(1.0 if right == VISION_ASM else 0.0)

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

    self._draw(self._txt_blind_spot_left, left_x, y, self._car_left_filter, CAR_COLOR)
    self._draw_vasm(self._txt_blind_spot_left, left_x, y, self._vasm_left_filter)
    self._draw(self._txt_blind_spot_right, right_x, y, self._car_right_filter, CAR_COLOR)
    self._draw_vasm(self._txt_blind_spot_right, right_x, y, self._vasm_right_filter)

  def _draw_vasm(self, texture: rl.Texture, x: int, y: int, filter_: FirstOrderFilter) -> None:
    if filter_.x <= 0.01:
      return
    halo = rl.Rectangle(x - BUFFER_PAD, y - BUFFER_PAD, texture.width + 2 * BUFFER_PAD, texture.height + 2 * BUFFER_PAD)
    rl.draw_rectangle_rounded(halo, 0.3, 8, rl.Color(VASM_COLOR.r, VASM_COLOR.g, VASM_COLOR.b,
                                                    int(255 * VASM_BUFFER_ALPHA * filter_.x)))
    self._draw(texture, x, y, filter_, WHITE)
