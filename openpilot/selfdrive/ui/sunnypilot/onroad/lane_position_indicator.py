"""On-road lane count/current-lane indicator."""
import raylib_nb as rl

from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.lane_position import LanePositionEstimator

_SQ = 27
_SQ_GAP = 6
_BORDER = 3
_INNER_PAD = 9
_BOTTOM_ANCHOR = 0.75
_BOTTOM_MARGIN = 16

_BG = rl.Color(0, 0, 0, 130)
_FILL_FG = rl.Color(255, 255, 255, 255)
_EMPTY_FG = rl.Color(255, 255, 255, 100)
_CONF_COLORS = {
  "high": rl.Color(0, 200, 90, 255),
  "medium": rl.Color(255, 180, 0, 255),
  "low": rl.Color(255, 70, 70, 255),
  "unknown": rl.Color(150, 150, 150, 255),
}


class LanePositionIndicator:
  def __init__(self):
    self._alpha = 0.0
    self._estimator = LanePositionEstimator()

  def _update_alpha(self, visible: bool):
    self._alpha = min(1.0, self._alpha + 0.1) if visible else max(0.0, self._alpha - 0.05)

  def draw(self, sm, rect: rl.Rectangle):
    if not ui_state.lane_position_indicator:
      self._alpha = 0.0
      return
    current, total, confidence = self._estimator.update(sm["modelV2"])
    self._update_alpha(total > 0)
    if self._alpha > 0.0 and total > 0:
      self._render(rect, current, total, confidence)

  def _render(self, rect: rl.Rectangle, current: int, total: int, confidence: str):
    def fade(color: rl.Color) -> rl.Color:
      return rl.Color(color.r, color.g, color.b, int(color.a * self._alpha))

    squares_w = total * _SQ + (total - 1) * _SQ_GAP
    panel_w = squares_w + 2 * (_INNER_PAD + _BORDER)
    panel_h = _SQ + 2 * (_INNER_PAD + _BORDER)
    x = rect.x + (rect.width - panel_w) / 2
    y = rect.y + rect.height * _BOTTOM_ANCHOR - _BOTTOM_MARGIN - panel_h
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, panel_w, panel_h), 0.25, 8, fade(_BG))
    rl.draw_rectangle_rounded_lines_ex(rl.Rectangle(x, y, panel_w, panel_h), 0.25, 8, _BORDER,
                                       fade(_CONF_COLORS.get(confidence, _CONF_COLORS["unknown"])))

    sq_y = y + _BORDER + _INNER_PAD
    sq_x0 = x + _BORDER + _INNER_PAD
    for i in range(total):
      square = rl.Rectangle(sq_x0 + i * (_SQ + _SQ_GAP), sq_y, _SQ, _SQ)
      if i + 1 == current:
        rl.draw_rectangle_rounded(square, 0.2, 6, fade(_FILL_FG))
      else:
        rl.draw_rectangle_rounded_lines_ex(square, 0.2, 6, 2, fade(_EMPTY_FG))
