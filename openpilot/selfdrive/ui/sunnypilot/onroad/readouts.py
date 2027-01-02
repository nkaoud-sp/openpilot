"""The small confidence labels and status lines that V-ASM and V-Tracker draw on the driving screen."""
import raylib_nb as rl

from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached

MARGIN_X = 20
LABEL_Y_OFFSET = 236  # Just below the blind-spot icons, which end near y=228.
LABEL_SIZE = 36
STATUS_SIZE = 26
STATUS_Y_OFFSET = 420
STATUS_LINE_GAP = 40
PAD_X = 8
PAD_Y = 4
BACKDROP = rl.Color(0, 0, 0, 190)
GREY = rl.Color(200, 200, 200, 170)
WHITE = rl.Color(255, 255, 255, 235)


class Readouts:
  def __init__(self):
    self._font = gui_app.font(FontWeight.SEMI_BOLD)

  def draw_text(self, text: str, size: int, pos: tuple[float, float], color: rl.Color = WHITE) -> None:
    width = measure_text_cached(self._font, text, size).x
    rl.draw_rectangle(int(pos[0] - PAD_X), int(pos[1] - PAD_Y), int(width + 2 * PAD_X), int(size + 2 * PAD_Y), BACKDROP)
    rl.draw_text_ex(self._font, text, rl.Vector2(*pos), size, 0, color)

  def draw_confidence(self, rect: rl.Rectangle, sides: dict, *, row: int = 0, prefix: str = '') -> None:
    """One camera's left and right confidence at the screen's edges; `row` 0 is the highest."""
    y = rect.y + LABEL_Y_OFFSET + row * (LABEL_SIZE + 10)
    for side, letter in (('left', 'L'), ('right', 'R')):
      state = sides[side]
      known = state is not None and state.status != 'unknown'
      text = f"{prefix}{letter} " + (f"{state.confidence:.2f}" if known else "--")
      x = rect.x + MARGIN_X
      if side == 'right':
        x = rect.x + rect.width - MARGIN_X - measure_text_cached(self._font, text, LABEL_SIZE).x
      self.draw_text(text, LABEL_SIZE, (x, y), WHITE if known and state.warning else GREY)

  def draw_status(self, rect: rl.Rectangle, lines: list[str]) -> None:
    for i, line in enumerate(lines):
      self.draw_text(line, STATUS_SIZE, (rect.x + MARGIN_X, rect.y + STATUS_Y_OFFSET + i * STATUS_LINE_GAP))
