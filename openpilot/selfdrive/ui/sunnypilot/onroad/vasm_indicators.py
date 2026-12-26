"""V-ASM confidence labels and debug status. Icons are drawn by the blind-spot indicator, not here."""
import raylib_nb as rl

from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached

MARGIN_X = 20
LABEL_Y_OFFSET = 236  # Just below the blind-spot icons, which end near y=228.
LABEL_SIZE = 36
FRONT_LABEL_Y_OFFSET = LABEL_Y_OFFSET + LABEL_SIZE + 10  # Front wide camera readout, under the cabin labels.
STATUS_SIZE = 26
STATUS_Y_OFFSET = 420
STATUS_LINE_GAP = 40
RECORDING_Y_OFFSET = STATUS_Y_OFFSET + 4 * STATUS_LINE_GAP  # Under the four status lines.
RED = rl.Color(255, 70, 70, 255)
PAD_X = 8
PAD_Y = 4
BACKDROP = rl.Color(0, 0, 0, 190)
GREY = rl.Color(200, 200, 200, 170)
WHITE = rl.Color(255, 255, 255, 235)


class VASMIndicators:
  def __init__(self):
    self._font = gui_app.font(FontWeight.SEMI_BOLD)
    self._sides = {'left': None, 'right': None}
    self._front_sides = {'left': None, 'right': None}
    self._road_sides = {'left': None, 'right': None}
    self._show_confidence = True
    self._show_debug = True
    self._recording = False
    self._status_lines: list[str] = []

  def update(self, vasm) -> None:
    """Copy the latest V-ASM state for drawing; `vasm` is ui_state.vasm."""
    self._sides = dict(vasm.sides)
    self._front_sides = dict(vasm.front_sides)
    self._road_sides = dict(vasm.road_sides)
    self._show_confidence = vasm.show_confidence
    self._show_debug = vasm.show_debug
    self._recording = vasm.recording
    self._status_lines = list(vasm.status_lines)

  def _draw_text(self, text: str, size: int, pos: tuple[float, float], color: rl.Color) -> None:
    width = measure_text_cached(self._font, text, size).x
    rl.draw_rectangle(int(pos[0] - PAD_X), int(pos[1] - PAD_Y), int(width + 2 * PAD_X), int(size + 2 * PAD_Y), BACKDROP)
    rl.draw_text_ex(self._font, text, rl.Vector2(*pos), size, 0, color)

  def _draw_label(self, side: str, pos: tuple[float, float], right_edge: float | None = None, *, prefix_tag: str = '') -> None:
    prefix = prefix_tag + ('L' if side == 'left' else 'R')
    state = {'': self._sides, 'F': self._front_sides, 'N': self._road_sides}[prefix_tag][side]
    if state is None or state.status == 'unknown':
      text, color = f"{prefix} --", GREY
    else:
      text = f"{prefix} {state.confidence:.2f}"
      color = WHITE if state.warning else GREY
    width = measure_text_cached(self._font, text, LABEL_SIZE).x
    x = pos[0] if right_edge is None else right_edge - width
    self._draw_text(text, LABEL_SIZE, (x, pos[1]), color)

  def render(self, rect: rl.Rectangle) -> None:
    if self._recording:
      self._draw_text("REC V-ASM", LABEL_SIZE, (rect.x + MARGIN_X, rect.y + RECORDING_Y_OFFSET), RED)
    if self._show_confidence:
      self._render_labels(rect)
    if self._show_debug:
      for i, line in enumerate(self._status_lines):
        self._draw_text(line, STATUS_SIZE, (rect.x + MARGIN_X, rect.y + STATUS_Y_OFFSET + i * STATUS_LINE_GAP), WHITE)

  def _render_labels(self, rect: rl.Rectangle) -> None:
    label_y = rect.y + LABEL_Y_OFFSET
    self._draw_label('left', (rect.x + MARGIN_X, label_y))
    self._draw_label('right', (0, label_y), right_edge=rect.x + rect.width - MARGIN_X)
    front_y = rect.y + FRONT_LABEL_Y_OFFSET
    self._draw_label('left', (rect.x + MARGIN_X, front_y), prefix_tag='F')
    self._draw_label('right', (0, front_y), right_edge=rect.x + rect.width - MARGIN_X, prefix_tag='F')
    road_y = front_y + LABEL_SIZE + 10  # Narrow road camera readout, under the front labels.
    self._draw_label('left', (rect.x + MARGIN_X, road_y), prefix_tag='N')
    self._draw_label('right', (0, road_y), right_edge=rect.x + rect.width - MARGIN_X, prefix_tag='N')
