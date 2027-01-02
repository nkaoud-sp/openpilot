"""V-ASM confidence labels and debug status. Icons are drawn by the blind-spot indicator, not here."""
import raylib_nb as rl

from openpilot.selfdrive.ui.sunnypilot.onroad.readouts import Readouts


class VASMIndicators(Readouts):
  def __init__(self):
    super().__init__()
    self._rows: tuple[tuple[str, dict], ...] = ()
    self._status_lines: list[str] = []

  def update(self, vasm) -> None:
    """Copy the latest V-ASM state for drawing; `vasm` is ui_state.vasm. Nothing shows while V-ASM is off."""
    # Cabin, then the front wide camera, then the narrow road camera.
    self._rows = (('', vasm.sides), ('F', vasm.front_sides), ('N', vasm.road_sides)) if vasm.on and vasm.show_confidence else ()
    self._status_lines = list(vasm.status_lines) if vasm.on and vasm.show_debug else []

  def render(self, rect: rl.Rectangle) -> None:
    for row, (prefix, sides) in enumerate(self._rows):
      self.draw_confidence(rect, sides, row=row, prefix=prefix)
    self.draw_status(rect, self._status_lines)
