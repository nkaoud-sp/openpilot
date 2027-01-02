"""V-Tracker confidence labels and status, and the sign that the cameras are being recorded. The cars are in tracker_bars.py."""
import raylib_nb as rl

from openpilot.selfdrive.ui.sunnypilot.onroad.readouts import LABEL_SIZE, MARGIN_X, STATUS_LINE_GAP, STATUS_Y_OFFSET, Readouts

RECORDING_Y_OFFSET = STATUS_Y_OFFSET + 4 * STATUS_LINE_GAP  # Under the status lines; V-ASM has four.
RED = rl.Color(255, 70, 70, 255)


class TrackerIndicators(Readouts):
  def __init__(self):
    super().__init__()
    self._sides: dict | None = None
    self._status_lines: list[str] = []
    self._recording = False

  def update(self, tracker) -> None:
    """Copy the latest state for drawing; `tracker` is ui_state.tracker. Only the recording sign shows while it is off."""
    self._sides = tracker.sides if tracker.on and tracker.show_confidence else None
    self._status_lines = list(tracker.status_lines) if tracker.on and tracker.show_status else []
    self._recording = tracker.recording

  def render(self, rect: rl.Rectangle) -> None:
    if self._sides is not None:
      self.draw_confidence(rect, self._sides)
    self.draw_status(rect, self._status_lines)
    if self._recording:
      self.draw_text("REC CAMERAS", LABEL_SIZE, (rect.x + MARGIN_X, rect.y + RECORDING_Y_OFFSET), RED)
