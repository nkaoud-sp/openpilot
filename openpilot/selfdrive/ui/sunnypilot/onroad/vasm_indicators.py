"""Visual adjacent-spot (V-ASM) onroad readout and warnings; warnings come only from validated observations."""
import time
from types import SimpleNamespace

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.starpilot.spot_monitor.clock import clock_pair_ns
from openpilot.starpilot.spot_monitor.observation import ObservationReader
from openpilot.starpilot.spot_monitor.preferences import read_preferences
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached

MARGIN_X = 20
Y_OFFSET = 260  # Below the OEM blind-spot icon so the two never overlap.
LABEL_SIZE = 36
LABEL_GAP = 4
STATUS_SIZE = 26
STATUS_Y_OFFSET = 420
STATUS_LINE_GAP = 40
REFRESH_NS = 1_000_000_000
GREY = rl.Color(200, 200, 200, 170)
BACKDROP = rl.Color(0, 0, 0, 190)
PAD_X = 8
PAD_Y = 4
WHITE = rl.Color(255, 255, 255, 235)


class VASMIndicators:
  def __init__(self):
    self._params = Params()
    self._reader = ObservationReader()
    self._fingerprint = ""
    self._refresh_ns = -REFRESH_NS
    self._prefs_state = "not read"
    self._warning = None
    self._sides = {'left': None, 'right': None}
    self._status_lines: list[str] = []
    self._left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._tex_left: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128)
    self._tex_right: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128, flip_x=True)
    self._font = gui_app.font(FontWeight.SEMI_BOLD)

  def _refresh_settings(self, now_ns: int) -> None:
    if now_ns - self._refresh_ns < REFRESH_NS:
      return
    self._refresh_ns = now_ns
    saved = read_preferences(self._params)
    if not (saved.readable and saved.valid):
      self._prefs_state, self._fingerprint = "invalid", ""
    elif not saved.preferences.enabled:
      self._prefs_state, self._fingerprint = "off", ""
    else:
      self._prefs_state, self._fingerprint = "on", saved.fingerprint

  def _process_state(self) -> str:
    for proc in ui_state.sm['managerState'].processes:
      if proc.name == 'vasm_monitor':
        if proc.running:
          return "running"
        return f"stopped (exit {proc.exitCode})" if proc.shouldBeRunning else "not onroad"
    return "missing"

  def update(self) -> None:
    self._refresh_settings(time.monotonic_ns())
    sm = ui_state.sm
    pair = clock_pair_ns()
    if pair is None or not ui_state.started:
      self._warning = None
    else:
      now_mono_ns, now_boot_ns = pair
      kwargs = {'now_mono_ns': now_mono_ns, 'now_boot_ns': now_boot_ns, 'settings_fingerprint': self._fingerprint}
      if sm.updated['spotMonitorState']:
        event = SimpleNamespace(which=lambda: 'spotMonitorState', spotMonitorState=sm['spotMonitorState'])
        self._warning = self._reader.read(event, **kwargs)
      else:
        self._warning = self._reader.current_at(**kwargs)

    self._sides = {'left': self._warning.display_left if self._warning else None,
                   'right': self._warning.display_right if self._warning else None}
    process = self._process_state()
    if sm.seen['spotMonitorState']:
      age = time.monotonic() - sm.recv_time['spotMonitorState']
      observation = sm['spotMonitorState'].observation
      messages = f"last {age:.0f}s ago"
      runtime_line = f"runtime {observation.runtimeState} | seq {observation.sequence}"
    else:
      messages = "none received"
      runtime_line = "runtime no messages"
    self._status_lines = [f"V-ASM setting {self._prefs_state} | process {process} | messages {messages}", runtime_line]

    left = bool(self._warning and self._warning.display_left.warning)
    right = bool(self._warning and self._warning.display_right.warning)
    self._left_filter.update(1.0 if left else 0.0)
    self._right_filter.update(1.0 if right else 0.0)

  def _draw_text(self, text: str, size: int, pos: tuple[float, float], color: rl.Color) -> None:
    width = measure_text_cached(self._font, text, size).x
    rl.draw_rectangle(int(pos[0] - PAD_X), int(pos[1] - PAD_Y), int(width + 2 * PAD_X), int(size + 2 * PAD_Y), BACKDROP)
    rl.draw_text_ex(self._font, text, rl.Vector2(*pos), size, 0, color)

  def _draw_label(self, side: str, pos: tuple[float, float], right_edge: float | None = None) -> None:
    prefix = 'L' if side == 'left' else 'R'
    state = self._sides[side]
    if state is None or state.status == 'unknown':
      text, color = f"{prefix} --", GREY
    else:
      text = f"{prefix} {state.confidence:.2f}"
      color = WHITE if state.warning else GREY
    width = measure_text_cached(self._font, text, LABEL_SIZE).x
    x = pos[0] if right_edge is None else right_edge - width
    self._draw_text(text, LABEL_SIZE, (x, pos[1]), color)

  def render(self, rect: rl.Rectangle) -> None:
    label_y = rect.y + Y_OFFSET + self._tex_left.height + LABEL_GAP
    self._draw_label('left', (rect.x + MARGIN_X, label_y))
    self._draw_label('right', (0, label_y), right_edge=rect.x + rect.width - MARGIN_X)
    for i, line in enumerate(self._status_lines):
      self._draw_text(line, STATUS_SIZE, (rect.x + MARGIN_X, rect.y + STATUS_Y_OFFSET + i * STATUS_LINE_GAP), WHITE)

    if self._left_filter.x > 0.01:
      pos = (int(rect.x + MARGIN_X), int(rect.y + Y_OFFSET))
      color = rl.Color(255, 255, 255, int(255 * self._left_filter.x))
      rl.draw_texture_ex(self._tex_left, rl.Vector2(*pos), 0.0, 1.0, color)

    if self._right_filter.x > 0.01:
      pos = (int(rect.x + rect.width - MARGIN_X - self._tex_right.width), int(rect.y + Y_OFFSET))
      color = rl.Color(255, 255, 255, int(255 * self._right_filter.x))
      rl.draw_texture_ex(self._tex_right, rl.Vector2(*pos), 0.0, 1.0, color)
