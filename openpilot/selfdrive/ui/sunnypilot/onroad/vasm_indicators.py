"""Visual adjacent-spot (V-ASM) onroad warnings, drawn only from validated observations."""
from types import SimpleNamespace

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.starpilot.spot_monitor.clock import clock_pair_ns
from openpilot.starpilot.spot_monitor.observation import ObservationReader
from openpilot.starpilot.spot_monitor.preferences import read_preferences
from openpilot.system.ui.lib.application import gui_app

MARGIN_X = 20
Y_OFFSET = 260  # Below the OEM blind-spot icon so the two never overlap.
FINGERPRINT_REFRESH_NS = 1_000_000_000


class VASMIndicators:
  def __init__(self):
    self._params = Params()
    self._reader = ObservationReader()
    self._fingerprint = ""
    self._fingerprint_read_ns = -FINGERPRINT_REFRESH_NS
    self._warning = None
    self._left_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._right_filter = FirstOrderFilter(0, 0.15, 1 / gui_app.target_fps)
    self._tex_left: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128)
    self._tex_right: rl.Texture = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 108, 128, flip_x=True)

  def _refresh_fingerprint(self, now_mono_ns: int) -> None:
    if now_mono_ns - self._fingerprint_read_ns < FINGERPRINT_REFRESH_NS:
      return
    self._fingerprint_read_ns = now_mono_ns
    saved = read_preferences(self._params)
    enabled = saved.readable and saved.valid and saved.preferences.enabled
    self._fingerprint = saved.fingerprint if enabled else ""

  def update(self) -> None:
    pair = clock_pair_ns()
    if pair is None or not ui_state.started:
      self._warning = None
    else:
      now_mono_ns, now_boot_ns = pair
      self._refresh_fingerprint(now_mono_ns)
      sm = ui_state.sm
      kwargs = {'now_mono_ns': now_mono_ns, 'now_boot_ns': now_boot_ns, 'settings_fingerprint': self._fingerprint}
      if sm.updated['spotMonitorState']:
        event = SimpleNamespace(which=lambda: 'spotMonitorState', spotMonitorState=sm['spotMonitorState'])
        self._warning = self._reader.read(event, **kwargs)
      else:
        self._warning = self._reader.current_at(**kwargs)

    left = bool(self._warning and self._warning.display_left.warning)
    right = bool(self._warning and self._warning.display_right.warning)
    self._left_filter.update(1.0 if left else 0.0)
    self._right_filter.update(1.0 if right else 0.0)

  def render(self, rect: rl.Rectangle) -> None:
    if self._left_filter.x > 0.01:
      pos = (int(rect.x + MARGIN_X), int(rect.y + Y_OFFSET))
      color = rl.Color(255, 255, 255, int(255 * self._left_filter.x))
      rl.draw_texture_ex(self._tex_left, rl.Vector2(*pos), 0.0, 1.0, color)

    if self._right_filter.x > 0.01:
      pos = (int(rect.x + rect.width - MARGIN_X - self._tex_right.width), int(rect.y + Y_OFFSET))
      color = rl.Color(255, 255, 255, int(255 * self._right_filter.x))
      rl.draw_texture_ex(self._tex_right, rl.Vector2(*pos), 0.0, 1.0, color)
