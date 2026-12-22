"""V-ASM warning and debug state for the onroad UI. Reads only; never writes settings or controls."""
import time

from openpilot.starpilot.spot_monitor.clock import clock_pair_ns
from openpilot.starpilot.spot_monitor.observation import ObservationReader
from openpilot.starpilot.spot_monitor.preferences import read_preferences

REFRESH_NS = 1_000_000_000
CAR_BSM = "car"
VISION_ASM = "vasm"


def indicator_source(car_blindspot: bool, vasm_warning: bool) -> str | None:
  """Which warning source drives a side's indicator: the car's BSM wins, so its white icon is never mislabeled."""
  if car_blindspot:
    return CAR_BSM
  if vasm_warning:
    return VISION_ASM
  return None


class VASMState:
  def __init__(self):
    self._reader = ObservationReader()
    self._fingerprint = ""
    self._refresh_ns = -REFRESH_NS
    self.prefs_state = "not read"
    self.left = False  # Display-left side warning (camera right).
    self.right = False  # Display-right side warning (camera left).
    self.sides = {'left': None, 'right': None}  # Per-side readout: status, confidence, warning.
    self.status_lines: list[str] = []

  def _refresh_settings(self, params, now_ns: int) -> None:
    if now_ns - self._refresh_ns < REFRESH_NS:
      return
    self._refresh_ns = now_ns
    saved = read_preferences(params)
    if not (saved.readable and saved.valid):
      self.prefs_state, self._fingerprint = "invalid", ""
    elif not saved.preferences.enabled:
      self.prefs_state, self._fingerprint = "off", ""
    else:
      self.prefs_state, self._fingerprint = "on", saved.fingerprint

  @staticmethod
  def _process_state(sm) -> str:
    for proc in sm['managerState'].processes:
      if proc.name == 'vasm_monitor':
        if proc.running:
          return "running"
        return f"stopped (exit {proc.exitCode})" if proc.shouldBeRunning else "not onroad"
    return "missing"

  def update(self, params, sm, started: bool) -> None:
    self._refresh_settings(params, time.monotonic_ns())
    pair = clock_pair_ns()
    warning = None
    if pair is not None and started:
      now_mono_ns, now_boot_ns = pair
      kwargs = {'now_mono_ns': now_mono_ns, 'now_boot_ns': now_boot_ns, 'settings_fingerprint': self._fingerprint}
      if sm.updated['spotMonitorState']:
        event = _Adapter(sm)
        warning = self._reader.read(event, **kwargs)
      else:
        warning = self._reader.current_at(**kwargs)

    self.sides = {'left': warning.display_left if warning else None,
                  'right': warning.display_right if warning else None}
    self.left = bool(warning and warning.display_left.warning)
    self.right = bool(warning and warning.display_right.warning)

    if sm.seen['spotMonitorState']:
      age = time.monotonic() - sm.recv_time['spotMonitorState']
      observation = sm['spotMonitorState'].observation
      messages = f"last {age:.0f}s ago"
      runtime_line = f"runtime {observation.runtimeState} | seq {observation.sequence}"
    else:
      messages = "none received"
      runtime_line = "runtime no messages"
    process = self._process_state(sm)
    self.status_lines = [f"V-ASM setting {self.prefs_state} | process {process} | messages {messages}", runtime_line]


class _Adapter:
  """Presents the latest SubMaster message the way ObservationReader.read expects an event."""

  def __init__(self, sm):
    self.spotMonitorState = sm['spotMonitorState']
    self.valid = bool(sm.valid['spotMonitorState'])  # The wire message's own valid flag.
    self.logMonoTime = int(sm.logMonoTime['spotMonitorState'])

  def which(self) -> str:
    return 'spotMonitorState'
