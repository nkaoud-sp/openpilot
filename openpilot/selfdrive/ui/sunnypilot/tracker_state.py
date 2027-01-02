"""V-Tracker's warnings, cars and status for the onroad UI. Reads only."""
import time

from openpilot.selfdrive.ui.sunnypilot.vasm_state import MessageEvent, process_state
from openpilot.starpilot.spot_monitor.clock import clock_pair_ns
from openpilot.starpilot.spot_monitor.observation import ObservationReader
from openpilot.starpilot.spot_monitor.recording import KEY as RECORDING_KEY
from openpilot.starpilot.spot_monitor.tracker_settings import (FINGERPRINT, HIDE_CARS_KEY, HIDE_STATUS_KEY, HIDE_TRACKER_CONFIDENCE_KEY,
                                                               enabled, shown)

REFRESH_NS = 1_000_000_000
SHOWN_TEXT = 130  # Errors can be long.
CARS_TTL_S = 0.5  # Tracked cars move: older positions are not shown.


class TrackerState:
  def __init__(self):
    self._reader = ObservationReader()
    self._refresh_ns = -REFRESH_NS
    self.on = False
    self.recording = False  # Of the cameras, for building and testing. Works with the tracker off too.
    self.show_cars = self.show_confidence = self.show_status = True
    self.left = self.right = False  # Blind-spot warnings, as seen by the driver.
    self.sides = {'left': None, 'right': None}  # Status, confidence and warning.
    self.cars: list = []  # In the lanes beside ours.
    self.status_lines: list[str] = []

  def _refresh_settings(self, params, now_ns: int) -> None:
    if now_ns - self._refresh_ns < REFRESH_NS:
      return
    self._refresh_ns = now_ns
    self.on = enabled(params)
    self.recording = params.get_bool(RECORDING_KEY)
    self.show_cars = shown(params, HIDE_CARS_KEY)
    self.show_confidence = shown(params, HIDE_TRACKER_CONFIDENCE_KEY)
    self.show_status = shown(params, HIDE_STATUS_KEY)

  def update(self, params, sm, started: bool) -> None:
    self._refresh_settings(params, time.monotonic_ns())
    pair = clock_pair_ns()
    warning = None
    if pair is not None and started and self.on:
      kwargs = {'now_mono_ns': pair[0], 'now_boot_ns': pair[1], 'settings_fingerprint': FINGERPRINT}
      warning = self._reader.read(MessageEvent(sm), **kwargs) if sm.updated['spotMonitorState'] else self._reader.current_at(**kwargs)
    self.sides = {'left': warning.display_left if warning else None, 'right': warning.display_right if warning else None}
    self.left = bool(warning and warning.display_left.warning)
    self.right = bool(warning and warning.display_right.warning)

    message = sm['spotMonitorState']
    age = time.monotonic() - sm.recv_time['spotMonitorState']
    fresh = warning is not None and warning.session_id and sm.valid['spotMonitorState'] and message.tracking and age <= CARS_TTL_S
    self.cars = list(message.trackedCars) if fresh else []

    self.status_lines = []
    if self.on:
      seen = sm.seen['spotMonitorState']
      self.status_lines = [f"V-Tracker on | process {process_state(sm, 'v_tracker')} | messages {f'last {age:.0f}s ago' if seen else 'none received'}"]
      if seen:
        self.status_lines.append(f"{message.observation.runtimeState[:SHOWN_TEXT]} | seq {message.observation.sequence}")
