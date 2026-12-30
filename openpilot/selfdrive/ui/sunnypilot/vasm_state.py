"""V-ASM warning and debug state for the onroad UI. Reads only; never writes settings or controls."""
import time

from openpilot.starpilot.spot_monitor.clock import clock_pair_ns
from openpilot.starpilot.spot_monitor.display import confidence_shown, debug_shown, feeds_shown, indicators_shown
from openpilot.starpilot.spot_monitor.observation import ObservationReader
from openpilot.starpilot.spot_monitor.preferences import read_preferences
from openpilot.starpilot.spot_monitor.recording import KEY as RECORDING_KEY

REFRESH_NS = 1_000_000_000
SHOWN_TEXT = 130  # Errors can be long.
CARS_TTL_S = 0.5  # Tracked cars move: older positions are not shown.


class VASMState:
  def __init__(self):
    self._reader = ObservationReader("observation")  # Cabin lane.
    self._front_reader = ObservationReader("wideObservation")  # Front wide road lane.
    self._road_reader = ObservationReader("roadObservation")  # Main narrow road lane.
    self._fingerprint = ""
    self._refresh_ns = -REFRESH_NS
    self.prefs_state = "not read"
    self.left = False  # Display-left side warning (camera right).
    self.right = False  # Display-right side warning (camera left).
    self.sides = {'left': None, 'right': None}  # Per-side readout: status, confidence, warning.
    self.front_left = False  # Front wide view is unmirrored: display-left is camera-left.
    self.front_right = False
    self.front_sides = {'left': None, 'right': None}
    self.road_left = False
    self.road_right = False
    self.road_sides = {'left': None, 'right': None}
    self.cars: list = []  # Followed by the car tracker, in the lanes beside ours.
    self.status_lines: list[str] = []
    self.recording = False  # A V-ASM test recording is running.
    self.show_edge_bars = True
    self.show_confidence = True
    self.show_debug = True  # Status lines.
    self.show_feeds = False  # Live detection feeds (opt-in).
    self.regions = {'cabin': None, 'front': None, 'road': None}  # Saved detection windows per camera.

  def _refresh_settings(self, params, now_ns: int) -> None:
    if now_ns - self._refresh_ns < REFRESH_NS:
      return
    self._refresh_ns = now_ns
    self.recording = params.get_bool(RECORDING_KEY)
    self.show_edge_bars = indicators_shown(params)
    self.show_confidence = confidence_shown(params)
    self.show_debug = debug_shown(params)
    self.show_feeds = feeds_shown(params)
    saved = read_preferences(params)
    prefs = saved.preferences if saved.readable and saved.valid else None
    self.regions = {lane: prefs.regions(lane) if prefs else None for lane in ('cabin', 'front', 'road')}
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
    warning = front = road = None
    if pair is not None and started:
      now_mono_ns, now_boot_ns = pair
      kwargs = {'now_mono_ns': now_mono_ns, 'now_boot_ns': now_boot_ns, 'settings_fingerprint': self._fingerprint}
      if sm.updated['spotMonitorState']:
        event = _Adapter(sm)
        warning = self._reader.read(event, **kwargs)
        front = self._front_reader.read(event, **kwargs)
        road = self._road_reader.read(event, **kwargs)
      else:
        warning = self._reader.current_at(**kwargs)
        front = self._front_reader.current_at(**kwargs)
        road = self._road_reader.current_at(**kwargs)

    self.sides = {'left': warning.display_left if warning else None,
                  'right': warning.display_right if warning else None}
    self.left = bool(warning and warning.display_left.warning)
    self.right = bool(warning and warning.display_right.warning)
    self.front_sides = {'left': front.display_left if front else None,
                        'right': front.display_right if front else None}
    self.front_left = bool(front and front.display_left.warning)
    self.front_right = bool(front and front.display_right.warning)
    self.road_sides = {'left': road.display_left if road else None,
                       'right': road.display_right if road else None}
    self.road_left = bool(road and road.display_left.warning)
    self.road_right = bool(road and road.display_right.warning)

    self.cars = []
    if warning is not None and warning.session_id and sm.valid['spotMonitorState'] and sm['spotMonitorState'].tracking and \
       time.monotonic() - sm.recv_time['spotMonitorState'] <= CARS_TTL_S:
      self.cars = list(sm['spotMonitorState'].trackedCars)

    if sm.seen['spotMonitorState']:
      age = time.monotonic() - sm.recv_time['spotMonitorState']
      observation = sm['spotMonitorState'].observation
      messages = f"last {age:.0f}s ago"
      runtime_line = f"cabin {observation.runtimeState[:SHOWN_TEXT]} | seq {observation.sequence}"
      front_observation = sm['spotMonitorState'].wideObservation
      front_line = f"front {front_observation.runtimeState} | seq {front_observation.sequence}"
      road_observation = sm['spotMonitorState'].roadObservation
      road_line = f"road {road_observation.runtimeState} | seq {road_observation.sequence}"
    else:
      messages = "none received"
      runtime_line = "cabin no messages"
      front_line = "front no messages"
      road_line = "road no messages"
    process = self._process_state(sm)
    self.status_lines = [f"V-ASM setting {self.prefs_state} | process {process} | messages {messages}",
                         runtime_line, front_line, road_line]


class _Adapter:
  """Presents the latest SubMaster message the way ObservationReader.read expects an event."""

  def __init__(self, sm):
    self.spotMonitorState = sm['spotMonitorState']
    self.valid = bool(sm.valid['spotMonitorState'])  # The wire message's own valid flag.
    self.logMonoTime = int(sm.logMonoTime['spotMonitorState'])

  def which(self) -> str:
    return 'spotMonitorState'
