"""The car tracker, live: an optional mode of the V-ASM process that replaces its per-window models on the DSP.

Every 150 ms it looks at the four side windows of the cabin and wide road cameras, follows cars from one camera to
the other (side_tracker.py), and publishes a warning while one of them is in a blind spot. It uses the cameras, our own
speed and the driving model's lane lines (from the cameras too), never the car's blind-spot sensors. Display only, through V-ASM's message and warnings.
"""

from collections.abc import Callable
import os
import signal
import threading
import time
from typing import Any
import uuid

from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.drive_state.forward import vision_drive_ready
from openpilot.starpilot.spot_monitor.clock import clock_pair_ns
from openpilot.starpilot.spot_monitor.preferences import SavedPreferences, read_preferences
from openpilot.starpilot.spot_monitor.runtime import (FRAME_RETRY_SECONDS, HEALTH_INTERVAL_NS, HEARTBEAT_NS,
                                                      MODEL_RETRY_NS, RESUME_SKEW_NS, SETTINGS_REFRESH_NS, SOURCE_TTL_NS,
                                                      START_SLACK_NS, TICK_SECONDS, InvalidCabinFrame, Observation, TrackedCar,
                                                      SpotMonitorPublisher, busy_percent, cabin_client_factory,
                                                      front_client_factory, receive_cabin)
from openpilot.starpilot.spot_monitor.side_bars import SideBars, in_our_lane
from openpilot.starpilot.spot_monitor.side_lanes import POINTS, UNKNOWN, Road, RoadReader
from openpilot.starpilot.spot_monitor.side_tracker import CAMERA_SIDES, VIEWS, SideTracker, from_box
from openpilot.starpilot.spot_monitor.tracker_inference import MODEL_SHA256, TrackerInference, crop_window
from openpilot.starpilot.vision_cpu import LITTLE_CORES

CAMERAS = ("cabin", "wide")
INTERVAL_NS = 150_000_000  # Every third frame. A look took 138 ms or more at 100 ms, and on recorded drives nothing was lost.
MAX_CAMERA_SKEW_NS = 30_000_000  # Both pictures of one look; the cameras run in step at 20 Hz.

LANES_TTL_NS = 500_000_000  # Older lane lines are not used.


class TrackerRuntime:
  def __init__(self, params: Any, messages: Any, client_factories: dict[str, Callable[[], Any]], emit: Callable[[Observation], None], *,
               inference_factory: Callable[[], Any] = TrackerInference, mono_clock: Callable[[], int] = time.monotonic_ns,
               pair_clock: Callable[[], tuple[int, int] | None] = clock_pair_ns):
    self.params, self.messages, self.client_factories, self.emit = params, messages, client_factories, emit
    self.inference_factory, self.mono_clock, self.pair_clock = inference_factory, mono_clock, pair_clock
    self.saved = SavedPreferences(None, True, True)
    self.settings_read_ns = -SETTINGS_REFRESH_NS
    self.inference: Any = None
    self.last_model_attempt_ns = -MODEL_RETRY_NS
    self.session, self.sequence = uuid.uuid4().hex, 0
    self.status, self.runtime_state = "disabled", "tracker: starting"
    self.last_emit_ns, self.last_log_ns = 0, -HEALTH_INTERVAL_NS
    self.camera_after_boot_ns = 0
    self.last_started_ns = 0
    self.waiting_for_frame = False
    self._forget()

  def _forget(self) -> None:
    self.clients: dict[str, Any] = {}
    self.looks: dict[str, tuple[int, int, dict]] = {}  # Camera -> end of frame, frame id, window crops.
    self.trackers = {side: SideTracker(views) for side, views in VIEWS.items()}
    self.bars = {side: SideBars() for side in VIEWS}
    self.road_readers = {side: RoadReader(side) for side in VIEWS}
    self.roads, self.lanes_eof_ns = dict.fromkeys(VIEWS, UNKNOWN), 0
    self.clock_offset_ns: int | None = None
    self.last_eof_boot_ns, self.last_frame_id = 0, -1

  def _send(self, now_ns: int, boot_ns: int = 0, eof_ns: int = 0, frame_id: int = 0, warnings=(False, False), confidence=(0.0, 0.0), cars=()) -> None:
    source_ns = eof_ns - (boot_ns - now_ns) if eof_ns else 0
    self.emit(Observation(self.session, self.sequence, self.status, self.saved.fingerprint, MODEL_SHA256 if self.inference else "",
                          now_ns, boot_ns, eof_ns, frame_id, "", *warnings, *confidence, frame_id, frame_id, eof_ns, eof_ns,
                          source_ns, source_ns, self.runtime_state, cars=tuple(cars)))
    self.last_emit_ns = now_ns

  def _reset(self, status: str, reason: str) -> None:
    """Drop every car and warning. The screen's status line says why."""
    now_ns = self.mono_clock()
    self.runtime_state = f"tracker {status}: {reason[:400]}"  # Recordings keep it all.
    if status == self.status and not self.clients:
      return
    cloudlog.event("vasm.tracker", status=status, reason=reason)
    pair = self.pair_clock()
    if pair is not None:
      self.camera_after_boot_ns = pair[1]
    self._forget()
    self.status, self.session, self.sequence = status, uuid.uuid4().hex, 0
    self._send(now_ns)

  def heartbeat(self) -> None:
    now_ns = self.mono_clock()
    if now_ns - self.last_emit_ns >= HEARTBEAT_NS:
      self.sequence += 1
      status, self.status = self.status, "running" if self.status == "valid" else self.status
      self._send(now_ns)
      self.status = status

  def _ready(self, now_ns: int) -> bool:
    if now_ns - self.settings_read_ns >= SETTINGS_REFRESH_NS:
      self.settings_read_ns = now_ns
      saved = read_preferences(self.params)
      if saved != self.saved:
        self.saved = saved
        self._reset("disabled", "settings changed")
    if not (self.saved.readable and self.saved.valid and self.saved.preferences.enabled):
      self._reset("disabled", "V-ASM is off")
      return False
    if not vision_drive_ready(self.messages, now_ns):
      self._reset("unavailable", "vehicle or device state")
      return False
    if self.inference is None:
      if now_ns - self.last_model_attempt_ns < MODEL_RETRY_NS:
        return False
      self.last_model_attempt_ns = now_ns
      try:
        self.inference = self.inference_factory()
      except Exception as error:
        self._reset("unavailable", f"model load ({error})")
      return False  # Loading takes a while; start from fresh messages and frames.
    return True

  def _look(self) -> bool:
    """Take each camera's newest frame. True once both show the same moment."""
    for camera in CAMERAS:
      if camera not in self.clients:
        self.clients[camera] = self.client_factories[camera]()
      client = self.clients[camera]
      if not client.is_connected() and not client.connect(False):
        self.runtime_state = f"tracker: waiting for the {camera} camera"
        return False
      frame = receive_cabin(client)
      if frame is not None:
        # Copied at once: the camera reuses its buffer.
        crops = {(c, side): crop_window(frame.y, frame.uv, c, side) for sides in CAMERA_SIDES.values() for c, side in sides.items() if c == camera}
        self.looks[camera] = (frame.eof_boot_ns, frame.frame_id, crops)
    return len(self.looks) == len(CAMERAS) and abs(self.looks["cabin"][0] - self.looks["wide"][0]) <= MAX_CAMERA_SKEW_NS and \
           self.looks["cabin"][0] > self.last_eof_boot_ns

  def _read_roads(self, eof_ns: int, speed: float) -> dict[str, Road]:
    """Both sides of the road at about this moment, or nothing known: the tracker then goes by distance alone."""
    model = self.messages["modelV2"]
    model_eof_ns = model.timestampEof
    if abs(eof_ns - model_eof_ns) > LANES_TTL_NS or min(len(model.laneLines), len(model.laneLineProbs)) < 4 or \
       min(len(model.roadEdges), len(model.roadEdgeStds)) < 2:
      return dict.fromkeys(VIEWS, UNKNOWN)
    if model_eof_ns != self.lanes_eof_ns:
      if not 0 < model_eof_ns - self.lanes_eof_ns <= LANES_TTL_NS:  # Not seen for a while: the road may have changed.
        for reader in self.road_readers.values():
          reader.reset()
        self.lanes_eof_ns = model_eof_ns
      dt, self.lanes_eof_ns = (model_eof_ns - self.lanes_eof_ns) / 1e9, model_eof_ns
      lines, edges = ([[line.y[i] for i in POINTS] for line in found] for found in (model.laneLines, model.roadEdges))
      self.roads = {side: reader.update(dt, speed, lines, model.laneLineProbs, edges, model.roadEdgeStds) for side, reader in self.road_readers.items()}
    return self.roads

  def tick(self) -> None:
    self.waiting_for_frame = False
    self.messages.update(0)
    now_ns = self.mono_clock()
    try:
      if not self._ready(now_ns) or (self.last_started_ns and now_ns - self.last_started_ns < INTERVAL_NS - START_SLACK_NS):
        return
      if not self._look():
        self.waiting_for_frame = True
        return
      eof_ns, frame_id, _ = self.looks["cabin"]
      crops = {key: crop for _, _, found in self.looks.values() for key, crop in found.items()}
      self.looks = {}
      before = self.pair_clock()
      if before is None:
        self._reset("stale", "clock")
        return
      offset_ns = before[1] - before[0]
      if not 0 <= before[1] - eof_ns <= SOURCE_TTL_NS or eof_ns <= self.camera_after_boot_ns:
        return  # An old frame from before a reset or a pause; the next one is on its way.
      if frame_id <= self.last_frame_id or (self.clock_offset_ns is not None and abs(offset_ns - self.clock_offset_ns) > RESUME_SKEW_NS):
        self._reset("stale", "camera or clock restarted")
        return
      self.clock_offset_ns, self.last_eof_boot_ns, self.last_frame_id = offset_ns, eof_ns, frame_id
      self.last_started_ns = now_ns
      speed = float(self.messages["carState"].vEgo)
      try:
        boxes = self.inference(crops)
      except Exception as error:
        self.inference.close()
        self.inference = None
        self._reset("unavailable", f"inference ({error})")
        return
      roads = self._read_roads(eof_ns, speed)
      warnings, confidence, lanes, cars = [], [], [], []
      for side, cameras in CAMERA_SIDES.items():  # Left, then right, as seen by the driver.
        found = {camera: [from_box(box, camera, side) for box in boxes[camera, window]] for camera, window in cameras.items()}
        tracks = self.trackers[side].step(eof_ns / 1e9, found, speed, roads[side])
        beside = [track.trust for track in tracks if track.blind_spot and track.in_traffic(speed)]
        warnings.append(bool(beside))
        moving = [track for track in tracks if track.trusted and track.in_traffic(speed)]
        near = [TrackedCar(track.id, side == "left", float(track.state[0]), float(track.state[2]), track.blind_spot,
                           min(float(track.trust), 1.0), track.kind)
                for track in moving if track.lane == "next"]
        shown = self.bars[side].update(eof_ns / 1e9, [car for car in near if not in_our_lane(car, roads[side].own_at(car.ahead))])
        lanes.append(f"{side[0].upper()} {len(shown)} next {len(moving) - len(near)} further")
        cars += shown
        confidence.append(min(max(beside, default=0.0), 1.0))
      after = self.pair_clock()
      if after is None or abs(after[1] - after[0] - offset_ns) > RESUME_SKEW_NS:
        self._reset("stale", "clock changed")
        return
      duration_ns = after[0] - before[0]
      if after[1] - eof_ns > SOURCE_TTL_NS:
        self._reset("stale", f"too slow, {duration_ns / 1e6:.0f} ms a look")
        return
      self.status = "valid"
      self.sequence += 1
      self.runtime_state = f"tracker valid, {duration_ns / 1e6:.0f} ms a look, busy {busy_percent(duration_ns, INTERVAL_NS)}% | {' | '.join(lanes)}"
      self._send(after[0], after[1], eof_ns, frame_id, warnings, confidence, cars)
      if now_ns - self.last_log_ns >= HEALTH_INTERVAL_NS:
        self.last_log_ns = now_ns
        cloudlog.event("vasm.tracker", status="valid", look_ms=duration_ns / 1e6, frame_age_ms=(after[1] - eof_ns) / 1e6)
    except InvalidCabinFrame as error:
      self._reset("unavailable", f"camera frame ({error})")
    except Exception as error:
      cloudlog.exception("vasm tracker")
      self._reset("unavailable", str(error))

  def close(self) -> None:
    self._reset("disabled", "stopped")
    if self.inference is not None:
      self.inference.close()
      self.inference = None


def main() -> None:
  os.nice(max(0, 10 - os.getpriority(os.PRIO_PROCESS, 0)))
  set_core_affinity(list(LITTLE_CORES))
  from openpilot.cereal import messaging
  from openpilot.cereal.visionipc import VisionStreamType
  from msgq.visionipc import VisionIpcClient

  stop = threading.Event()
  for number in (signal.SIGINT, signal.SIGTERM):
    signal.signal(number, lambda _signal, _frame: stop.set())
  messages = messaging.SubMaster(["deviceState", "carState", "modelV2"])
  publisher = SpotMonitorPublisher(messaging.PubMaster(["spotMonitorState"]))
  runtime = TrackerRuntime(Params(), messages, {"cabin": lambda: cabin_client_factory(VisionIpcClient, VisionStreamType),
                                                "wide": lambda: front_client_factory(VisionIpcClient, VisionStreamType)}, publisher.publish)
  try:
    while not stop.is_set():
      started = time.monotonic()
      runtime.tick()
      runtime.heartbeat()
      stop.wait(FRAME_RETRY_SECONDS if runtime.waiting_for_frame else max(0.0, TICK_SECONDS - (time.monotonic() - started)))
  finally:
    runtime.close()
