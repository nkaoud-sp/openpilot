"""Reads speed limit signs while driving and publishes the last one, for the screen only. It never controls the car.

Runs at the lowest priority on the little cores and uses neither the DSP nor the GPU.
"""

import math
import os
import signal
import threading
import time

from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.sign_reader.limit import SpeedLimit
from openpilot.starpilot.sign_reader.memory import Position, RoadMemory, accurate, saved_limits
from openpilot.starpilot.sign_reader.network import SignNetworks, crop_strip, lift, prepare_strip
from openpilot.starpilot.spot_monitor.runtime import front_client_factory, receive_cabin
from openpilot.starpilot.vision_cpu import LITTLE_CORES

KEY = "ReadSpeedSigns"
INTERVAL_SECONDS = 0.15  # A sign can be read for about half a second.
CLOSER_SECONDS = 0.1  # Between looks once something may be a sign, for as long as it stays in view.
MAYBE = 0.1  # How sure of a number a reading must be for that.
STAY_SECONDS = 0.6
STANDING = 1.0  # m/s. Nothing new to read while we stand.
MOST_BUSY = 0.4  # Share of the time spent looking. On a slower day the looks come further apart.
MOST_BUSY_CLOSER = 0.6  # The same while something may be a sign.
FAILURE_SECONDS = 5.0


class SignReader:
  def __init__(self, messages, client_factory, publish, *, networks_factory=SignNetworks, prepare=prepare_strip, clock=time.monotonic,
               memory=None):
    self.messages, self.client_factory, self.publish = messages, client_factory, publish
    self.networks_factory, self.prepare, self.clock = networks_factory, prepare, clock
    self.networks = self.client = None
    self.memory = memory
    self.limit = SpeedLimit()
    self.next_look = 0.0
    self.closer_until = 0.0
    self.last_frame = -1
    self.position: Position | None = None
    self.shown, self.remembered, self.ignored_kph = 0, False, 0  # As last published.
    self.dismissals, self.dismissed = 0, 0

  def tick(self) -> None:
    self.messages.update(0)
    if self.messages.updated["speedSignTouch"]:
      touch = self.messages["speedSignTouch"]
      self.touch(touch.limitKph, touch.ignored, touch.forget)
    now = self.clock()
    if now < self.next_look:
      return
    car = self.messages["carState"]
    if not self.messages.valid["carState"]:
      self.next_look = now + INTERVAL_SECONDS
      return
    speed, sightings = float(car.vEgo), []
    # Our own motion sensor: most cars do not report how fast they turn. Upside down or not, only the size of the turn counts.
    turning = self.messages["deviceMotion"].angularVelocityDevice
    yaw_rate = float(turning.z) if self.messages.valid["deviceMotion"] and turning.valid else 0.0
    if speed > STANDING:
      if self.networks is None:
        self.networks = self.networks_factory()
      if self.client is None:
        self.client = self.client_factory()
      if not self.client.is_connected() and not self.client.connect(False):
        self.next_look = now + INTERVAL_SECONDS
        return
      frame = receive_cabin(self.client)
      if frame is None or frame.frame_id == self.last_frame:
        return  # The next one is on its way.
      self.last_frame = frame.frame_id
      sightings = self.networks(lift(self.prepare(crop_strip(frame.y, frame.uv))))
    self.position = self._position()
    limit = self.limit.update(now, sightings, speed, yaw_rate, self._angles(), accurate(self.position), self._ignored_here)
    limit, remembered = self._with_memory(now, speed, limit)
    seconds = self.clock() - now
    if any(seen.sure >= MAYBE for seen in sightings):
      self.closer_until = now + STAY_SECONDS
    interval, busy = (CLOSER_SECONDS, MOST_BUSY_CLOSER) if now < self.closer_until else (INTERVAL_SECONDS, MOST_BUSY)
    self.next_look = now + max(interval, seconds / busy)
    self.shown, self.remembered, self.ignored_kph = limit, remembered, self._ignored_sign(limit, remembered)
    self.publish(limit, self.limit.meters, seconds, sightings, remembered, (self.limit.steady_limit, self.limit.steady_signs),
                 (self.ignored_kph, self.dismissals, self.dismissed))

  def _angles(self) -> tuple[float, float] | None:
    calibration = self.messages["extrinsicsCalibration"]
    if not self.messages.seen["extrinsicsCalibration"] or str(calibration.calStatus) != "calibrated" or len(calibration.rpyCalib) != 3:
      return None
    return float(calibration.rpyCalib[1]), float(calibration.rpyCalib[2])

  def _position(self) -> Position | None:
    if self.memory is None:
      return None
    place = self.messages["gpsLocationSP"]
    if self.messages.valid["gpsLocationSP"] and self.messages.alive["gpsLocationSP"] and place.fused and \
       place.gpsOK and math.isfinite(place.bearingDeg):  # Without satellites we may be in a tunnel, under a road with saved limits.
      return Position(place.latitude, place.longitude, math.radians(place.bearingDeg), place.horizontalAccuracy)
    return None

  def _ignored_here(self, limit: int) -> bool:
    return self.memory is not None and self.memory.ignores(self.position, limit)

  def _ignored_sign(self, limit: int, remembered: bool) -> int:
    """The ignored sign that would apply here, 0 for none."""
    if self.limit.ignored is not None:
      return self.limit.ignored.limit
    if self.memory is None or not self.memory.ignored.limit:
      return 0
    meters = self.memory.here.meters if remembered else self.limit.meters
    return self.memory.ignored.limit if not limit or self.memory.ignored.meters < meters else 0

  def touch(self, limit: int, ignored: bool, forget: bool) -> None:
    """The driver touched this sign: ignore it, or no longer, or delete what is saved of it."""
    if not limit or limit != (self.ignored_kph if ignored else self.shown):
      return  # It changed in that moment.
    remembered = self.limit.ignored is None if ignored else self.remembered
    passed = None if remembered else self.limit.ignored if ignored else self.limit.current
    places = (passed.place if passed is not None else None, self.position)
    if not ignored and (remembered or (passed is not None and passed.steady)):
      self.dismissals, self.dismissed = self.dismissals + 1, limit
    if passed is not None:
      (self.limit.forget if forget else self.limit.use if ignored else self.limit.ignore)(passed)
    if self.memory is not None:
      if forget:
        self.memory.forget(limit, places, ignored)
      else:
        (self.memory.use if ignored else self.memory.ignore)(limit, places)
    self.next_look = 0.0

  def _with_memory(self, now: float, speed: float, limit: int) -> tuple[int, bool]:
    if self.memory is None:
      return limit, False
    try:
      shown, remembered = self.memory.update(now, self.position, speed, limit if self.limit.steady else 0, self.limit.meters)
      return (shown, remembered) if shown else (limit, False)
    except Exception:  # Such as a full disk. Reading signs goes on without it.
      cloudlog.exception("speed limit memory")
      self.memory = None
      return limit, False

  def failed(self) -> None:
    self.client = None
    self.limit = SpeedLimit()
    self.closer_until = 0.0
    self.next_look = self.clock() + FAILURE_SECONDS


def main() -> None:
  os.nice(max(0, 19 - os.getpriority(os.PRIO_PROCESS, 0)))
  set_core_affinity(list(LITTLE_CORES))
  from openpilot.cereal import messaging
  from openpilot.cereal.visionipc import VisionStreamType
  from msgq.visionipc import VisionIpcClient

  stop = threading.Event()
  for number in (signal.SIGINT, signal.SIGTERM):
    signal.signal(number, lambda _signal, _frame: stop.set())
  publisher = messaging.PubMaster(["speedSignState"])

  def publish(limit, meters, seconds, sightings, remembered, steady, ignored):
    message = messaging.new_message("speedSignState", valid=True)
    state = message.speedSignState
    state.limitKph, state.metersSinceSign, state.lookMilliseconds, state.remembered = limit, meters, 1000 * seconds, remembered
    state.steadyKph, state.steadySigns = steady
    state.ignoredKph, state.dismissals, state.dismissedKph = ignored
    for wire, seen in zip(state.init("sightings", len(sightings)), sightings, strict=True):
      wire.limitKph, wire.confidence, wire.x, wire.y, wire.size = seen.limit, seen.sure, seen.x, seen.y, seen.size
    publisher.send("speedSignState", message)

  try:
    memory = RoadMemory(saved_limits())
  except OSError:
    cloudlog.exception("speed limit memory")
    memory = None
  messages = messaging.SubMaster(["carState", "deviceMotion", "gpsLocationSP", "extrinsicsCalibration", "speedSignTouch"])
  reader = SignReader(messages, lambda: front_client_factory(VisionIpcClient, VisionStreamType), publish, memory=memory)
  while not stop.is_set():
    try:
      reader.tick()
    except Exception:
      cloudlog.exception("speed sign reader")
      reader.failed()
    stop.wait(0.02)
  if reader.memory is not None:
    reader.memory.save(time.monotonic())


def enabled(params: Params) -> bool:
  return params.get_bool(KEY)


if __name__ == "__main__":
  main()
