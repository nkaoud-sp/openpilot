"""Reads speed limit signs while driving and publishes the last one, for the screen only. It never controls the car.

Runs at the lowest priority on the little cores and uses neither the DSP nor the GPU.
"""

import math
import os
import signal
import threading
import time
import uuid

from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.sign_reader.limit import SpeedLimit
from openpilot.starpilot.sign_reader.memory import Position, RoadMemory, saved_limits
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
               memory=None, params=None):
    self.messages, self.client_factory, self.publish = messages, client_factory, publish
    self.networks_factory, self.prepare, self.clock = networks_factory, prepare, clock
    self.networks = self.client = None
    self.params = params
    self.display_key = None
    self.display_id = self.dismissed_id = ""
    self.dismissed_kph = 0
    self.memory = memory
    self.limit = SpeedLimit()
    self.next_look = 0.0
    self.closer_until = 0.0
    self.last_frame = -1

  def tick(self) -> None:
    self.messages.update(0)
    now = self.clock()
    if now < self.next_look:
      return
    if self._handle_dismissal():
      self.publish(0, self.limit.meters, 0.0, [], False, (self.limit.steady_limit, self.limit.steady_signs))
      self.next_look = now + INTERVAL_SECONDS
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
    limit = self.limit.update(now, sightings, speed, yaw_rate)
    current = self.limit.current
    if self.memory is not None and current is not None:
      if current.source != getattr(self.memory, "source", ""):
        self.memory.anchor = None
      self.memory.source = current.source
    limit, remembered = self._with_memory(now, speed, limit)
    anchor = getattr(self.memory, "anchor", None)
    source = (anchor.source if anchor else "") if remembered else current.source if current else ""
    key = (limit, remembered, source) if limit else None
    if key != self.display_key:
      self.display_key = key
      self.display_id = uuid.uuid4().hex if key else ""
    seconds = self.clock() - now
    if any(seen.sure >= MAYBE for seen in sightings):
      self.closer_until = now + STAY_SECONDS
    interval, busy = (CLOSER_SECONDS, MOST_BUSY_CLOSER) if now < self.closer_until else (INTERVAL_SECONDS, MOST_BUSY)
    self.next_look = now + max(interval, seconds / busy)
    self.publish(limit, self.limit.meters, seconds, sightings, remembered, (self.limit.steady_limit, self.limit.steady_signs))

  def _handle_dismissal(self) -> bool:
    if self.params is None or not self.display_id:
      return False
    request = self.params.get("DismissSpeedSign")
    if request != self.display_id:
      return False
    limit, remembered, source = self.display_key
    if self.memory is not None and (remembered or self.limit.steady):
      self.memory.forget(limit, source)
    if self.limit.limit == limit:
      self.limit.limit = 0
      self.limit.steady = False
      if self.limit.current is not None:
        self.limit.current.dismissed = True
    if self.limit.steady_limit == limit:
      self.limit.steady_limit = 0
    self.dismissed_id, self.dismissed_kph = request, limit
    self.display_key, self.display_id = None, ""
    return True

  def _with_memory(self, now: float, speed: float, limit: int) -> tuple[int, bool]:
    if self.memory is None:
      return limit, False
    place, position = self.messages["gpsLocationSP"], None
    if self.messages.valid["gpsLocationSP"] and self.messages.alive["gpsLocationSP"] and place.fused and math.isfinite(place.bearingDeg):
      position = Position(place.latitude, place.longitude, math.radians(place.bearingDeg), place.horizontalAccuracy)
    try:
      shown, remembered = self.memory.update(now, position, speed, limit if self.limit.steady else 0, self.limit.meters)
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

  def publish(limit, meters, seconds, sightings, remembered, steady):
    message = messaging.new_message("speedSignState", valid=True)
    state = message.speedSignState
    state.limitKph, state.metersSinceSign, state.lookMilliseconds, state.remembered = limit, meters, 1000 * seconds, remembered
    state.displayId, state.dismissedId, state.dismissedKph = reader.display_id, reader.dismissed_id, reader.dismissed_kph
    state.steadyKph, state.steadySigns = steady
    for wire, seen in zip(state.init("sightings", len(sightings)), sightings, strict=True):
      wire.limitKph, wire.confidence, wire.x, wire.y, wire.size = seen.limit, seen.sure, seen.x, seen.y, seen.size
    publisher.send("speedSignState", message)

  try:
    memory = RoadMemory(saved_limits())
  except OSError:
    cloudlog.exception("speed limit memory")
    memory = None
  messages = messaging.SubMaster(["carState", "deviceMotion", "gpsLocationSP"])
  reader = SignReader(messages, lambda: front_client_factory(VisionIpcClient, VisionStreamType), publish, memory=memory, params=Params())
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
