"""Learn directional bump locations from manual crossings and supply a cruise ceiling on later passes."""
import math
import json
import logging
from pathlib import Path
import uuid
from statistics import median
from typing import NamedTuple

NO_GPS_SECONDS = 60.  # A cold start can take most of this.


class Bump(NamedTuple):
  lat: float
  lon: float
  heading: float  # degrees
  speed: float  # median crossing speed, m/s


def offsets(place, bump):
  north = (bump.lat - place.latitude) * 111195
  east = (bump.lon - place.longitude) * 111195 * math.cos(math.radians(place.latitude))
  angle = math.radians(bump.heading)
  return north * math.cos(angle) + east * math.sin(angle), east * math.cos(angle) - north * math.sin(angle)


def aligned(place, bump):
  return abs((place.bearingDeg - bump.heading + 180) % 360 - 180) <= 20


class SpeedBumps:
  def __init__(self, params):
    self.params = params
    self.enabled = self.visible = False
    self.bumps = None
    self.next_poll = 0.
    self.recording_enabled = False
    self.last = None
    self.active = self.passed = None
    self.display_id = self.deleted_id = ""
    self.displayed = None
    self.last_motion = None
    self.no_gps = False
    self.last_gps = None
    self.crossing = False
    self.capture = None
    self.recording_samples = []
    self.was_brake = False
    self.rejection_reason = "awaiting_bump"
    self.reset_learning()

  def reset_learning(self):
    self.braked = self.jolt = self.last_jolt = -math.inf
    self.first = None
    self.speeds = []
    self.low = self.high = 0.
    self.gas_after = False
    self.was_gas = False
    self.samples = []

  def save(self, bump):
    for i, old in enumerate(self.bumps):
      if abs((old.heading - bump.heading + 180) % 360 - 180) < 20:
        north = (old.lat - bump.lat) * 111195
        east = (old.lon - bump.lon) * 111195 * math.cos(math.radians(bump.lat))
        if math.hypot(north, east) <= 10:
          if old.speed == 0:  # A deleted bump stays muted in this direction.
            return
          self.bumps[i] = bump
          break
    else:
      self.bumps.append(bump)
    self.bumps = self.bumps[-512:]
    self.params.put("LearnedSpeedBumps", list(map(list, self.bumps)))
    self.active, self.passed = None, bump
    if self.capture is not None:
      self.capture["accepted"] = True
      self.capture["bump"] = list(bump)

  def _event_path(self) -> Path | None:
    try:
      from openpilot.starpilot.spot_monitor.recording import exports_root
      from openpilot.starpilot.speed_bump_export import route_prefix
      prefix = route_prefix(self.params.get("CurrentRoute")) or "speed_bump_"
      return Path(exports_root()) / "speed_bump_events" / f"{prefix}{uuid.uuid4().hex}.json"
    except OSError:
      return None

  def _write_event_log(self, complete: bool) -> None:
    if self.capture is None:
      return
    path = self.capture.get("path") or self._event_path()
    self.capture["path"] = path
    if path is None:
      return
    try:
      path.parent.mkdir(parents=True, exist_ok=True)
      event = {
        "complete": complete,
        "accepted": self.capture["accepted"],
        "reason": "accepted" if self.capture["accepted"] else self.rejection_reason,
        "bump": self.capture.get("bump"),
        "brake_time": self.capture["brake_time"],
        "jolt_time": self.capture.get("jolt_time"),
        "gas_time": self.capture.get("gas_time"),
        "samples": self.capture["pre"] + self.capture["post"],
      }
      partial = path.with_suffix(".partial")
      partial.write_text(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
      partial.replace(path)
    except OSError:
      logging.exception("Could not write speed bump diagnostic %s", path)

  def _finish_event_log(self, force: bool = False) -> None:
    if self.capture is None or (not force and len(self.capture["post"]) < 200):
      return
    self._write_event_log(complete=True)
    self.capture = None

  def learn(self, t, place, speed, brake, gas, z):
    if not 0.8 <= speed <= 14:
      self.rejection_reason = "speed_out_of_range"
      self.reset_learning()
      return
    if brake and self.first is None:
      self.braked = t
    if self.first is None:
      if gas:
        self.rejection_reason = "accelerator_before_bump"
        self.reset_learning()
      elif t - self.braked < 6 and abs(z) >= 1.4:
        self.first = Bump(place.latitude, place.longitude, place.bearingDeg, speed)
        self.jolt = t
        self.rejection_reason = "awaiting_accelerator"
        if self.capture is not None:
          self.capture["jolt_time"] = t
      else:
        return
    if self.first is None:
      return
    if t - self.jolt > 5 or not aligned(place, self.first):
      self.rejection_reason = "bump_timeout_or_direction_changed"
      self.reset_learning()
      return
    if self.jolt == t or (abs(z) >= 0.65 and t - self.last_jolt < 0.8):
      self.last_jolt = t
      self.low, self.high = min(self.low, z), max(self.high, z)
    if t - self.last_jolt <= 0.25:
      self.speeds.append(speed)
    if gas and not self.was_gas and not brake and t > self.jolt and self.low < -0.65 and self.high > 0.65:
      self.gas_after = True
      self.rejection_reason = "settling_after_accelerator"
      if self.capture is not None:
        self.capture["gas_time"] = t
    self.was_gas = gas
    if self.gas_after and t - self.last_jolt >= 0.8:
      self.save(self.first._replace(speed=median(self.speeds)))
      self.reset_learning()

  def approach(self, t, place, speed, z):
    if self.passed and math.hypot(*offsets(place, self.passed)) > 45:
      self.passed = None
    if self.active is None:
      nearest = math.inf
      for bump in self.bumps:
        if bump.speed == 0 or bump == self.passed or not aligned(place, bump):
          continue
        ahead, across = offsets(place, bump)
        lookahead = min(350, max(25, 3 * speed + max(0., speed**2 - bump.speed**2) / 0.8))
        if abs(across) <= 6 and 0 <= ahead <= lookahead and ahead < nearest:
          self.active, nearest = bump, ahead
      self.crossing = False
      self.last_motion = None
    if not self.active:
      return None
    ahead, across = offsets(place, self.active)
    if abs(across) > 10 or not aligned(place, self.active):
      self.active = None
      return None
    if abs(ahead) <= 12 and abs(z) >= 1.4:
      self.crossing = True
    if self.crossing and ahead >= -20 and abs(z) >= 0.65:
      self.last_motion = t
    settled = self.last_motion is not None and t - self.last_motion >= 0.8
    if (not self.crossing and ahead < -20) or (ahead < -4 and settled):
      self.passed, self.active = self.active, None
      return None
    return math.sqrt(self.active.speed**2 + 0.8 * max(0., ahead - 2 * speed - 5))

  def check_gps(self, sm, t):
    # Any fix counts, also one too coarse to learn from: before the car first moves there is no heading yet.
    place = sm["gpsLocationSP"]
    received = sm.valid["gpsLocationSP"] and sm.alive["gpsLocationSP"] and (place.gpsOK or place.fused)
    if not self.enabled or received or self.last_gps is None:
      self.last_gps = t
    self.no_gps = t - self.last_gps >= NO_GPS_SECONDS

  def update(self, sm, t):
    self.visible = False
    if t >= self.next_poll:
      self.enabled = self.params.get_bool("SpeedBumpAssist")
      self.recording_enabled = self.params.get_bool("SpeedBumpLogRecording")
      self.next_poll = t + 1
    self.check_gps(sm, t)
    if not self.enabled and not self.recording_enabled:
      self.last = self.active = None
      self.reset_learning()
      self.capture = None
      self.recording_samples.clear()
      self.was_brake = False
      return None
    if self.bumps is None:
      self.bumps = []
      saved = self.params.get("LearnedSpeedBumps")
      for row in saved[-512:] if isinstance(saved, list) else ():
        if isinstance(row, list) and len(row) == 4 and all(type(v) in (float, int) and math.isfinite(v) for v in row):
          b = Bump(*row)
          if abs(b.lat) <= 90 and abs(b.lon) <= 180 and 0 <= b.heading <= 360 and (b.speed == 0 or 0.8 <= b.speed <= 14):
            self.bumps.append(b)
    if self.display_id and self.params.get("DismissSpeedBump") == self.display_id and self.displayed in self.bumps:
      index = self.bumps.index(self.displayed)
      self.bumps[index] = self.displayed._replace(speed=0.)
      self.params.put("LearnedSpeedBumps", list(map(list, self.bumps)))
      self.deleted_id, self.display_id = self.display_id, ""
      self.active = self.displayed = None
      self.reset_learning()
    cs, place, motion = sm["carState"], sm["gpsLocationSP"], sm["deviceMotion"]
    a, r = motion.accelerationDevice, motion.orientationNED
    car_valid = sm.valid["carState"] and sm.alive["carState"] and math.isfinite(cs.vEgo)
    motion_valid = (sm.valid["deviceMotion"] and sm.alive["deviceMotion"] and a.valid and r.valid and
                    all(map(math.isfinite, (a.x, a.y, a.z, r.x, r.y))))
    gps_valid = (sm.valid["gpsLocationSP"] and sm.alive["gpsLocationSP"] and place.fused and
                 0 < place.horizontalAccuracy <= 15 and 0 <= place.bearingAccuracyDeg <= 20 and
                 all(map(math.isfinite, (place.latitude, place.longitude, place.bearingDeg))))
    reason = None
    if not self.enabled:
      reason = "assist_disabled"
    elif not car_valid or cs.gearShifter in ("reverse", "park", "neutral"):
      reason = "invalid_car_state_or_gear"
    elif not gps_valid:
      reason = "invalid_gps"
    elif not motion_valid:
      reason = "invalid_motion"
    # Project device acceleration onto the vertical NED axis using device roll and pitch.
    z = (-math.sin(r.y) * a.x + math.cos(r.y) * (math.sin(r.x) * a.y + math.cos(r.x) * a.z)) if motion_valid else None
    if self.recording_enabled:
      raw = [None, None, None]
      if sm.valid["accelerometer"] and sm.alive["accelerometer"]:
        vector = sm["accelerometer"].acceleration.v
        if len(vector) == 3:
          raw = list(vector)
      sample = {"t": t, "lat": place.latitude, "lon": place.longitude, "heading": place.bearingDeg,
                           "speed": cs.vEgo, "brake": cs.brakePressed, "gas": cs.gasPressed,
                           "gps_accuracy": place.horizontalAccuracy, "bearing_accuracy": place.bearingAccuracyDeg,
                           "raw_ax": raw[0], "raw_ay": raw[1], "raw_az": raw[2],
                           "ax": a.x, "ay": a.y, "az": a.z, "roll": r.x, "pitch": r.y, "vertical": z,
                           "car_valid": car_valid, "gps_valid": gps_valid, "motion_valid": motion_valid, "gate": reason}
      sample = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in sample.items()}
      self.recording_samples.append(sample)
      self.recording_samples = self.recording_samples[-200:]
      if car_valid and cs.brakePressed and not self.was_brake and cs.vEgo >= 0.8:
        if self.capture is not None:
          self.rejection_reason = "superseded_by_new_brake"
          self._finish_event_log(force=True)
        self.rejection_reason = reason or "brake_candidate"
        self.capture = {"pre": list(self.recording_samples), "post": [], "accepted": False,
                        "bump": None, "brake_time": t, "jolt_time": None, "gas_time": None}
        self._write_event_log(complete=False)
      if self.capture is not None:
        self.capture["post"].append(sample)
        self._finish_event_log()
    else:
      self.samples.clear()
      self.recording_samples.clear()
      self.capture = None
    self.was_brake = self.recording_enabled and car_valid and cs.brakePressed
    if reason:
      self.last = self.active = None
      self.rejection_reason = reason
      self.reset_learning()
      return None
    if self.last is None or not 0 < t - self.last < 0.25:
      self.active = None
      self.reset_learning()
    self.last = t
    self.learn(t, place, cs.vEgo, cs.brakePressed, cs.gasPressed, z)
    cap = self.approach(t, place, cs.vEgo, z)
    if self.active != self.displayed:
      self.displayed = self.active
      self.display_id = uuid.uuid4().hex if self.active else ""
    self.visible = cap is not None
    return cap
