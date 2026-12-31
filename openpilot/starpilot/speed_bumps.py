"""Learn directional bump locations from manual crossings and supply a cruise ceiling on later passes."""
import math
import json
from pathlib import Path
import uuid
from statistics import median
from typing import NamedTuple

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
    self.last = None
    self.active = self.passed = None
    self.display_id = self.deleted_id = ""
    self.displayed = None
    self.last_motion = None
    self.crossing = False
    self.pending_event = None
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
    if self.params.get_bool("SpeedBumpLogRecording"):
      self.pending_event = {"bump": list(bump), "samples": list(self.samples), "post": []}

  @staticmethod
  def _event_path() -> Path | None:
    from openpilot.common.hardware.hw import Paths

    root = Path(Paths.log_root().rstrip("/"))
    try:
      segments = [segment for route in root.iterdir() if route.is_dir()
                  for segment in route.iterdir() if segment.is_dir() and segment.name.rpartition("--")[2].isdigit()]
      return max(segments, key=lambda path: path.stat().st_mtime) / "speed_bump_events.jsonl" if segments else None
    except OSError:
      return None

  def _finish_event_log(self) -> None:
    if self.pending_event is None or len(self.pending_event["post"]) < 100:
      return
    path = self._event_path()
    if path is not None:
      try:
        path.parent.mkdir(parents=True, exist_ok=True)
        event = {"bump": self.pending_event["bump"], "samples": self.pending_event["samples"] + self.pending_event["post"]}
        with path.open("a") as file:
          file.write(json.dumps(event, separators=(",", ":")) + "\n")
      except OSError:
        pass
    self.pending_event = None

  def learn(self, t, place, speed, brake, gas, z):
    if not 0.8 <= speed <= 14:
      self.reset_learning()
      return
    if brake and self.first is None:
      self.braked = t
    if self.first is None:
      if gas:
        self.reset_learning()
      elif t - self.braked < 6 and abs(z) >= 1.4:
        self.first = Bump(place.latitude, place.longitude, place.bearingDeg, speed)
        self.jolt = t
      else:
        return
    if self.first is None:
      return
    if t - self.jolt > 5 or not aligned(place, self.first):
      self.reset_learning()
      return
    if self.jolt == t or (abs(z) >= 0.65 and t - self.last_jolt < 0.8):
      self.last_jolt = t
      self.low, self.high = min(self.low, z), max(self.high, z)
    if t - self.last_jolt <= 0.25:
      self.speeds.append(speed)
    if gas and not self.was_gas and not brake and t > self.jolt and self.low < -0.65 and self.high > 0.65:
      self.gas_after = True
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

  def update(self, sm, t):
    self.visible = False
    if t >= self.next_poll:
      self.enabled = self.params.get_bool("SpeedBumpAssist")
      self.next_poll = t + 1
    if not self.enabled:
      self.last = self.active = None
      self.reset_learning()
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
    valid = all(sm.valid[s] and sm.alive[s] for s in ("carState", "deviceMotion", "gpsLocationSP"))
    if not (valid and cs.gearShifter not in ("reverse", "park", "neutral") and place.fused and place.gpsOK and 0 < place.horizontalAccuracy <= 5 and
            0 <= place.bearingAccuracyDeg <= 15 and a.valid and r.valid and
            all(map(math.isfinite, (cs.vEgo, place.latitude, place.longitude, place.bearingDeg, a.x, a.y, a.z, r.x, r.y)))):
      self.last = self.active = None
      self.reset_learning()
      return None
    if self.last is None or not 0 < t - self.last < 0.25:
      self.active = None
      self.reset_learning()
    self.last = t
    # Project device acceleration onto the vertical NED axis using device roll and pitch.
    z = -math.sin(r.y) * a.x + math.cos(r.y) * (math.sin(r.x) * a.y + math.cos(r.x) * a.z)
    if self.params.get_bool("SpeedBumpLogRecording"):
      self.samples.append({"t": t, "lat": place.latitude, "lon": place.longitude, "heading": place.bearingDeg,
                           "speed": cs.vEgo, "brake": cs.brakePressed, "gas": cs.gasPressed,
                           "ax": a.x, "ay": a.y, "az": a.z, "roll": r.x, "pitch": r.y, "vertical": z})
      self.samples = self.samples[-200:]
      if self.pending_event is not None:
        self.pending_event["post"].append(self.samples[-1])
        self._finish_event_log()
    else:
      self.samples.clear()
    self.learn(t, place, cs.vEgo, cs.brakePressed, cs.gasPressed, z)
    cap = self.approach(t, place, cs.vEgo, z)
    if self.active != self.displayed:
      self.displayed = self.active
      self.display_id = uuid.uuid4().hex if self.active else ""
    self.visible = cap is not None
    return cap
