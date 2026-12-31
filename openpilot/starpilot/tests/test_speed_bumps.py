import sys
import types
from types import SimpleNamespace as NS

import pytest

from openpilot.starpilot.speed_bumps import Bump, SpeedBumps


class Params(dict):
  get_bool = dict.get
  put = dict.__setitem__


class Drive:
  def __init__(self):
    self.params = Params(SpeedBumpAssist=True)
    self.assist = SpeedBumps(self.params)
    self.car = NS(vEgo=4., brakePressed=False, gasPressed=False, gearShifter="drive")
    self.place = NS(latitude=40., longitude=10., bearingDeg=0., fused=True, gpsOK=True, horizontalAccuracy=2., bearingAccuracyDeg=3.)
    self.motion = NS(accelerationDevice=NS(x=0., y=0., z=0., valid=True), orientationNED=NS(x=0., y=0., valid=True))
    self.raw = NS(acceleration=NS(v=[0., 0., 0.]))

    class Messages(dict):
      pass
    self.sm = Messages(carState=self.car, gpsLocationSP=self.place, deviceMotion=self.motion,
                       accelerometer=NS(accelerometer=self.raw))
    self.sm.alive = self.sm.valid = dict.fromkeys(self.sm, True)
    self.t = 0.

  def tick(self, north=0., z=0., brake=False, gas=False, speed=4.):
    self.place.latitude = 40 + north / 111195
    self.car.vEgo, self.car.brakePressed, self.car.gasPressed = speed, brake, gas
    self.motion.accelerationDevice.z = z
    self.raw.acceleration.v[2] = z + 9.8
    self.t += 0.05
    return self.assist.update(self.sm, self.t)

  def learn(self, brake=True, rebound=True, gas=True):
    self.tick(-5, brake=brake)
    self.tick(z=2)
    self.tick(0.2, z=-2 if rebound else 0)
    for _ in range(12):
      self.tick(1.)
    for _ in range(15):
      self.tick(5., gas=gas, speed=8.)


def test_manual_sequence_persists_position_and_crossing_speed_then_guides_next_pass():
  d = Drive()
  d.learn()
  assert d.params["LearnedSpeedBumps"] == [[40., 10., 0., 4.]]
  d.assist = SpeedBumps(d.params)
  far = d.tick(-100., speed=12.)
  assert far > d.tick(-50., speed=12.) > d.tick(-5., speed=8.) == 4.
  assert d.tick(0., z=2.) == 4.
  assert d.tick(2., z=-2.) == 4.
  for _ in range(20):
    cap = d.tick(5.)
  assert cap is None and not d.assist.visible
  assert len(d.params["LearnedSpeedBumps"]) == 1


@pytest.mark.parametrize("missing", ["brake", "rebound", "gas"])
def test_incomplete_sequence_does_not_learn(missing):
  d = Drive()
  d.learn(**{missing: False})
  assert "LearnedSpeedBumps" not in d.params


def test_approach_requires_direction_position_and_enabled_feature():
  d = Drive()
  d.params["LearnedSpeedBumps"] = [list(Bump(40., 10., 0., 3.))]
  d.place.bearingDeg = 180.
  assert d.tick(-15.) is None
  d.place.bearingDeg = 0.
  d.place.longitude += 0.0003
  assert d.tick(-15.) is None
  d.place.longitude = 10.
  d.place.horizontalAccuracy = 20.
  assert d.tick(-15.) is None
  d.place.horizontalAccuracy = 2.
  assert d.tick(-10.) == 3.
  assert d.tick(21.) is None
  d.params["SpeedBumpAssist"] = False
  d.t += 2
  assert d.tick(-25.) is None


def test_recording_saves_the_candidate_window_to_the_current_segment(tmp_path, monkeypatch):
  realdata = tmp_path / "realdata"
  segment = realdata / "route--0" / "route--0--0"
  segment.mkdir(parents=True)
  hardware = types.ModuleType("openpilot.common.hardware.hw")
  hardware.Paths = NS(log_root=lambda: str(realdata))
  monkeypatch.setitem(sys.modules, "openpilot.common.hardware.hw", hardware)
  recording = types.ModuleType("openpilot.starpilot.spot_monitor.recording")
  recording.exports_root = lambda: tmp_path / "vasm_recordings"
  monkeypatch.setitem(sys.modules, "openpilot.starpilot.spot_monitor.recording", recording)

  d = Drive()
  d.params["SpeedBumpLogRecording"] = True
  d.learn()
  for _ in range(200):
    d.tick(1.)

  event_file = next((tmp_path / "vasm_recordings" / "speed_bump_events").glob("*.json"))
  event = event_file.read_text().strip()
  assert '"bump":[40.0,10.0,0.0,4.0]' in event
  assert '"accepted":true' in event
  assert '"raw_az"' in event and '"gps_accuracy"' in event
  assert event.count('"vertical"') >= 100


def test_recording_keeps_a_rejected_brake_candidate(tmp_path, monkeypatch):
  recording = types.ModuleType("openpilot.starpilot.spot_monitor.recording")
  recording.exports_root = lambda: tmp_path / "vasm_recordings"
  monkeypatch.setitem(sys.modules, "openpilot.starpilot.spot_monitor.recording", recording)

  d = Drive()
  d.params["SpeedBumpLogRecording"] = True
  d.tick(-5, brake=True)
  for _ in range(200):
    d.tick(1.)

  event_file = next((tmp_path / "vasm_recordings" / "speed_bump_events").glob("*.json"))
  event = event_file.read_text()
  assert '"accepted":false' in event
  assert '"reason":"no_bump_jolt_or_invalid"' not in event


def test_tap_deletes_only_displayed_bump_and_prevents_relearning_after_restart():
  d = Drive()
  bump = Bump(40., 10., 0., 3.)
  other_way = bump._replace(heading=180.)
  d.params["LearnedSpeedBumps"] = [list(bump), list(other_way)]
  assert d.tick(-8.) == 3
  shown = d.assist.display_id
  d.params["DismissSpeedBump"] = "previous approach"
  assert d.tick(-7.) == 3
  d.params["DismissSpeedBump"] = shown
  assert d.tick(-6.) is None
  assert d.assist.deleted_id == shown
  d.assist = SpeedBumps(d.params)
  d.learn()
  assert d.tick(-7.) is None
  d.place.bearingDeg = 180.
  assert d.tick(7.) == 3
