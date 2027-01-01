import json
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
                       accelerometer=self.raw)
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
  d.place.bearingAccuracyDeg = 21.
  assert d.tick(-15.) is None
  d.place.bearingAccuracyDeg = 3.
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
  event = json.loads(event_file.read_text())
  assert event["bump"] == [40.0, 10.0, 0.0, 4.0]
  assert event["accepted"] is True
  assert event["samples"][-1]["raw_az"] is not None and "gps_accuracy" in event["samples"][-1]
  assert len(event["samples"]) >= 100
  gas_samples = [sample["t"] for sample in event["samples"] if sample["gas"]]
  assert event["gas_time"] == min(gas_samples)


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
  event = json.loads(event_file.read_text())
  assert event["accepted"] is False
  assert event["reason"] != "accepted"


def test_new_brake_flushes_an_open_capture_before_replacing_it(tmp_path, monkeypatch):
  recording = types.ModuleType("openpilot.starpilot.spot_monitor.recording")
  recording.exports_root = lambda: tmp_path / "vasm_recordings"
  monkeypatch.setitem(sys.modules, "openpilot.starpilot.spot_monitor.recording", recording)

  d = Drive()
  d.params["SpeedBumpLogRecording"] = True
  d.tick(-5, brake=True)
  for _ in range(20):
    d.tick(1.)
  d.tick(2., brake=True)
  files = list((tmp_path / "vasm_recordings" / "speed_bump_events").glob("*.json"))
  assert len(files) == 2
  reasons = {json.loads(file.read_text())["reason"] for file in files}
  assert "superseded_by_new_brake" in reasons and "brake_candidate" in reasons


@pytest.mark.parametrize("reason", ["invalid_gps", "invalid_motion", "assist_disabled"])
def test_braking_with_detector_unavailable_still_records(tmp_path, monkeypatch, reason):
  path = tmp_path / "event.json"
  d = Drive()
  monkeypatch.setattr(d.assist, "_event_path", lambda: path)
  d.params["SpeedBumpLogRecording"] = True
  d.params["SpeedBumpAssist"] = reason != "assist_disabled"
  d.place.fused = reason != "invalid_gps"
  if reason == "invalid_motion":
    d.motion.orientationNED.y = float("inf")
  assert d.tick(brake=True) is None
  event = json.loads(path.read_text())
  assert not event["complete"] and event["reason"] == reason
  assert event["samples"][-1]["raw_az"] == pytest.approx(9.8)
  for _ in range(200):
    assert d.tick() is None
  assert json.loads(path.read_text())["complete"]
  assert "LearnedSpeedBumps" not in d.params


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


def test_missing_gps_is_reported_only_when_it_lasts_and_the_assist_is_on():
  d = Drive()
  def drive(seconds):
    for _ in range(int(seconds * 20)):
      d.tick()
    return d.assist.no_gps

  d.place.fused = False  # Parked: a fix, but no heading yet.
  assert not drive(70)
  d.place.gpsOK = False
  assert not drive(55) and drive(10)
  d.place.gpsOK = True
  assert not drive(1)
  d.sm.alive["gpsLocationSP"] = False  # The publisher died.
  assert drive(65)
  d.params["SpeedBumpAssist"] = False
  assert not drive(65)
  d.params["SpeedBumpAssist"] = True
  assert not drive(50) and drive(15)
