"""Ignoring and deleting single signs, from the touch to the max speed and over several drives."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.starpilot.sign_reader.max_speed import KEY, READING_KEY, UNSET, SignMaxSpeed
from openpilot.starpilot.sign_reader.memory import METERS_PER_DEGREE, RoadMemory
from openpilot.starpilot.sign_reader.network import STRIP_SIZE, Sighting
from openpilot.starpilot.sign_reader.runtime import SignReader

SPEED, STEP = 25.0, 0.05


class Messages(dict):
  def __init__(self, **messages):
    super().__init__(messages)
    self.valid, self.alive, self.seen = (dict.fromkeys(messages, True) for _ in range(3))
    self.updated = dict.fromkeys(messages, False)

  def update(self, _):
    pass


class Road:
  """Each call is a drive north past `signs` (meters, limit). `touches`: meters, and what is touched there."""
  def __init__(self, path):
    self.path, self.time = path, 100.0

  def __call__(self, signs=(), touches=(), start=0.0, end=2000.0, east=0.0, gps=True, curve=0.0, sure=0.95):
    along, sent, shown = start, [], {}
    place = SimpleNamespace(latitude=0.0, longitude=0.0, bearingDeg=0.0, horizontalAccuracy=4.0, fused=True, gpsOK=gps)
    touch = SimpleNamespace(limitKph=0, ignored=False, forget=False)
    messages = Messages(carState=SimpleNamespace(vEgo=SPEED), gpsLocationSP=place, speedSignTouch=touch,
                        deviceMotion=SimpleNamespace(angularVelocityDevice=SimpleNamespace(z=0.0, valid=True)),
                        extrinsicsCalibration=SimpleNamespace(calStatus="uncalibrated", rpyCalib=[]))
    picture, frame = np.zeros((1812, 1928), np.uint8), [0]
    client = SimpleNamespace(width=1928, height=1208, stride=1928, uv_offset=1928 * 1208, timestamp_eof=1, is_connected=lambda: True)

    def recv(_):
      frame[0] = client.frame_id = frame[0] + 1
      return SimpleNamespace(data=picture)
    client.recv = recv

    def look(_):
      return [Sighting(limit, sure, 320 + 1500 / ahead, 80 - 300 / ahead, 280 / ahead)
              for at, limit in signs if 10 < (ahead := at - along) < 23]
    memory = RoadMemory(self.path)
    reader = SignReader(messages, lambda: client, lambda *state: sent.append(state), networks_factory=lambda: look,
                        prepare=lambda _: np.zeros((*STRIP_SIZE[::-1], 3), np.uint8), clock=lambda: self.time, memory=memory)
    planned = SimpleNamespace(limitKph=0, steadyKph=0, steadySigns=0, remembered=False, dismissals=0, dismissedKph=0)
    plan = Messages(speedSignState=planned, carState=SimpleNamespace(vCruise=130.0, gasPressed=False, vEgo=SPEED))
    plan.updated["speedSignState"] = True
    top = SignMaxSpeed(SimpleNamespace(get_bool={KEY: True, READING_KEY: True}.__getitem__), True, STEP)
    touches = list(touches)
    north = side = heading = 0.0
    north = start
    while along < end:
      place.latitude, place.longitude = 40 + north / METERS_PER_DEGREE, (east + side) / METERS_PER_DEGREE / math.cos(math.radians(40))
      place.bearingDeg = math.degrees(heading) % 360
      messages.updated["speedSignTouch"] = bool(touches) and along >= touches[0][0]
      if messages.updated["speedSignTouch"]:
        _, touch.limitKph, touch.ignored, touch.forget = touches.pop(0)
      reader.tick()
      if sent:
        planned.limitKph, planned.remembered = sent[-1][0], sent[-1][4]
        planned.steadyKph, planned.steadySigns = sent[-1][5]
        grey, planned.dismissals, planned.dismissedKph = sent[-1][6]
        speed = top.update(plan, True, SPEED)
        shown[round(along)] = (sent[-1][0], grey, 0 if speed == UNSET else round(speed * 3.6))  # Sign, grey sign, max speed.
      self.time += STEP
      along += SPEED * STEP
      heading += SPEED * STEP * curve
      north += SPEED * STEP * math.cos(heading)
      side += SPEED * STEP * math.sin(heading)
    memory.save(self.time)
    return lambda meters: shown[min(shown, key=lambda at: abs(at - meters))]


@pytest.fixture
def road(tmp_path):
  return Road(tmp_path / "roads.jsonl")


IGNORE, USE = (False, False), (True, False)
DELETE, DELETE_GREY = (False, True), (True, True)


def test_an_ignored_sign_stays_ignored_and_the_one_before_it_applies(road):
  signs = [(200, 100), (700, 60)]
  at = road(signs, [(800, 60, *IGNORE)])
  assert at(750) == (60, 0, 65) and at(850) == at(1900) == (100, 60, 105)
  for _ in range(3):  # Read again on each drive, and never used or learned.
    at = road(signs)
    assert at(600) == (100, 0, 105) and at(710) == at(1500) == (100, 60, 105)
  assert road()(1500)[::2] == (100, 105)


def test_another_tap_uses_it_again_also_on_the_next_drive(road):
  signs = [(200, 100), (700, 60)]
  road(signs, [(800, 60, *IGNORE)])
  at = road(signs, [(1000, 60, *USE)])
  assert at(900) == (100, 60, 105) and at(1100) == (60, 0, 65)
  assert road(signs)(1500) == (60, 0, 65)
  assert road()(1500) == (60, 0, 65)


def test_tapping_back_and_forth_in_one_drive(road):
  at = road([(200, 80)], [(400, 80, *IGNORE), (600, 80, *USE), (800, 80, *IGNORE), (1000, 80, *USE)])
  assert at(300) == at(700) == at(1900) == (80, 0, 85) and at(500) == at(900) == (0, 80, 0)
  assert road()(1000) == (80, 0, 85)


@pytest.mark.parametrize("curve", [0.0, 1 / 800])
def test_a_saved_sign_is_ignored_all_along_the_road(road, curve):
  road([(200, 80)], curve=curve)
  at = road((), [(1000, 80, *IGNORE)], curve=curve)
  assert at(900) == (80, 0, 85) and at(1100) == at(1900) == (0, 80, 0)
  at = road(curve=curve)
  assert at(400) == at(1900) == (0, 80, 0)
  assert road([(200, 80)], curve=curve)(1000) == (0, 80, 0)  # Also when the sign itself is read.
  at = road((), [(1000, 80, *USE)], curve=curve)
  assert at(1100) == (80, 0, 85)
  assert road(curve=curve)(400) == (80, 0, 85)


def test_a_deleted_sign_is_gone_until_it_is_read_again(road):
  signs = [(200, 100), (700, 60)]
  at = road(signs, [(800, 60, *DELETE)])
  assert at(850) == at(1900) == (100, 0, 105)
  assert road()(1500) == (100, 0, 105)
  assert road(signs)(1500) == (60, 0, 65)  # Learned anew.
  at = road((), [(1500, 60, *DELETE)])
  assert at(1600)[0] == 0 or at(1600)[0] == 100
  assert 60 not in road()(1500)


def test_deleting_an_ignored_sign_ends_ignoring_it(road):
  signs = [(200, 80)]
  road(signs, [(400, 80, *IGNORE)])
  at = road(signs, [(1000, 80, *DELETE_GREY)])
  assert at(900) == (0, 80, 0) and at(1100) == (0, 0, 0)
  assert road()(1000) == (0, 0, 0)
  assert road(signs)(1000) == (80, 0, 85)


def test_deleting_it_while_it_is_still_in_view(road):
  at = road([(200, 80)], [(186, 80, *DELETE)])
  assert at(185)[0] == 80 and at(195) == at(1000) == (0, 0, 0)


def test_other_signs_with_that_number_still_count(road):
  signs = [(200, 80), (1000, 80)]
  road(signs)
  at = road(signs, [(400, 80, *IGNORE)])
  assert at(900) == (0, 80, 0) and at(1100) == (80, 0, 85)
  at = road()
  assert at(600) == (0, 80, 0) and at(1500) == (80, 0, 85)


def test_tapping_a_repeated_sign_does_not_leave_the_one_before_it(road):
  at = road([(200, 80), (1000, 80)], [(1200, 80, *IGNORE)])
  assert at(1300) == (0, 80, 0)


def test_other_lanes_and_roads(road):
  road([(200, 80)], [(400, 80, *IGNORE)])
  assert road([(200, 80)], east=18)(300) == (0, 80, 0)
  assert road([(200, 80)], east=60)(300) == (80, 0, 85)


def test_without_gps_it_is_ignored_for_this_drive_only(road):
  at = road([(200, 80)], [(400, 80, *IGNORE)], gps=False)
  assert at(1000) == (0, 80, 0)
  assert road([(200, 80)])(1000) == (80, 0, 85)


def test_a_touch_on_a_sign_that_has_just_changed_does_nothing(road):
  at = road([(200, 80)], [(400, 60, *IGNORE), (500, 80, *USE), (600, 0, *IGNORE)])
  assert at(1000) == (80, 0, 85)
