from types import SimpleNamespace

import pytest

from openpilot.starpilot.sign_reader.limit import SpeedLimit
from openpilot.starpilot.sign_reader.max_speed import KEY, OFFSET_KEY, READING_KEY, UNSET, SignMaxSpeed, shown_max_kph
from openpilot.starpilot.sign_reader.network import Sighting

DT = 0.05


class Messages(dict):
  def __init__(self, **messages):
    super().__init__(messages)
    self.seen, self.updated, self.valid = (dict.fromkeys(messages, True) for _ in range(3))


class Drive:
  def __init__(self, on=True, available=True):
    self.sign = SimpleNamespace(dismissedId="", dismissedKph=0, limitKph=0, steadyKph=0, steadySigns=0, remembered=False)
    self.sm = Messages(speedSignState=self.sign, carState=SimpleNamespace(vCruise=120.0))
    self.settings = {OFFSET_KEY: 5, KEY: on, READING_KEY: True}
    self.max = SignMaxSpeed(SimpleNamespace(get_bool=self.settings.__getitem__, get=lambda key, **_: self.settings[key]), available, DT)

  def __call__(self, set_kph=None, speed=100.0, seconds=0.5, engaged=True):
    """The max speed after a while in km/h, 0 for none."""
    self.sm["carState"].vCruise = set_kph or self.sm["carState"].vCruise
    for _ in range(round(seconds / DT)):
      top = self.max.update(self.sm, engaged, speed / 3.6)
    assert top == (self.max.now or UNSET)
    return 0 if top == UNSET else round(top * 3.6)

  def pass_sign(self, limit):
    self.sign.limitKph = self.sign.steadyKph = limit
    self.sign.steadySigns += 1


@pytest.fixture
def drive():
  made = Drive()
  assert made() == 0
  return made


def test_a_sign_sets_the_max_speed_five_above_it_until_the_next(drive):
  drive.pass_sign(80)
  assert drive() == 85
  drive.sign.limitKph = 0  # A turn, or far from the sign: still not back to the set speed.
  assert drive(seconds=60) == 85
  drive.pass_sign(100)
  assert drive() == 105


def test_it_watches_the_reader_s_own_switch():
  from openpilot.starpilot.sign_reader.runtime import KEY as switch
  assert switch == READING_KEY


def test_only_when_switched_on_and_the_car_follows_the_planner():
  for made in (Drive(on=False), Drive(available=False)):
    made()
    made.pass_sign(80)
    assert made(seconds=3) == 0


def test_switching_it_off_ends_it(drive):
  drive.pass_sign(80)
  assert drive() == 85
  drive.settings[KEY] = False
  assert drive(seconds=2) == 0
  drive.settings[KEY] = True
  assert drive(seconds=2) == 85  # That sign still applies.
  drive.settings[KEY] = False
  drive(seconds=2)
  drive.sign.limitKph, drive.settings[KEY] = 0, True
  assert drive(seconds=2) == 0  # It no longer does.
  drive.pass_sign(60)
  assert drive() == 65
  drive.settings[READING_KEY] = False
  assert drive(seconds=2) == 0


def test_raising_the_set_speed_ignores_the_sign_until_the_next(drive):
  drive.pass_sign(80)
  assert drive(seconds=3) == 85
  assert drive(set_kph=121) == 0 and drive(seconds=60) == 0
  drive.pass_sign(80)
  assert drive() == 85


def test_a_saved_limit_sets_the_max_speed_too(drive):
  drive.sign.limitKph, drive.sign.remembered = 80, True
  assert drive() == 85
  drive.sign.limitKph, drive.sign.remembered = 0, False  # Its saved stretch ends, or GPS is lost.
  assert drive(seconds=30) == 85
  drive.pass_sign(100)
  assert drive() == 105
  drive.sign.limitKph, drive.sign.remembered = 60, True  # A saved sign that was nearer.
  assert drive() == 65


def test_an_ignored_saved_limit_does_not_come_back_until_something_changes(drive):
  drive.sign.limitKph, drive.sign.remembered = 80, True
  assert drive(seconds=3) == 85
  assert drive(set_kph=121, seconds=5) == 0
  drive.sign.limitKph, drive.sign.remembered = 0, False
  drive()
  drive.sign.limitKph, drive.sign.remembered = 80, True
  assert drive() == 0
  drive.sign.limitKph = 60
  assert drive() == 65
  drive.sign.limitKph = 80
  assert drive() == 85


def test_an_ignored_sign_does_not_come_back_as_a_saved_limit(drive):
  drive.pass_sign(80)
  drive(seconds=3)
  assert drive(set_kph=121) == 0
  drive.sign.remembered = True
  assert drive(seconds=5) == 0


def test_a_saved_limit_far_below_our_speed_waits_until_we_are_slower(drive):
  drive.sign.limitKph, drive.sign.remembered = 40, True
  assert drive(speed=100) == 0 and drive(speed=70) == 45


def test_lowering_or_just_setting_the_speed_does_not(drive):
  drive.pass_sign(80)
  drive(seconds=3)
  assert drive(set_kph=119, seconds=3) == 85
  drive(set_kph=70, seconds=3)
  for set_kph in range(71, 121):  # One long press from below the sign's max to far above it.
    assert drive(set_kph=set_kph, seconds=0.2) == 85


def test_engaging_again_keeps_the_sign(drive):
  drive.pass_sign(80)
  drive(seconds=3)
  assert drive(engaged=False) == 0
  assert drive(set_kph=130) == 85  # Set while openpilot was off: not a wish to ignore the sign.


def test_a_sign_read_while_off_counts_once_engaged(drive):
  drive(engaged=False)
  drive.pass_sign(60)
  assert drive(engaged=False) == 0 and drive() == 65


def test_a_limit_far_below_our_speed_is_ignored(drive):
  drive.pass_sign(100)
  assert drive() == 105
  drive.pass_sign(40)
  assert drive(speed=100) == 105
  drive.pass_sign(40)
  assert drive(speed=60) == 45


def test_no_set_speed_no_max(drive):
  drive.pass_sign(80)
  for unset in (255.0, -1.0):
    assert drive(set_kph=unset) == 0


def test_a_restarted_reader_does_not_count_as_a_sign(drive):
  drive.pass_sign(80)
  drive()
  drive.sign.steadyKph = drive.sign.steadySigns = 0
  assert drive() == 85


def test_the_screen_shows_the_lower_speed_only_while_driving_by_it():
  sm = Messages(longitudinalPlanSP=SimpleNamespace(speedSignMax=85 / 3.6), carControl=SimpleNamespace(enabled=True))
  assert shown_max_kph(120, sm) == pytest.approx(85) and shown_max_kph(70, sm) == 70 and shown_max_kph(-1, sm) == -1
  sm["carControl"].enabled = False
  assert shown_max_kph(120, sm) == 120
  sm["carControl"].enabled, sm["longitudinalPlanSP"].speedSignMax = True, 0.0
  assert shown_max_kph(120, sm) == 120


def test_the_reader_counts_a_sign_once_and_only_when_read_clearly():
  limit, now, counts = SpeedLimit(), 0.0, []
  for number, looks in ((80, 6), (60, 2), (80, 3)):
    for i in range(looks):
      limit.update(now, [Sighting(number, 0.95, 100.0 - 10 * i, 70.0, 20.0 + i)], 20.0, 0.0)
      now += 0.15
    counts.append((limit.limit, limit.steady_limit, limit.steady_signs))
    now += 5.0
    limit.update(now, [], 20.0, 0.0)
  assert counts == [(80, 80, 1), (60, 80, 1), (80, 80, 2)]
  for sure, steady in ((0.94, 80), (0.98, 90)):  # Two looks: only when both are very clear.
    for i in range(2):
      limit.update(now, [Sighting(90, sure, 100.0 - 10 * i, 70.0, 20.0 + i)], 20.0, 0.0)
      now += 0.15
    now += 5.0
    assert limit.limit == 90 and limit.steady_limit == steady


def test_dismissed_limit_releases_cap_and_next_sign_can_restore_it(drive):
  drive.pass_sign(80)
  assert drive() == 85
  drive.sign.limitKph = drive.sign.steadyKph = 0
  drive.sign.dismissedId, drive.sign.dismissedKph = "first", 80
  assert drive() == 0
  drive.pass_sign(80)
  assert drive() == 85


@pytest.mark.parametrize("remembered", [False, True])
def test_changing_offset_updates_an_active_cap(drive, remembered):
  drive.pass_sign(80)
  drive.sign.remembered = remembered
  assert drive() == 85
  for offset, expected in [(0, 80), (-3, 77), (8, 88), (99, 90), (-99, 70)]:
    drive.settings[OFFSET_KEY] = offset
    assert drive(seconds=1.1) == expected
