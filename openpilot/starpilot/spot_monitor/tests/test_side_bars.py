import pytest

from openpilot.starpilot.spot_monitor.runtime import TrackedCar
from openpilot.starpilot.spot_monitor.side_bars import SideBars, in_our_lane


def car(number, ahead, aside, warning=False):
  return TrackedCar(number, True, ahead, aside, warning)


@pytest.mark.parametrize(("ahead", "aside", "warning", "line", "ours"), [
  (15, 0.8, False, None, True), (15, 2.0, False, None, False),
  (15, 1.5, False, 1.9, True), (15, 1.7, False, 1.9, False),
  (20, 2.5, False, 4.0, True),  # A bend: our own lane is further to this side up there.
  (0, 0.8, False, 1.8, False), (15, 0.8, True, 1.8, False)])  # Beside us, or warning: always shown.
def test_cars_straight_ahead_are_in_our_own_lane(ahead, aside, warning, line, ours):
  assert in_our_lane(car(1, ahead, aside, warning), line) == ours


def looks(*frames):
  bars = SideBars()
  return [bars.update(i * 0.15, list(cars)) for i, cars in enumerate(frames)]


def test_a_second_track_that_starts_on_a_car_never_gets_a_bar():
  out = looks([car(4, 0.0, 2.5)], *[[car(9, 1.0, 3.0), car(4, 0.0, 2.5)]] * 6)
  assert all([c.id for c in bars] == [4] for bars in out)


def test_two_bars_that_stay_together_become_one():
  out = looks([car(4, 0.0, 2.5), car(9, 12.0, 2.5)], *[[car(4, 0.0, 2.5), car(9, 1.0, 3.0)]] * 6)
  assert len(out[1]) == 2 and [c.id for c in out[-1]] == [4]


def test_the_shared_bar_warns_if_either_track_does():
  bar, = looks(*[[car(4, 2.0, 2.5), car(9, 0.0, 3.0, True)]] * 6)[-1]
  assert bar.id == 4 and bar.warning and bar.ahead == 0.0


@pytest.mark.parametrize("other", [car(9, 6.5, 2.5), car(9, 0.0, 6.0)])  # The next in the queue; side by side in two lanes.
def test_two_real_cars_keep_two_bars(other):
  assert all(len(bars) == 2 for bars in looks(*[[car(4, 0.0, 2.5), other]] * 10))


def test_a_car_passing_another_track_does_not_lose_its_bar():
  assert all(len(bars) == 2 for bars in looks(*[[car(4, 0.0, 2.5), car(9, 20 - 4.0 * i, 2.5)] for i in range(10)]))


def test_a_shared_bar_is_as_sure_as_its_surest_track():
  first, second = TrackedCar(4, True, 0.0, 2.5, False, 0.3), TrackedCar(9, True, 1.0, 3.0, True, 0.7)
  bar, = looks([first], [first, second])[-1]
  assert (bar.id, bar.warning, bar.ahead, bar.confidence) == (4, True, 1.0, 0.7)
  sure = TrackedCar(4, True, 0.0, 2.5, True, 0.9)
  assert looks([sure], [sure, second])[-1][0].confidence == 0.9


def test_two_tracks_on_one_truck_share_its_bar():
  truck = TrackedCar(4, True, 0.0, 2.5, False, 0.8, "truck")
  part = TrackedCar(9, True, 5.0, 2.5, True, 0.6)
  bar, = looks(*[[truck, part]] * 6)[-1]
  assert (bar.id, bar.kind, bar.ahead, bar.warning) == (4, "truck", 0.0, True)
  assert all(len(bars) == 2 for bars in looks(*[[truck, TrackedCar(9, True, 9.0, 2.5, False)]] * 10))  # A car behind it.


def test_a_picture_changes_only_once_the_new_kind_lasts():
  def kinds(*seen):
    return [bar.kind for bar, in looks(*[[TrackedCar(4, True, 0.0, 2.5, False, 0.8, kind)] for kind in seen])]
  assert set(kinds("car", "truck", "truck", "car", "truck", "truck", "car")) == {"car"}
  assert kinds("car", *["truck"] * 9)[-1] == "truck" and kinds("car", *["truck"] * 9)[3] == "car"
