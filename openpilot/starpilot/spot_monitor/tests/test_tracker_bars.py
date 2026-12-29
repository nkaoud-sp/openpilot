from types import SimpleNamespace

import pytest

from openpilot.selfdrive.ui.sunnypilot.onroad.tracker_bars import BAR_HEIGHT, TrackerBars, bar_alpha, bar_top


def car(ahead, *, left=True, warning=False, number=1, confidence=0.8):
  return SimpleNamespace(id=number, left=left, ahead=ahead, warning=warning, confidence=confidence)


def test_the_bar_goes_down_as_the_car_comes_alongside():
  tops = [bar_top(ahead) for ahead in (60, 30, 20, 10, 0, -4, -9)]
  assert tops == sorted(tops) and tops[0] == tops[1] == 0
  assert tops[-1] == tops[-2] == pytest.approx(1 - BAR_HEIGHT)
  assert 0.75 < bar_top(0) + BAR_HEIGHT / 2 < 0.9  # Level with the cameras: near the bottom, not at it.


def test_a_surer_car_has_a_more_solid_bar():
  for red in (0, 1):
    alphas = [bar_alpha(confidence, red) for confidence in (0, 0.25, 0.5, 0.9, 1)]
    assert alphas == sorted(alphas) and alphas[-1] - alphas[0] > 0.35
  assert bar_alpha(0, 1) >= 0.6  # A warning is never faint.
  bars = TrackerBars(1 / 20)
  for _ in range(40):
    bars.update([car(10, confidence=0.3)])
  assert next(iter(bars._bars.values())).confidence.x == pytest.approx(0.3, abs=0.01)


def test_cars_in_a_queue_have_separate_bars():
  assert bar_top(6) - bar_top(12) > 1.3 * BAR_HEIGHT


def test_a_bar_follows_its_car_then_fades():
  bars = TrackerBars(1 / 20)
  for i in range(60):
    bars.update([car(25 - 0.5 * i)])
  (key, bar), = bars._bars.items()
  assert key == (True, 1) and bar.top.x == pytest.approx(1 - BAR_HEIGHT, abs=0.03) and bar.shown.x > 0.95
  for _ in range(40):
    bars.update([])
  assert not bars._bars


def test_cars_on_both_sides_keep_apart_and_warn_on_their_own_side():
  bars = TrackerBars(1 / 20)
  bars.update([car(-2, warning=True), car(12, left=False)])
  assert len(bars._bars) == 2 and bars.warns(left=True) and not bars.warns(left=False)
  bars.update([])
  assert not bars.warns(left=True)  # So a warning without a position gets the fixed bar at once.


def test_far_away_cars_have_no_bar():
  bars = TrackerBars(1 / 20)
  bars.update([car(70)])
  assert not bars._bars
