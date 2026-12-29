from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.ui.sunnypilot.onroad.silhouettes import EDGE, SIZES, drawn_size, silhouette
from openpilot.selfdrive.ui.sunnypilot.onroad.tracker_bars import BOTTOM_AHEAD, TOP_AHEAD, TrackerBars, bar_alpha, middle


def car(ahead, *, left=True, warning=False, number=1, confidence=0.8, kind="car"):
  return SimpleNamespace(id=number, left=left, ahead=ahead, warning=warning, confidence=confidence, kind=kind)


def test_the_picture_goes_down_as_the_car_comes_alongside():
  heights = [middle(ahead, "car") for ahead in (60, 32, 20, 10, 0, -4, -9)]
  assert heights == sorted(heights) and heights[0] == heights[1] and heights[-1] > 0.9
  assert 0.75 < middle(0, "car") < 0.9  # Level with the cameras: near the bottom, not at it.


@pytest.mark.parametrize("kind", SIZES)
def test_pictures_are_whole_and_to_scale(kind):
  length, width = drawn_size(kind)
  for ahead in (60, -9):
    half = length / 2 / (TOP_AHEAD - BOTTOM_AHEAD)
    assert half < middle(ahead, kind) < 1 - half
  for scale in (6.3, 28.4):  # Small and large screen.
    picture = silhouette(kind, scale)
    rows, columns = np.flatnonzero((picture[..., 3] > 200).any(1)), np.flatnonzero((picture[..., 3] > 200).any(0))
    assert np.ptp(rows) + 1 == pytest.approx(length * scale, abs=3) and np.ptp(columns) + 1 >= width * scale - 3
    assert (picture[..., 3] < 255).any() and picture[..., :3].max() > 200


def test_a_surer_car_has_a_more_solid_bar():
  for red in (0, 1):
    alphas = [bar_alpha(confidence, red) for confidence in (0, 0.25, 0.5, 0.9, 1)]
    assert alphas == sorted(alphas) and alphas[-1] - alphas[0] > 0.35
  assert bar_alpha(0, 1) >= 0.6  # A warning is never faint.
  bars = TrackerBars(1 / 20)
  for _ in range(40):
    bars.update([car(10, confidence=0.3)])
  assert next(iter(bars._bars.values())).confidence.x == pytest.approx(0.3, abs=0.01)


def test_cars_in_a_queue_do_not_touch():
  assert (middle(6, "car") - middle(12, "car")) * (TOP_AHEAD - BOTTOM_AHEAD) > drawn_size("car")[0] + 2 * EDGE


def test_a_bar_follows_its_car_then_fades():
  bars = TrackerBars(1 / 20)
  for i in range(60):
    bars.update([car(25 - 0.5 * i)])
  (key, bar), = bars._bars.items()
  assert key == (True, 1) and bar.middle.x == pytest.approx(middle(-4.5, "car"), abs=0.03) and bar.shown.x > 0.95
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
