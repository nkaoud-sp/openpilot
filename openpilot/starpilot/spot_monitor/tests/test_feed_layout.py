import pytest

from openpilot.starpilot.spot_monitor.feed_layout import (HOLD_NS, FeedHold, Rect, crop_mapping, panel_rect, top_source,
                                                          window_box)
from openpilot.starpilot.spot_monitor.policy import decode_annotation

SQUARE = {"version": 1, "width": 100, "height": 100,
          "poly_left": [[10, 10], [40, 10], [40, 40], [10, 40]], "poly_right": [[60, 60], [90, 60], [90, 90], [60, 90]]}


def _ann():
  import json
  return decode_annotation(json.dumps(SQUARE))


def test_hold_stays_one_second_after_clear():
  hold = FeedHold()
  assert hold.update(True, 0)
  assert hold.update(False, HOLD_NS)
  assert not hold.update(False, HOLD_NS + 1)


def test_road_wins_the_top_corner_over_wide():
  assert top_source(road_showing=True, front_showing=True) == "road"
  assert top_source(road_showing=False, front_showing=True) == "front"
  assert top_source(road_showing=False, front_showing=False) is None


def test_cabin_window_is_mirrored_for_display():
  # Display-left cabin reads camera-right (poly_right here, at x 60-90), which the flipped view shows at 10-40.
  x, y, w, h = window_box(_ann(), "cabin", "left", 100, 100)
  assert (x, y, w, h) == (10, 60, 30, 30)


def test_front_window_is_not_mirrored():
  assert window_box(_ann(), "front", "left", 100, 100) == (10, 10, 30, 30)


def test_panel_keeps_window_proportion_when_it_fits():
  corner = Rect(0, 0, 400, 300)
  panel = panel_rect(corner, 40, 20, anchor_x="left", anchor_y="top")
  assert panel.w / panel.h == pytest.approx(2.0)
  assert panel.w <= 400 and panel.h <= 300


def test_panel_never_smaller_than_a_quarter_of_its_corner():
  corner = Rect(0, 0, 400, 300)
  panel = panel_rect(corner, 1000, 1, anchor_x="right", anchor_y="bottom")
  assert panel.h >= 0.25 * 300 and panel.w >= 0.25 * 400
  assert panel.x + panel.w == pytest.approx(400) and panel.y + panel.h == pytest.approx(300)


def test_crop_puts_the_window_exactly_in_the_panel():
  box = (10, 20, 30, 40)
  panel = Rect(100, 50, 300, 200)
  dst, matrix = crop_mapping(panel, box, 100, 100)
  bx, by = box[0], box[1]
  # The window's top-left in the drawn frame lands on the panel's top-left.
  sx, sy = dst.w / 100, dst.h / 100
  assert dst.x + bx * sx == pytest.approx(panel.x)
  assert dst.y + by * sy == pytest.approx(panel.y)
  # The matrix reproduces the same placement through the camera view's convention.
  zx, tx = matrix[0, 0], matrix[0, 2]
  scale_x = panel.w * zx
  x_offset = panel.x + (panel.w - scale_x) / 2 + tx * panel.w / 2
  assert scale_x == pytest.approx(dst.w) and x_offset == pytest.approx(dst.x)
