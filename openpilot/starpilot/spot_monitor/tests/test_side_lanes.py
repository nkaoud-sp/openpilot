"""Lane lines and road edges for the car tracker: where the next lane ends, and whether there is one."""
import numpy as np
import pytest

from openpilot.starpilot.spot_monitor.side_lanes import LANE_WIDTH, NEAR_SIDE, Road, RoadReader
from openpilot.starpilot.spot_monitor.side_tracker import CAR, Guess, Track

LINES = [[-5.4] * 4, [-1.7] * 4, [1.8] * 4, [5.6, 5.6, 6.0, 8.0]]


def read(reader, probabilities=(0.9, 0.9, 0.9, 0.9), edges=(-8.0, 9.0), deviations=(0.2, 0.2), speed=25.0, dt=0.1):
  return reader.update(dt, speed, LINES, probabilities, [[y] * 4 if np.isscalar(y) else y for y in edges], deviations)


def lane(road, ahead, aside):
  return Track(1, [Guess(np.array([ahead, 0.0, aside]), np.eye(3) * 1e-4, 0.0, CAR)], 0.0, 0.0, road=road).lane


@pytest.mark.parametrize(("side", "outer", "own"), [("left", 5.4, 1.7), ("right", 5.6, 1.8)])
def test_limit_comes_from_the_best_line_seen(side, outer, own):
  assert read(RoadReader(side)).limit_at(-3) == pytest.approx(outer - NEAR_SIDE)
  assert read(RoadReader(side), (0.1, 0.9, 0.9, 0.1)).limit_at(-3) == pytest.approx(own + LANE_WIDTH - NEAR_SIDE)
  assert read(RoadReader(side), (0.1, 0.1, 0.1, 0.1)).limit_at(-3) is None


def test_the_lane_follows_a_bend():
  road = read(RoadReader("right"))
  assert lane(road, 0, 6.5) == "further" and lane(road, 25, 6.5) == "next"
  assert lane(Road(), 0, 4.5) == "next" and lane(Road(), 0, 5.5) == "further"


def test_no_room_must_last_until_the_blind_spot_has_passed_it():
  reader = RoadReader("left")
  states = [lane(read(reader, edges=(-2.4, 9.0)), -3, 2.0) for _ in range(8)]  # 2.5 m each.
  assert states == ["next"] * 5 + ["further"] * 3
  assert lane(read(reader), -3, 2.0) == "next"  # Room again: at once.
  assert lane(read(reader, edges=(-2.4, 9.0)), -3, 2.0) == "next"


@pytest.mark.parametrize("change", [{"edges": (-3.6, 9.0)}, {"deviations": (0.9, 0.2)}, {"speed": 0.0}])
def test_doubt_about_the_edge_leaves_the_warning(change):
  reader = RoadReader("left")
  for _ in range(20):
    road = read(reader, **{"edges": (-2.4, 9.0)} | change)
  assert lane(road, -3, 2.0) == "next"


def test_an_edge_ahead_only_counts_where_it_is():
  road = read(RoadReader("left"), edges=([-2.4, -2.4, -2.4, -9.0], 9.0))
  assert lane(road, 8, 2.0) == "further" and lane(road, 20, 2.0) == "next" and lane(road, 40, 2.0) == "next"
