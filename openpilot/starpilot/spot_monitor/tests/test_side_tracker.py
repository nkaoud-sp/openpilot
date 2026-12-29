from copy import deepcopy

import numpy as np
import pytest

from openpilot.starpilot.spot_monitor.side_tracker import (CAMERA_SIDES, CAR, MOTORCYCLE, TRUCK, VAN, CONFIRM_HITS, VIEWS, Detection,
                                                           SideTracker, expected, expected_wheels, from_box)
from openpilot.starpilot.spot_monitor.side_windows import WINDOWS

LEFT = VIEWS["left"]


def see(s, y, rng=None, least=6.0):
  """What a perfect detector would report for a car here, cut off by the pillars, with a real detector's jitter."""
  result = {}
  for view in LEFT:
    inner, outer, height = expected(np.array([s, 0.0, y]), view)
    inner, outer = max(inner, view.inner), min(outer, view.outer)
    noise = rng.normal(0, (1.0, 1.0, 0.1)) if rng is not None else np.zeros(3)
    if outer - inner > least and np.exp(height) > 0.04:
      result[view.camera] = [Detection(max(inner + noise[0], view.inner), min(outer + noise[1], view.outer), np.exp(height + noise[2]), 0.9)]
  return result


def drive(position, seconds, y=3.0, hz=20, seed=0, hide=lambda t: False, speed=lambda t: 0.0):
  tracker, rng, frames = SideTracker(LEFT), np.random.default_rng(seed), []
  for i in range(int(seconds * hz)):
    t = i / hz
    tracks = tracker.step(t, {} if hide(t) else see(position(t), y, rng), speed(t))
    frames.append((t, position(t), deepcopy(tracks)))
  return frames


def ids(frames):
  return {track.id for _, _, tracks in frames for track in tracks}


@pytest.mark.parametrize("hz", [10, 20])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("speed", [-12.0, -3.0, 1.5, 4.0, 12.0])
def test_one_passing_car_is_one_track_in_the_right_place(speed, seed, hz):
  seconds = 36 / abs(speed)
  frames = drive(lambda t: (-12 if speed > 0 else 24) + speed * t, seconds, hz=hz, seed=seed)
  assert len(ids(frames)) == 1
  seen = [(s, tracks) for _, s, tracks in frames if see(s, 3.0)]
  followed = seen[CONFIRM_HITS:]  # From its fourth sighting, give or take one, until it is out of view.
  assert all(len(tracks) == 1 for _, tracks in followed)
  assert np.median([abs(tracks[0].state[0] - s) for s, tracks in followed if -5 < s < 2]) < 1.0


def test_car_that_stays_beside_us_stays_in_the_blind_spot():
  frames = drive(lambda t: max(20 - 4 * t, -1.0), 60)
  settled = [tracks for t, _, tracks in frames if t > 7]
  assert len(ids(frames)) == 1
  assert all(len(tracks) == 1 and tracks[0].blind_spot for tracks in settled)


def test_car_missed_for_a_moment_beside_us_is_predicted_not_lost():
  frames = drive(lambda t: 12 - 3 * t, 6, hide=lambda t: 4.0 < t < 4.4)
  hidden = [(t, tracks) for t, _, tracks in frames if 4.05 < t < 4.4]
  assert all(len(tracks) == 1 and tracks[0].blind_spot and tracks[0].last_seen < t for t, tracks in hidden)
  assert len(ids(frames)) == 1


def test_car_that_is_gone_is_dropped():
  frames = drive(lambda t: -1.0, 10, hide=lambda t: t > 5)
  assert all(not tracks for t, _, tracks in frames if t > 6)


def test_second_lane_is_not_the_blind_spot():
  frames = drive(lambda t: -10 + 4 * t, 6, y=6.5)
  counted = [any(track.blind_spot for track in tracks) for _, s, tracks in frames if s > -4]
  assert np.mean(counted) < 0.1


def test_two_cars_crossing_beside_us_keep_their_identity():
  tracker, rng, seen = SideTracker(LEFT), np.random.default_rng(1), {}
  for i in range(60):
    t = i / 20
    ours, other = see(-14 + 9 * t, 3.0, rng), see(16 - 11 * t, 12.0, rng)
    for track in tracker.step(t, {c: ours.get(c, []) + other.get(c, []) for c in ("wide", "cabin")}):
      seen.setdefault(track.id, []).append(track.state.copy())
  long = [states for states in seen.values() if len(states) > 25]
  assert sorted(np.sign(states[-1][1]) for states in long) == [-1, 1]


def test_our_own_braking_is_not_the_other_cars():
  # We brake from 20 to 10 m/s at 5 m/s^2 beside a car that keeps 20 m/s.
  def ours(t):
    return float(np.clip(20 - 5 * (t - 2), 10, 20))

  def gap(t):
    return -4.0 + (0 if t < 2 else 2.5 * (t - 2) ** 2 if t < 4 else 10 + 10 * (t - 4))

  frames = drive(gap, 5, speed=ours)
  _, s, tracks = frames[-1]
  assert len(ids(frames)) == 1
  assert tracks[0].heading(ours(5)) == "along" and abs(tracks[0].state[1] - 10) < 1.5 and abs(tracks[0].state[0] - s) < 2


def test_boxes_become_bearings_on_the_mirrored_side():
  # The outer edge of each window is the edge of the frame's view of that side.
  for side, cameras in CAMERA_SIDES.items():
    for camera, window in cameras.items():
      x0, _, x1, _ = WINDOWS[camera, window]
      outer = 0 if x0 + x1 < 1928 else 320
      detection = from_box(np.array([min(outer, 100), 100, max(outer, 100), 150, 0.8]), camera, side)
      assert detection.outer == pytest.approx(np.degrees((964 - x0 if outer == 0 else x1 - 964) / 567), abs=0.01)


def test_views_leave_only_a_few_degrees_hidden():
  assert 180 - sum(view.outer for view in LEFT) < 15


@pytest.mark.parametrize("score, counts", [(0.9, True), (0.1, False)])
def test_only_what_the_detector_is_sure_of_fills_the_blind_spot(score, counts):
  tracker, tracks = SideTracker(LEFT), []
  for i in range(60):
    seen = {camera: [Detection(d.inner, d.outer, d.height, score) for d in found] for camera, found in see(-1.0, 3.0).items()}
    tracks = tracker.step(i / 20, seen)
  assert any(track.blind_spot for track in tracks) == counts


def approach(size, y, seed, hz=10):
  """A vehicle we pass, seen ahead with its wheels first, then beside us. Yields its place and what is followed."""
  tracker, rng = SideTracker(LEFT), np.random.default_rng(seed)
  for i in range(8 * hz):
    s = 30 - 5 * i / hz
    seen = {}
    for view in LEFT:
      inner, outer, height = expected(np.array([s, 0.0, y]), view, size)
      inner, outer = max(inner, view.inner), min(outer, view.outer)
      noise = rng.normal(0, (1.0, 1.0, 0.1, 0.7))
      if outer - inner > 6:
        wheels = min(expected_wheels(np.array([s, 0.0, y]), size), 21.0) + noise[3] if view.camera == "wide" else np.nan
        seen[view.camera] = [Detection(max(inner + noise[0], view.inner), min(outer + noise[1], view.outer), np.exp(height + noise[2]), 0.9, wheels)]
    yield s, tracker.step(i / hz, seen, 20.0)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("size", [CAR, VAN, TRUCK])
def test_any_vehicle_in_the_next_lane_warns(size, seed):
  beside = [any(track.blind_spot for track in tracks) for s, tracks in approach(size, 2.8, seed) if -4 < s < 0]
  assert np.mean(beside) > 0.9


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("size", [CAR, TRUCK])
def test_vehicle_two_lanes_over_is_further_away(size, seed):
  tracks = [track for s, found in approach(size, 7.5, seed) if -4 < s < 0 for track in found]
  assert tracks and np.mean([track.blind_spot for track in tracks]) < 0.1 and np.mean([track.lane == "further" for track in tracks]) > 0.9


def test_side_views_without_wheels_do_not_turn_a_car_into_a_far_truck():
  """A car passed long ago proved its size with its wheels; boxes that show none must not slowly change that."""
  tracker = SideTracker(LEFT)
  for i in range(150):
    s = max(20 - 0.5 * i, -1.0)
    # Once beside us, the boxes fit a truck two lanes over slightly better than a car next to us.
    size, y = (CAR, 3.8) if s > -1.0 else (TRUCK, 8.2)
    seen = {}
    for view in LEFT:
      state = np.array([s, 0.0, y])
      inner, outer, height = expected(state, view, size)
      inner, outer = max(inner, view.inner), min(outer, view.outer)
      if outer - inner > 6:
        wheels = min(expected_wheels(state, size), 21.0) if s > -1.0 and view.camera == "wide" else np.nan
        seen[view.camera] = [Detection(inner, outer, np.exp(height), 0.9, wheels)]
    tracks = tracker.step(i / 10, seen, 20.0)
  assert [track.lane for track in tracks] == ["next"] and tracks[0].blind_spot


def test_a_close_car_is_not_mistaken_for_the_far_one_seen_before():
  """Something far off is followed for 3 s when a car comes into view right beside us, in the same direction."""
  tracker, cabin, warned = SideTracker(LEFT), LEFT[1], []
  for i in range(30):
    s, y = (-10 + 0.15 * i, 18.0) if i < 20 else (-4.0, 3.0)
    inner, outer, height = expected(np.array([s, 0.0, y]), cabin)
    box = Detection(max(inner, cabin.inner), min(outer, cabin.outer), np.exp(height), 0.9)
    warned.append(any(track.blind_spot for track in tracker.step(i * 0.15, {"cabin": [box]}, 20.0)))
  assert not any(warned[4:20]) and all(warned[22:])


def test_the_size_of_a_far_van_is_not_passed_on_to_a_close_car():
  """The far one showed its wheels, so its size is settled. The close one, in the same direction, does not show any."""
  tracker, wide, warned = SideTracker(LEFT), LEFT[0], []
  for i in range(34):
    s, y, size = (16 - 0.3 * i, 12.0, VAN) if i < 30 else (0.0, 3.0, CAR)
    state = np.array([s, 0.0, y])
    inner, outer, height = expected(state, wide, size)
    wheels = expected_wheels(state, size) if i < 30 else np.nan
    box = Detection(max(inner, wide.inner), min(outer, wide.outer), np.exp(height), 0.9, wheels)
    warned.append(any(track.blind_spot for track in tracker.step(i * 0.15, {"wide": [box]}, 20.0)))
  assert not any(warned[:30]) and warned[-1]


def test_a_car_waiting_beside_us_at_a_red_light_warns():
  """Real boxes. Weak ones of the queue ahead must not keep pulling the car away from where the cabin camera plainly sees it."""
  wide = [(15.21, 49.96, 0.31, 0.9, 16.54), (0.4, 7.09, 0.47, 0.66, 13.27), (6.82, 14.95, 0.12, 0.6, 9.14),
          (0.77, 14.62, 0.48, 0.35, 13.07), (0.4, 6.69, 0.2, 0.26, 12.92), (8.93, 18.34, 0.14, 0.24, 9.96)]
  boxes = {"wide": [Detection(*box) for box in wide], "cabin": [Detection(48.32, 88.24, 0.65, 0.92)]}
  tracker = SideTracker(LEFT)
  warned = [any(track.blind_spot and track.in_traffic(0.0) for track in tracker.step(i * 0.15, boxes, 0.0)) for i in range(100)]
  assert all(warned[4:])


@pytest.mark.parametrize(("own", "other", "counts"), [(0.0, 0.0, True), (3.0, 0.0, True), (10.0, 0.0, False), (10.0, 10.0, True),
                                                     (0.0, -5.0, False)])
def test_standing_cars_count_only_while_we_are_slow_ourselves(own, other, counts):
  tracker = SideTracker(LEFT)
  tracker.step(0.0, {"cabin": [Detection(48.32, 88.24, 0.65, 0.92)]}, own)
  track = tracker.tracks[0]
  track.guesses[0].state[1] = other - own
  assert track.in_traffic(own) == counts


@pytest.mark.parametrize(("size", "kind"), [(CAR, "car"), (VAN, "van"), (TRUCK, "truck"), (MOTORCYCLE, "motorcycle")])
def test_each_kind_is_told_by_its_looks_and_placed_right(size, kind):
  tracker = SideTracker(LEFT)
  kinds = []
  for i in range(130):
    state = np.array([28 - 0.25 * i, 0.0, 3.0])
    seen = {}
    for view in LEFT:
      inner, outer, height = expected(state, view, size)
      inner, outer = max(inner, view.inner), min(outer, view.outer)
      if outer - inner > 4:
        wheels = min(expected_wheels(state, size), 21.0) if view.camera == "wide" else np.nan
        seen[view.camera] = [Detection(inner, outer, np.exp(height), 0.9, wheels)]
    for track in tracker.step(i * 0.15, seen, 20.0):
      if 0 < state[0] < 12:  # Close enough to see its wheels well; keeps its kind when only its side is in view.
        kinds.append(track.kind)
        assert abs(track.state[2] - 3.0) < 0.5
  assert kinds and set(kinds) == {kind}
