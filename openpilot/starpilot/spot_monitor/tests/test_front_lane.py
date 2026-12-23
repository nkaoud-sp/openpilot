from openpilot.starpilot.spot_monitor.policy import WarningPolicy


def _warn(policy, side, now):
  scores = [0.02, 0.98]
  for _ in range(4):
    policy.update(side, scores, now=now, dt=0.1)
    now += 0.1
  return policy.state(now)


def test_front_lane_is_unmirrored_so_left_stays_left():
  state = _warn(WarningPolicy(mirrored=False), "left", 1.0)
  assert state.display_left and not state.display_right


def test_cabin_lane_stays_mirrored_so_camera_left_becomes_display_right():
  state = _warn(WarningPolicy(mirrored=True), "left", 1.0)
  assert state.display_right and not state.display_left
