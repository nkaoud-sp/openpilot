from openpilot.starpilot.spot_monitor.runtime import busy_percent


def test_busy_is_share_of_the_100ms_budget():
  assert busy_percent(42_000_000) == 42
  assert busy_percent(100_000_000) == 100


def test_busy_over_100_means_falling_behind():
  assert busy_percent(130_000_000) == 130


def test_negative_durations_are_zero():
  assert busy_percent(-5) == 0
