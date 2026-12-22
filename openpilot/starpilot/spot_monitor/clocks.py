"""Paired camera clocks, extracted from StarPilot vision observation."""
import time

MAX_PAIR_SKEW_NS = 5_000_000


def clock_pair_ns() -> tuple[int, int] | None:
  """Sample MONOTONIC around BOOTTIME; retry one overlong sampling window."""
  for _ in range(2):
    before = time.monotonic_ns()
    boot_clock = getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC)
    boot = time.clock_gettime_ns(boot_clock)
    after = time.monotonic_ns()
    elapsed = after - before
    if 0 <= elapsed <= MAX_PAIR_SKEW_NS:
      return (before + after) // 2, boot
    if elapsed < 0:
      return None
  return None
