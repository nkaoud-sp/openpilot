"""From single sightings to the speed limit on the screen: a sign must be read the same way more than once."""

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from statistics import median

from openpilot.starpilot.sign_reader.network import STRIP_SIZE, Sighting, straight_ahead

DOUBTFUL = 0.3  # A reading less sure than this says nothing.
CLEAR = 0.9  # One reading must be at least this sure. Lights at night often look a little like some number.
SURE = 1.6  # Sum over a sign's readings of one number: two good ones, or a good one and some doubtful ones.
# Before a number is also remembered for later drives, or drives the car: lettering on a building has passed with two readings.
STEADY_READINGS = 3
VERY_CLEAR = 0.97  # Two readings this sure are enough: fast roads and trees leave few looks at a sign.
AGREEING = 0.7  # Share of all of the sign's readings.
SAME_SIGN_SECONDS = 0.8  # Between two looks at one sign.
SAME_SIGN_REACH, SAME_SIGN_SPEED = 25.0, 500.0  # Strip pixels: signs move outward this much, and per second. The nearest ones are fast.
# Where a sign stands, in sign heights from the camera; a sign is about 0.75 m. Of 41 signs beside recorded roads the highest was at 3.1,
# some 3.5 m above the road, and none less than 2.8 to the side. Higher ones beside us belong to a road above, as at tunnels and
# underpasses. Right over our own lane they hang on a gantry or a tunnel entrance and count, unless too high even for that.
TOO_HIGH, TOO_HIGH_OVERHEAD = 4.0, 8.5
OVERHEAD = 2.7  # To either side: 2 m.
KEPT_METERS = 3000.0  # Without another sign, a limit is forgotten after this far.
TWIN_METERS = 50.0  # The same number again this soon is most likely the same sign's twin across the road.
MOST_PASSED = 6
TURN_DEGREES, TURN_SECONDS = 60.0, 10.0  # We turned off, most likely into a road with another limit.


@dataclass
class Passed:
  """A sign we read and may still be driving under."""
  limit: int  # km/h.
  place: object = None  # memory.Position where it was last read, None when not known well.
  meters: float = 0.0  # Since then.
  steady: bool = False  # Read often enough to be remembered.
  ignored: bool = False  # By the driver.


@dataclass(eq=False)
class _Sign:
  seen: float
  last: Sighting
  readings: list[Sighting] = field(default_factory=list)
  aside: list[float] = field(default_factory=list)  # From our path, in sign heights.
  above: list[float] = field(default_factory=list)  # Over the camera.
  steady: int = 0  # The number it was counted with.
  passed: Passed | None = None
  gone: bool = False  # Deleted by the driver: not read again while it stays in view.

  def is_steady(self, limit: int) -> bool:
    sure = [reading.sure for reading in self.readings if reading.limit == limit]
    return len(sure) >= STEADY_READINGS or sum(value >= VERY_CLEAR for value in sure) >= 2

  def limit(self) -> int:
    """The number we trust, or 0."""
    if self.gone:
      return 0
    if self.above and median(self.above) > (TOO_HIGH_OVERHEAD if abs(median(self.aside)) < OVERHEAD else TOO_HIGH):
      return 0
    sums: dict[int, float] = {}
    for reading in self.readings:
      sums[reading.limit] = sums.get(reading.limit, 0.0) + reading.sure
    best = max(sums, key=lambda limit: sums[limit])
    sure = [reading.sure for reading in self.readings if reading.limit == best]
    return best if len(sure) >= 2 and max(sure) >= CLEAR and sums[best] >= max(SURE, AGREEING * sum(sums.values())) else 0


def _distance(sign: _Sign, sighting: Sighting, seconds: float) -> float | None:
  """How far this is from where the sign was, or None when it cannot be the same: signs only move outward, and up."""
  middle = STRIP_SIZE[0] / 2
  side = 1 if sign.last.x > middle else -1
  outward, up, room = side * (sighting.x - sign.last.x), sign.last.y - sighting.y, SAME_SIGN_REACH + SAME_SIGN_SPEED * seconds
  if not (-SAME_SIGN_REACH < outward < room and -SAME_SIGN_REACH < up < room and 0.6 < sighting.size / sign.last.size < 3.0):
    return None
  return abs(outward) + abs(up)


class SpeedLimit:
  """Call `update` once per look."""

  def __init__(self):
    self.passed: list[Passed] = []  # Oldest first. Behind an ignored sign the one before it still applies.
    self.steady_limit, self.steady_signs = 0, 0  # The last sign read that often, and how many there were. Turns do not end it.
    self.signs: list[_Sign] = []
    self.now: float | None = None
    self.turns: list[tuple[float, float]] = []  # When, and radians.

  @property
  def current(self) -> Passed | None:
    return next((passed for passed in reversed(self.passed) if not passed.ignored), None)

  @property
  def ignored(self) -> Passed | None:
    """The ignored sign that would apply now."""
    return self.passed[-1] if self.passed and self.passed[-1].ignored else None

  @property
  def limit(self) -> int:  # km/h, 0 when not known.
    return self.current.limit if self.current else 0

  @property
  def meters(self) -> float:  # Since that sign.
    return self.current.meters if self.current else 0.0

  @property
  def steady(self) -> bool:
    return self.current is not None and self.current.steady

  def update(self, now: float, sightings: list[Sighting], speed: float, yaw_rate: float, angles: tuple[float, float] | None = None,
             place=None, ignored_here: Callable[[int], bool] = lambda _limit: False) -> int:
    """`speed` in m/s, `yaw_rate` in rad/s, `angles` are the calibrated camera's pitch and yaw in rad, None when not known yet.
    `place` is where we are, `ignored_here` whether the driver ignores a sign with this number here.
    Returns the limit in km/h, 0 when not known."""
    dt = 0.0 if self.now is None else min(max(now - self.now, 0.0), 2.0)
    self.now = now
    for passed in self.passed:
      passed.meters += speed * dt
    self.turns = [turn for turn in self.turns if now - turn[0] < TURN_SECONDS] + [(now, yaw_rate * dt)]
    if abs(sum(turn for _, turn in self.turns)) > math.radians(TURN_DEGREES):
      self.passed = []
    self.passed = [passed for passed in self.passed if passed.meters <= KEPT_METERS][-MOST_PASSED:]
    self.signs = [sign for sign in self.signs if now - sign.seen <= SAME_SIGN_SECONDS]
    free = list(self.signs)
    for sighting in sightings:
      if sighting.sure < DOUBTFUL:
        continue
      near = [(distance, i) for i, sign in enumerate(free) if (distance := _distance(sign, sighting, now - sign.seen)) is not None]
      if near:
        sign = free.pop(min(near)[1])
      else:
        sign = _Sign(now, sighting)
        self.signs.append(sign)
      sign.seen, sign.last = now, sighting
      sign.readings.append(sighting)
      if angles is not None:
        x, y = straight_ahead(*angles)
        sign.aside.append((sighting.x - x) / sighting.size)
        sign.above.append((y - sighting.y) / sighting.size)
      if limit := sign.limit():
        self._pass(sign, limit, place, ignored_here)
    return self.limit

  def _pass(self, sign: _Sign, limit: int, place, ignored_here: Callable[[int], bool]) -> None:
    passed = sign.passed
    if passed is None or passed.limit != limit:
      if passed is not None:  # It was misread at first.
        self._remove(passed)
      newest = self.passed[-1] if self.passed else None
      twin = newest is not None and newest.limit == limit and newest.meters < TWIN_METERS
      passed = sign.passed = newest if twin else Passed(limit)
    self._remove(passed)
    self.passed.append(passed)
    passed.meters, passed.place = 0.0, place or passed.place
    passed.steady = passed.steady or sign.is_steady(limit)
    if not passed.ignored and ignored_here(limit):
      self.ignore(passed)
    if passed.ignored:
      return
    self.turns = []
    if passed.steady and sign.steady != limit:
      sign.steady = limit
      self._count(limit)

  def _count(self, limit: int) -> None:
    self.steady_limit = limit
    self.steady_signs += 1

  def _remove(self, passed: Passed) -> None:
    self.passed = [other for other in self.passed if other is not passed]

  def _end_same_before(self, passed: Passed) -> None:
    """Without this sign an earlier one with the same number would go on applying, as if nothing was touched."""
    at = next((i for i, other in enumerate(self.passed) if other is passed), 0)
    while at and self.passed[at - 1].limit == passed.limit:
      at -= 1
      del self.passed[at]

  def ignore(self, passed: Passed) -> None:
    passed.ignored = True
    self._end_same_before(passed)

  def use(self, passed: Passed) -> None:
    passed.ignored = False
    if passed.steady:
      self._count(passed.limit)

  def forget(self, passed: Passed) -> None:
    self._end_same_before(passed)
    self._remove(passed)
    for sign in self.signs:
      sign.gone = sign.gone or sign.passed is passed
