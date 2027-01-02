"""From single sightings to the speed limit on the screen: a sign must be read the same way more than once."""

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
TURN_DEGREES, TURN_SECONDS = 60.0, 10.0  # We turned off, most likely into a road with another limit.


@dataclass
class _Sign:
  seen: float
  last: Sighting
  readings: list[Sighting] = field(default_factory=list)
  aside: list[float] = field(default_factory=list)  # From our path, in sign heights.
  above: list[float] = field(default_factory=list)  # Over the camera.
  steady: int = 0  # The number it was counted with.

  def is_steady(self, limit: int) -> bool:
    sure = [reading.sure for reading in self.readings if reading.limit == limit]
    return len(sure) >= STEADY_READINGS or sum(value >= VERY_CLEAR for value in sure) >= 2

  def limit(self) -> int:
    """The number we trust, or 0."""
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
    self.limit = 0  # km/h, 0 when not known.
    self.meters = 0.0  # Since that sign.
    self.steady = False  # Read often enough to be remembered.
    self.steady_limit, self.steady_signs = 0, 0  # The last sign read that often, and how many there were. Turns do not end it.
    self.signs: list[_Sign] = []
    self.now: float | None = None
    self.turns: list[tuple[float, float]] = []  # When, and radians.

  def update(self, now: float, sightings: list[Sighting], speed: float, yaw_rate: float, angles: tuple[float, float] | None = None) -> int:
    """`speed` in m/s, `yaw_rate` in rad/s, `angles` are the calibrated camera's pitch and yaw in rad, None when not known yet.
    Returns the limit in km/h, 0 when not known."""
    dt = 0.0 if self.now is None else min(max(now - self.now, 0.0), 2.0)
    self.now = now
    self.meters += speed * dt
    self.turns = [turn for turn in self.turns if now - turn[0] < TURN_SECONDS] + [(now, yaw_rate * dt)]
    if self.limit and (self.meters > KEPT_METERS or abs(sum(turn for _, turn in self.turns)) > math.radians(TURN_DEGREES)):
      self.limit = 0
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
        self.limit, self.meters, self.turns = limit, 0.0, []
        self.steady = sign.is_steady(limit)
        if self.steady and sign.steady != limit:
          sign.steady = self.steady_limit = limit
          self.steady_signs += 1
    return self.limit
