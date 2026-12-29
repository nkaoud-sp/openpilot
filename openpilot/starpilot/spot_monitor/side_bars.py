"""Which followed cars get a bar on the screen: none for those in our own lane, and one bar for each car.

Display only. Warnings are decided before this, and a bar that stands for several tracks warns if any of them does.
"""

from dataclasses import replace

from openpilot.starpilot.spot_monitor.runtime import TrackedCar
from openpilot.starpilot.spot_monitor.side_tracker import LENGTHS

CLEARLY_AHEAD = 5.0  # m from the cameras to the car's middle. Nearer than this, a car always keeps its bar.
OWN_LANE = 1.2  # m sideways to the near side, when our own lane line is not known.
INSIDE_LINE = 0.3  # m a car in our own lane is inside our line by; one in the next lane may be on it.
SAME_AHEAD = 0.95  # Middles closer than this share of the two lengths' average: no room for two vehicles there.
STILL_SAME_AHEAD = 1.5  # m further apart than that, two tracks known to be the same car stay one.
KIND_SECONDS = 1.0  # A car must look like another kind for this long before its picture changes.
SAME_ASIDE, STILL_SAME_ASIDE = 2.0, 3.0  # m. Lanes are 3.4 m apart or more.
SAME_SECONDS = 0.3  # Two cars that had their own bars must be together this long: one may just be passing.


def in_our_lane(car: TrackedCar, own_line: float | None) -> bool:
  """`own_line`: sideways to our own lane's line at the car's distance ahead, m."""
  return not car.warning and car.ahead > CLEARLY_AHEAD and car.aside < (OWN_LANE if own_line is None else own_line - INSIDE_LINE)


class SideBars:
  """One side of the car. Call `update` once per look, with the cars in the lane beside ours."""

  def __init__(self):
    self.together: dict[tuple[int, int], float] = {}  # Pairs of tracks, older one first, in the same place since when.
    self.known: set[int] = set()
    self.kinds: dict[int, tuple[str, str, float]] = {}  # By track: the kind shown, the latest guess and since when.

  def _steady_kind(self, now: float, car: TrackedCar) -> TrackedCar:
    shown, guess, since = self.kinds.get(car.id, (car.kind, car.kind, now))
    if car.kind != guess:
      guess, since = car.kind, now
    if now - since >= KIND_SECONDS:
      shown = guess
    self.kinds[car.id] = shown, guess, since
    return replace(car, kind=shown)

  def update(self, now: float, cars: list[TrackedCar]) -> list[TrackedCar]:
    self.kinds = {car.id: self.kinds[car.id] for car in cars if car.id in self.kinds}
    # Oldest first: its bar stays when a second track appears on the same car.
    cars = [self._steady_kind(now, car) for car in sorted(cars, key=lambda car: car.id)]
    since = {}
    for i, a in enumerate(cars):
      for b in cars[i + 1:]:
        known = self.together.get((a.id, b.id))
        room = SAME_AHEAD * (LENGTHS[a.kind] + LENGTHS[b.kind]) / 2
        near = (room, SAME_ASIDE) if known is None else (room + STILL_SAME_AHEAD, STILL_SAME_ASIDE)
        if abs(a.ahead - b.ahead) < near[0] and abs(a.aside - b.aside) < near[1]:
          new = b.id not in self.known  # It started on top of a car that has a bar: the same car, seen twice.
          since[a.id, b.id] = known if known is not None else now - SAME_SECONDS if new else now
    self.together, self.known = since, {car.id for car in cars}
    bars: list[TrackedCar] = []
    for car in cars:
      for i, bar in enumerate(bars):
        if now - since.get((bar.id, car.id), now) >= SAME_SECONDS:
          # The longer one if one is a truck, as the other is only a part of it. Else shown where the warning is.
          shown = max(bar, car, key=lambda c: (c.kind == "truck", c.warning))
          bars[i] = replace(shown, id=bar.id, warning=bar.warning or car.warning, confidence=max(bar.confidence, car.confidence))
          break
      else:
        bars.append(car)
    return bars
