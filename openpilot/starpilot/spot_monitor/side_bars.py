"""Which followed cars get a bar on the screen: none for those in our own lane, and one bar for each car.

Display only. Warnings are decided before this, and a bar that stands for several tracks warns if any of them does.
"""

from dataclasses import replace

from openpilot.starpilot.spot_monitor.runtime import TrackedCar

CLEARLY_AHEAD = 5.0  # m from the cameras to the car's middle. Nearer than this, a car always keeps its bar.
OWN_LANE = 1.2  # m sideways to the near side, when our own lane line is not known.
INSIDE_LINE = 0.3  # m a car in our own lane is inside our line by; one in the next lane may be on it.
SAME_AHEAD, STILL_SAME_AHEAD = 4.5, 6.0  # m between the middles. In a queue, real cars are 6 to 7 m apart.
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

  def update(self, now: float, cars: list[TrackedCar]) -> list[TrackedCar]:
    cars = sorted(cars, key=lambda car: car.id)  # Oldest first: its bar stays when a second track appears on the same car.
    since = {}
    for i, a in enumerate(cars):
      for b in cars[i + 1:]:
        known = self.together.get((a.id, b.id))
        near = (SAME_AHEAD, SAME_ASIDE) if known is None else (STILL_SAME_AHEAD, STILL_SAME_ASIDE)
        if abs(a.ahead - b.ahead) < near[0] and abs(a.aside - b.aside) < near[1]:
          new = b.id not in self.known  # It started on top of a car that has a bar: the same car, seen twice.
          since[a.id, b.id] = known if known is not None else now - SAME_SECONDS if new else now
    self.together, self.known = since, {car.id for car in cars}
    bars: list[TrackedCar] = []
    for car in cars:
      for i, bar in enumerate(bars):
        if now - since.get((bar.id, car.id), now) >= SAME_SECONDS:
          shown = car if car.warning and not bar.warning else bar  # Shown where the warning is.
          bars[i] = replace(shown, id=bar.id, confidence=max(bar.confidence, car.confidence))
          break
      else:
        bars.append(car)
    return bars
