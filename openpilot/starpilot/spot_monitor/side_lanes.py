"""Where the lane beside ours ends, and whether there is one, from the driving model's lane lines and road edges.

These come from the cameras too. Any doubt leaves the car tracker's own rule in place: a needless warning is better than a
missing one.
"""

from dataclasses import dataclass

import numpy as np

POINTS = (0, 4, 8, 12)  # Of the driving model's 33 distances. Recordings keep the same ones too (recording_export.py).
DISTANCES = (0.0, 3.0, 12.0, 27.0)  # m ahead of the cameras.
SURE = 0.5  # Lane line probability. Over it, lanes measure 3.4 to 4.1 m on recorded drives.
LANE_WIDTH = 3.7  # m, when only our own line is seen.
NEAR_SIDE = 0.5  # m: a car in the lane beside us has its near side at least this far inside the lane's far line.
SURE_EDGE = 0.6  # Road edge deviation, m.
NO_ROOM = 3.2  # m from the cameras to the road edge: with half of our own car in it, no other car fits.
BEHIND = 15.0  # m to drive along such an edge before the blind spot, which is behind the cameras, is taken to have it too.


@dataclass(frozen=True)
class Road:
  """One side, sideways from the cameras at each of DISTANCES."""
  limit: tuple[float, ...] | None = None  # A car whose near side is within this is in the lane beside ours.
  closed: tuple[bool, ...] = (False,) * len(DISTANCES)  # No room for a car. The first one stands for the blind spot too.
  own: tuple[float, ...] | None = None  # Our own lane's line.

  def limit_at(self, ahead: float) -> float | None:
    return None if self.limit is None else float(np.interp(ahead, DISTANCES, self.limit))

  def own_at(self, ahead: float) -> float | None:
    return None if self.own is None else float(np.interp(ahead, DISTANCES, self.own))

  def closed_at(self, ahead: float) -> bool:
    """Further ahead, the edge must leave no room on both sides of the car, so that a road opening up there counts as open."""
    if ahead < DISTANCES[1]:
      return self.closed[0]
    after = min(int(np.searchsorted(DISTANCES, ahead)), len(DISTANCES) - 1)
    return self.closed[after - 1 if after > 1 else 1] and self.closed[after]


UNKNOWN = Road()


class RoadReader:
  """One side of the road, picture after picture."""

  def __init__(self, side: str):
    self.sign, self.outer, self.own, self.edge = (-1, 0, 1, 0) if side == "left" else (1, 3, 2, 1)
    self.reset()

  def reset(self) -> None:
    self.closed_for = 0.0  # Meters driven without room for a car.

  def update(self, dt: float, speed: float, lines, probabilities, edges, deviations) -> Road:
    """`lines` and `edges` at DISTANCES, left to right, positive to the right as the driving model has them."""
    limit = None
    own = tuple(self.sign * y for y in lines[self.own]) if probabilities[self.own] > SURE else None
    if probabilities[self.outer] > SURE:
      limit = tuple(self.sign * y - NEAR_SIDE for y in lines[self.outer])
    elif probabilities[self.own] > SURE:
      limit = tuple(self.sign * y + LANE_WIDTH - NEAR_SIDE for y in lines[self.own])
    beside = [deviations[self.edge] < SURE_EDGE and self.sign * y < NO_ROOM for y in edges[self.edge]]
    self.closed_for = self.closed_for + max(speed, 0.0) * dt if beside[0] and beside[1] else 0.0
    return Road(limit, (self.closed_for >= BEHIND, *beside[1:]), own)
