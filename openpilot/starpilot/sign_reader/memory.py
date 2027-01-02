"""Remembers which speed limit applied where, to show it at once the next time. Stays on the device.

While the limit of a sign applies, a point is kept about every 40 m, with our direction. So a road is known from any place where we
join it, and only in the direction we drove. Each point also keeps how far behind it the sign was: the nearer sign is the one to trust.

Signs the driver ignores are kept the same way, but apart: a sign read where one with its number is ignored is ignored too.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import json
import math
from pathlib import Path

from openpilot.common.hardware.hw import Paths

METERS_PER_DEGREE = 111_195.0
ALONG, ACROSS = 40.0, 15.0  # A point is on our road when it is this near. Roads side by side are told apart only when farther than this.
SAME_DIRECTION = math.radians(30)
IGNORED_ACROSS = 25.0  # Wider, for other lanes and a position that is off: an ignored sign should stay ignored.
LINK_METERS, LINK_ODD = 100.0, 60.0  # Points of one sign are this near, and their distances from the sign differ about as much.
ACCURATE = 15.0  # Meters. With a worse position we neither learn nor remember.
NEARER = 100.0  # Meters. A sign this much closer to a place than another one knows better.
STEADY_METERS = 30.0  # A remembered limit must hold this far before it is shown, so crossings and jumps do not count.
GAP_METERS = 150.0  # Without a known point it stays this long, unless we turn off.
TURNED = math.radians(45)
MOST_TIMES = 3  # More drives do not make a limit harder to correct.
CELL = 0.001  # Degrees, larger than ALONG up to 65 degrees north or south.
SAVE_SECONDS = 10.0
MOST_POINTS = 200_000  # About 5000 km.


@dataclass(frozen=True)
class Position:
  latitude: float  # Degrees.
  longitude: float
  bearing: float  # Radians, clockwise from north.
  accuracy: float  # Meters.


@dataclass
class Point:
  latitude: float
  longitude: float
  bearing: float
  limit: int  # km/h.
  meters: float  # Since the sign.
  times: int = 1  # Drives that agreed.
  ignored: bool = False

  @property
  def key(self) -> tuple:
    return self.latitude, self.longitude, self.bearing, self.ignored


class Here:
  """What the points around us say, steadied: crossings and jumps do not count, short gaps do not matter."""

  def __init__(self):
    self.limit, self.meters = 0, 0.0  # And how far behind us its sign is.
    self.point: Point | None = None  # The last one that said so.
    self.missing = 0.0  # Meters since then.
    self.bearing = 0.0  # Ours at that point.
    self.coming, self.coming_for = 0, 0.0  # A limit about to be shown, and for how many meters it held.

  def update(self, near: Point | None, position: Position | None, moved: float) -> None:
    if near is not None:
      self.bearing = position.bearing
    elif position is not None and _turn(position.bearing, self.bearing) > TURNED:
      self.limit = 0
    if near is None:
      self.coming, self.coming_for = 0, 0.0
      self.missing += moved
      self.meters += moved
      if self.missing > GAP_METERS:
        self.limit = 0
      return
    self.missing = 0.0
    if near.limit != self.limit:
      self.coming_for = self.coming_for + moved if near.limit == self.coming else 0.0
      self.coming = near.limit
      if self.coming_for < STEADY_METERS:
        self.meters += moved
        return
      self.limit = near.limit
    self.coming, self.coming_for = 0, 0.0
    self.meters, self.point = near.meters, near


def saved_limits() -> Path:
  return Path(Paths.mapd_root()).with_name("speed_limits") / "roads.jsonl"


def _turn(a: float, b: float) -> float:
  return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


class RoadMemory:
  def __init__(self, path: Path):
    self.path = path
    self.points: dict[tuple[int, int], list[Point]] = {}
    self.count = 0
    self.unsaved: dict[int, Point] = {}
    self.deleted: list[Point] = []  # Since the last save.
    self.last_save = 0.0
    self.touched: dict[int, Point] = {}  # Points this drive already spoke for.
    self.now: float | None = None
    self.here, self.ignored = Here(), Here()
    self._load()

  def update(self, now: float, position: Position | None, speed: float, limit: int, meters: float) -> tuple[int, bool]:
    """`speed` in m/s. `limit` was read `meters` ago in this drive, 0 when not known.
    Returns the limit to show, and whether it is a remembered one."""
    moved = 0.0 if self.now is None else speed * min(max(now - self.now, 0.0), 2.0)
    self.now = now
    position = accurate(position)
    near = self._nearest(position) if position is not None else None
    self.here.update(near, position, moved)
    self.ignored.update(self._nearest(position, ignored=True) if position is not None else None, position, moved)
    remembered = self.here.limit != 0 and (limit == 0 or (self.here.limit != limit and self.here.meters + NEARER < meters))
    if limit and not remembered and position is not None:
      self._learn(position, near, limit, meters)
    if now - self.last_save > SAVE_SECONDS:
      self.save(now)
    return (self.here.limit, True) if remembered else (limit, False)

  def ignores(self, position: Position | None, limit: int) -> bool:
    """Whether the driver ignores a sign with this number that stands here, not just somewhere behind us."""
    return accurate(position) is not None and self._nearest(position, ignored=True, limit=limit, behind=LINK_ODD) is not None

  def ignore(self, limit: int, places: Iterable[Position | None]) -> None:
    """From now on ignore the sign with this number that applies at these places. The first is where it was read, if it was."""
    places = list(places)
    self._move(self._of_sign(limit, places, self.here, ignored=False), ignored=True)
    sign = accurate(places[0])
    if sign is not None and not self.ignores(sign, limit):
      self._keep(Point(round(sign.latitude, 6), round(sign.longitude, 6), round(sign.bearing, 2), limit, 0, ignored=True))

  def use(self, limit: int, places: Iterable[Position | None]) -> None:
    """No longer ignore it."""
    points = self._of_sign(limit, places, self.ignored, ignored=True)
    for point in points:  # What applied there while it was ignored.
      while (other := self._nearest(_at(point))) is not None:
        self._delete(other)
    self._move(points, ignored=False)

  def forget(self, limit: int, places: Iterable[Position | None], ignored: bool) -> None:
    """Delete all that is saved of it. It is learned again when it is read again."""
    for point in self._of_sign(limit, places, self.ignored if ignored else self.here, ignored):
      self._delete(point)

  def _of_sign(self, limit: int, places: Iterable[Position | None], here: Here, ignored: bool) -> list[Point]:
    """The points that one sign left along the road, from those at these places onward and back."""
    found = {id(point): point for place in places if accurate(place) is not None
             if (point := self._nearest(place, ignored=ignored, limit=limit)) is not None}
    if here.limit == limit and here.point is not None:
      found[id(here.point)] = here.point
    new = list(found.values())
    while new:
      point = new.pop()
      for other in self._around(point, 2):
        if id(other) in found or other.limit != limit or other.ignored != ignored or _turn(other.bearing, point.bearing) > TURNED:
          continue
        along, across = _along(other, point)
        if math.hypot(along, across) < LINK_METERS and abs(other.meters - point.meters - along) < LINK_ODD:
          found[id(other)] = other
          new.append(other)
    if here.limit == limit:
      here.limit, here.point = 0, None
    return list(found.values())

  def _move(self, points: list[Point], ignored: bool) -> None:
    for point in points:
      self._delete(point)
      self._keep(Point(point.latitude, point.longitude, point.bearing, point.limit, point.meters, point.times, ignored))

  def _keep(self, point: Point) -> None:
    self._add(point)
    self._changed(point)

  def _delete(self, point: Point) -> None:
    cell = self.points.get(_cell(point), [])
    left = [other for other in cell if other is not point]
    if len(left) == len(cell):
      return
    self.points[_cell(point)] = left
    self.count -= 1
    self.unsaved.pop(id(point), None)
    self.deleted.append(point)
    self.last_save = -math.inf  # Save it soon: the driver asked for this.

  def _learn(self, position: Position, near: Point | None, limit: int, meters: float) -> None:
    if near is None:
      if self.count < MOST_POINTS:
        self._keep(Point(round(position.latitude, 6), round(position.longitude, 6), round(position.bearing, 2), limit, round(meters)))
      return
    if near.limit != limit and near.meters + NEARER < meters:
      return  # Most likely we missed that sign this time.
    nearer = meters + NEARER < near.meters
    if id(near) in self.touched:
      if near.limit != limit and nearer:  # A sign that came later in this same drive.
        near.limit, near.meters, near.times = limit, round(meters), 1
        self._changed(near)
      return
    if near.limit == limit:
      near.times, near.meters = min(near.times + 1, MOST_TIMES), min(near.meters, round(meters))
    elif near.times > (2 if nearer else 1):  # One wrong reading does not undo what several drives agreed on.
      near.times -= 1
    else:
      near.limit, near.meters, near.times = limit, round(meters), 1
    self._changed(near)

  def _changed(self, point: Point) -> None:
    self.touched[id(point)] = point
    self.unsaved[id(point)] = point

  def _nearest(self, position: Position, ignored: bool = False, limit: int = 0, behind: float = math.inf) -> Point | None:
    best, nearest = None, math.inf
    for point in self._around(position):
      if point.ignored != ignored or (limit and point.limit != limit) or point.meters > behind or \
         _turn(point.bearing, position.bearing) > SAME_DIRECTION:
        continue
      along, across = _along(point, position)
      away = abs(along) + 2 * abs(across)
      if abs(along) < ALONG and abs(across) < (IGNORED_ACROSS if ignored else ACROSS) and away < nearest:
        best, nearest = point, away
    return best

  def _around(self, place: Position | Point, cells: int = 1) -> Iterator[Point]:
    row, column = _cell(place)
    for r in range(row - cells, row + cells + 1):
      for c in range(column - cells, column + cells + 1):
        yield from self.points.get((r, c), ())

  def _add(self, point: Point) -> None:
    self.points.setdefault(_cell(point), []).append(point)
    self.count += 1

  def _load(self) -> None:
    """One line per change, so the last line of a place counts. The power can go at any time: a broken line is skipped."""
    try:
      lines = self.path.read_text(errors="replace").splitlines()
    except FileNotFoundError:
      return
    found: dict[tuple, Point] = {}
    for line in lines:
      try:
        latitude, longitude, bearing, limit, meters, times, *ignored = json.loads(line)
        point = Point(float(latitude), float(longitude), float(bearing), int(limit), float(meters), int(times), ignored == [1])
      except (ValueError, TypeError):
        continue
      if point.limit == 0:  # Deleted.
        found.pop(point.key, None)
      elif abs(point.latitude) <= 90 and abs(point.longitude) <= 180 and math.isfinite(point.bearing) and 0 < point.limit < 200:
        found[point.key] = point
    for point in found.values():
      self._add(point)
    if len(lines) > 2 * len(found) + 1000:
      whole = self.path.with_suffix(".new")
      whole.write_text("".join(map(_line, found.values())))
      whole.replace(self.path)

  def save(self, now: float) -> None:
    self.last_save = now
    if not self.unsaved and not self.deleted:
      return
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with self.path.open("a") as file:
      gone = (_line(point, deleted=True) for point in self.deleted)
      file.write("\n" + "".join([*gone, *map(_line, self.unsaved.values())]))  # Starts anew after a line that was cut off.
    self.unsaved.clear()
    self.deleted.clear()


def _line(point: Point, deleted: bool = False) -> str:
  values = [point.latitude, point.longitude, point.bearing, 0 if deleted else point.limit, point.meters, point.times]
  return json.dumps(values + [1] * point.ignored, separators=(",", ":")) + "\n"


def accurate(position: Position | None) -> Position | None:
  return position if position is not None and position.accuracy <= ACCURATE else None


def _at(point: Point) -> Position:
  return Position(point.latitude, point.longitude, point.bearing, 0.0)


def _cell(place: Position | Point) -> tuple[int, int]:
  return math.floor(place.latitude / CELL), math.floor(place.longitude / CELL)


def _away(place: Position | Point, start: Position | Point) -> tuple[float, float]:
  """Meters north and east from `start`."""
  east = (place.longitude - start.longitude) * math.cos(math.radians(start.latitude))
  return (place.latitude - start.latitude) * METERS_PER_DEGREE, east * METERS_PER_DEGREE


def _along(place: Position | Point, start: Position | Point) -> tuple[float, float]:
  """Meters ahead of `start` in its direction, and to the right of it."""
  north, east = _away(place, start)
  return (north * math.cos(start.bearing) + east * math.sin(start.bearing),
          east * math.cos(start.bearing) - north * math.sin(start.bearing))
