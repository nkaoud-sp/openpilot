"""Remembers which speed limit applied where, to show it at once the next time. Stays on the device.

While the limit of a sign applies, a point is kept about every 40 m, with our direction. So a road is known from any place where we
join it, and only in the direction we drove. Each point also keeps how far behind it the sign was: the nearer sign is the one to trust.
"""

from collections.abc import Iterator
from dataclasses import dataclass
import json
import math
from pathlib import Path

from openpilot.common.hardware.hw import Paths

METERS_PER_DEGREE = 111_195.0
ALONG, ACROSS = 40.0, 15.0  # A point is on our road when it is this near. Roads side by side are told apart only when farther than this.
SAME_DIRECTION = math.radians(30)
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
  source: str = ""  # Older journal entries have no sign identity.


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
    self.last_save = 0.0
    self.touched: set[int] = set()  # Points this drive already spoke for.
    self.now: float | None = None
    self.limit, self.meters = 0, 0.0  # Remembered here, and how far behind its sign is.
    self.missing = 0.0  # Meters since the last known point.
    self.bearing = 0.0  # Ours at that point.
    self.coming, self.coming_for = 0, 0.0  # A limit about to be shown, and for how many meters it held.
    self.source = ""
    self.anchor: Point | None = None
    self._load()

  def update(self, now: float, position: Position | None, speed: float, limit: int, meters: float) -> tuple[int, bool]:
    """`speed` in m/s. `limit` was read `meters` ago in this drive, 0 when not known.
    Returns the limit to show, and whether it is a remembered one."""
    moved = 0.0 if self.now is None else speed * min(max(now - self.now, 0.0), 2.0)
    self.now = now
    if position is not None and position.accuracy > ACCURATE:
      position = None
    near = self._nearest(position) if position is not None else None
    if near is not None:
      self.bearing = position.bearing
    elif position is not None and _turn(position.bearing, self.bearing) > TURNED:
      self.limit = 0
    self._remember(near, moved)
    remembered = self.limit != 0 and (limit == 0 or (self.limit != limit and self.meters + NEARER < meters))
    if limit and not remembered and position is not None:
      self._learn(position, near, limit, meters)
    if near is None and position is not None and limit and not remembered:
      near = self._nearest(position)
    if near is not None and near.limit == (self.limit if remembered else limit):
      self.anchor = near
    if now - self.last_save > SAVE_SECONDS:
      self.save(now)
    return (self.limit, True) if remembered else (limit, False)

  def forget(self, limit: int, source: str) -> None:
    # Older databases store road samples, not sign IDs. Follow the same lane and
    # distance-since-sign gradient so another sign with the same number survives.
    pending = [p for cell in self.points.values() for p in cell if source and p.source == source and p.limit == limit]
    if self.anchor and self.anchor.limit == limit and (not self.anchor.source or self.anchor.source == source):
      pending.append(self.anchor)
    while pending:
      point = pending.pop()
      if point.limit != limit:
        continue
      point.limit = 0  # A tombstone in the append-only journal.
      self.unsaved[id(point)] = point
      for other in self._around(point):
        if (source and other.source and source != other.source) or other.limit != limit or _turn(other.bearing, point.bearing) > SAME_DIRECTION:
          continue
        north, east = _away(other, point)
        along = north * math.cos(point.bearing) + east * math.sin(point.bearing)
        across = east * math.cos(point.bearing) - north * math.sin(point.bearing)
        if abs(along) <= 2 * ALONG and abs(across) < ACROSS and abs(other.meters - point.meters - along) < ALONG / 2:
          pending.append(other)
      self.points[_cell(point)].remove(point)
      self.touched.discard(id(point))
      self.count -= 1
    self.anchor = None
    self.limit = self.coming = 0
    self.coming_for = 0.0
    self.save(self.now or 0.0)

  def _remember(self, near: Point | None, moved: float) -> None:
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
    self.meters = near.meters

  def _learn(self, position: Position, near: Point | None, limit: int, meters: float) -> None:
    if near is None:
      if self.count < MOST_POINTS:
        point = Point(round(position.latitude, 6), round(position.longitude, 6), round(position.bearing, 2), limit, round(meters), source=self.source)
        self._add(point)
        self._changed(point)
      return
    if near.limit != limit and near.meters + NEARER < meters:
      return  # Most likely we missed that sign this time.
    nearer = meters + NEARER < near.meters
    if id(near) in self.touched:
      if near.limit != limit and nearer:  # A sign that came later in this same drive.
        near.source = self.source
        near.limit, near.meters, near.times = limit, round(meters), 1
        self._changed(near)
      return
    if near.limit == limit:
      if self.source and (nearer or abs(near.meters - meters) < ALONG or not near.source):
        near.source = self.source
      near.times, near.meters = min(near.times + 1, MOST_TIMES), min(near.meters, round(meters))
    elif near.times > (2 if nearer else 1):  # One wrong reading does not undo what several drives agreed on.
      near.times -= 1
    else:
      near.source = self.source
      near.limit, near.meters, near.times = limit, round(meters), 1
    self._changed(near)

  def _changed(self, point: Point) -> None:
    self.touched.add(id(point))
    self.unsaved[id(point)] = point

  def _nearest(self, position: Position) -> Point | None:
    best, nearest = None, math.inf
    for point in self._around(position):
      if _turn(point.bearing, position.bearing) > SAME_DIRECTION:
        continue
      north, east = _away(point, position)
      along = abs(north * math.cos(position.bearing) + east * math.sin(position.bearing))
      across = abs(east * math.cos(position.bearing) - north * math.sin(position.bearing))
      if along < ALONG and across < ACROSS and along + 2 * across < nearest:
        best, nearest = point, along + 2 * across
    return best

  def _around(self, position: Position | Point) -> Iterator[Point]:
    row, column = _cell(position)
    for r in (row - 1, row, row + 1):
      for c in (column - 1, column, column + 1):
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
        latitude, longitude, bearing, limit, meters, times, *source = json.loads(line)
        point = Point(float(latitude), float(longitude), float(bearing), int(limit), float(meters), int(times), source[0] if source and isinstance(source[0], str) else "")
      except (ValueError, TypeError):
        continue
      if abs(point.latitude) <= 90 and abs(point.longitude) <= 180 and math.isfinite(point.bearing) and point.limit == 0:
        found.pop((point.latitude, point.longitude, point.bearing), None)
      elif abs(point.latitude) <= 90 and abs(point.longitude) <= 180 and math.isfinite(point.bearing) and 0 < point.limit < 200:
        found[(point.latitude, point.longitude, point.bearing)] = point
    for point in found.values():
      self._add(point)
    if len(lines) > 2 * len(found) + 1000:
      whole = self.path.with_suffix(".new")
      whole.write_text("".join(map(_line, found.values())))
      whole.replace(self.path)

  def save(self, now: float) -> None:
    self.last_save = now
    if not self.unsaved:
      return
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with self.path.open("a") as file:
      file.write("\n" + "".join(map(_line, self.unsaved.values())))  # Starts anew after a line that was cut off.
    self.unsaved.clear()


def _line(point: Point) -> str:
  return json.dumps([point.latitude, point.longitude, point.bearing, point.limit, point.meters, point.times, point.source], separators=(",", ":")) + "\n"


def _cell(place: Position | Point) -> tuple[int, int]:
  return math.floor(place.latitude / CELL), math.floor(place.longitude / CELL)


def _away(place: Position | Point, start: Position | Point) -> tuple[float, float]:
  """Meters north and east from `start`."""
  east = (place.longitude - start.longitude) * math.cos(math.radians(start.latitude))
  return (place.latitude - start.latitude) * METERS_PER_DEGREE, east * METERS_PER_DEGREE
