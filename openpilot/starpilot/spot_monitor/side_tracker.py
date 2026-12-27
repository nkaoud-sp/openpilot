"""Follow cars along one side of ours, across the wide and cabin cameras (experimental).

A detection is two bearings, the car's inner and outer edges, plus an apparent height. A Kalman filter per car keeps
`s` (m, the car's centre, positive ahead of the cameras), `v` (m/s relative to us) and `y` (m from the cameras to the
car's near side). Both cameras update the same state, so a car is handed over by position, not by looks.

The lens is an equidistant fisheye (bearing proportional to distance from the centre), not the pinhole that
common/transformations/camera.py assumes. Nine cars passing a parked recording fit it within 1.3 degrees on both cameras,
at that file's focal length and with the device straight ahead. So the wide camera sees almost exactly sideways, and only
a few degrees are hidden between the two cameras: a car beside us is nearly always partly in view.

A truck far away and a car nearby look equally large. Where the wheels meet the road tells them apart, so each vehicle is
followed as a car, a van and a truck at once until one fits best. If any likely reading puts it in the next lane, it counts.

The driving model's lane lines and road edges, when known, say where that lane ends and whether there is one (side_lanes.py).

Coarse on purpose: there are three sizes, cars move as on a straight road, and lane changes are only slow drifts of `y`.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np

from openpilot.starpilot.spot_monitor.side_lanes import UNKNOWN, Road
from openpilot.starpilot.spot_monitor.side_windows import FRAME_SIZE, INPUT_SIZE, WINDOWS

CAR = (4.7, 1.8, 1.75)  # Length, width, height, m.
VAN = (5.5, 2.0, 2.3)  # Also large SUVs.
TRUCK = (10.0, 2.5, 3.3)
LENGTH, WIDTH, HEIGHT = CAR
FOCAL = 567.0  # Pixels at FRAME_SIZE, from common/transformations/camera.py.


@dataclass(frozen=True)
class View:
  """What one camera sees of a side: bearings in degrees from its own axis, between the car's own pillars."""
  camera: str
  sign: int  # +1 looks ahead, -1 looks back.
  inner: float
  outer: float


# Read off one car. They need setting per car and mount, as V-ASM's polygons do.
VIEWS = {
  "left": (View("wide", 1, 0.0, 86.0), View("cabin", -1, 50.7, 81.4)),
  "right": (View("wide", 1, 0.0, 79.0), View("cabin", -1, 46.5, 78.0)),
}
CAMERA_SIDES = {"left": {"wide": "left", "cabin": "right"}, "right": {"wide": "right", "cabin": "left"}}  # Cabin is mirrored.

ALERT_BEHIND, ALERT_AHEAD = -7.0, 1.0  # The blind spot, m from the cameras: any part of a car in it counts.
NEXT_LANE = 5.0  # Near side closer than this is the next lane, when no lane lines are known.
UNSURE_DEVIATIONS, UNSURE_WEIGHT = 3.0, 2.0  # Readings this far from the best one still count as possibly the next lane.
ACCELERATION = 2.0  # m/s^2 a car may speed up or slow down against the constant-speed prediction.
LATERAL_DRIFT = 0.3  # m per square root of a second.
NOISE = np.array([2.5, 2.5, 0.3, 1.0]) ** 2  # Inner and outer bearing in degrees, log height, wheels in degrees below the axis.
# Where wheels touch the road in the wide camera. Fitted to one car's drives, with car heights as the scale.
CAMERA_HEIGHT, CAMERA_PITCH = 1.03, 5.6  # m, degrees.
WHEELS_HIDDEN = 19.0  # Degrees below the axis: our own dashboard hides the road from here on.
WHEELS_OUTER = 65.0  # Degrees of bearing: further out, the box's lower edge is mostly our own door.
WHEELS_NEEDED = 3  # Boxes showing the wheels before anything is taken for a truck.
LARGE_PENALTY = 1.0  # Log: without other evidence a vehicle is more likely a car.
PILLAR_MARGIN = 3.0  # Degrees: a box ending this close to a pillar is cut off by it.
FIRST_GUESSES = (2.0, 3.0, 4.5, 6.5, 9.0, 13.0, 18.0)  # m sideways.
FIRST_POSITIONS = np.arange(-3.0, 45.0, 1.0)  # m along the way the camera looks.
FIRST_SPEED = 12.0  # m/s relative, standard deviation.
UNLIKELY = 8.0  # A guess this much less likely (log) than the best is dropped.
SECOND_THOUGHTS = 3.0  # The best reading of another size never gets less likely (log) than this.
GATE = 16.0  # Largest squared mismatch, per measured value, for a detection to belong to a track.
CONFIRM_HITS = 4
BIRTH_SCORE, KEEP_SCORE = 0.4, 0.25
TRUST_TIME = 0.25  # s over which sightings count towards trusting a track.
TRUSTED = 0.45  # Average score, counting misses in plain view as 0, needed to call the blind spot occupied.
DOUBTED = 0.12  # A trusted track stays trusted until its score falls below this, so that alerts don't flicker.
MISSED_VISIBLE = 0.5  # s without a detection while the car should be in plain view.
MISSED_HIDDEN = 6.0
MAX_POSITION_ERROR = 3.0  # m (standard deviation) after which a hidden car is given up.


@dataclass
class Detection:
  inner: float  # Degrees.
  outer: float
  height: float  # Pixels over focal length.
  score: float
  wheels: float = np.nan  # Lower edge, degrees below the camera's axis. Only from the wide camera.


def from_box(box, camera: str, side: str) -> Detection:
  """`box` is x0, y0, x1, y1, score in INPUT_SIZE pixels of the car side's window."""
  x0, y0, x1, _ = WINDOWS[camera, CAMERA_SIDES[side][camera]]
  scale = (x1 - x0) / INPUT_SIZE[0]
  bearings = sorted(np.degrees(abs(x0 + np.asarray(box[[0, 2]]) * scale - FRAME_SIZE[0] / 2) / FOCAL))
  wheels = np.degrees((y0 + box[3] * scale - FRAME_SIZE[1] / 2) / FOCAL) if camera == "wide" else np.nan
  return Detection(bearings[0], bearings[1], max((box[3] - box[1]) * scale / FOCAL, 1e-3), float(box[4]), float(wheels))


def _predict(s: float, y: float, view: View, size: tuple[float, float, float]) -> tuple[float, float, float, float]:
  """Inner bearing, outer bearing, log height and wheels; plain floats, as this runs thousands of times a second."""
  s *= view.sign
  length, width, tall = size
  near, far = s - length / 2, s + length / 2
  end = max(near, 0.3)
  angle = math.atan2(y, end)
  # A fisheye stretches things upwards away from its axis, by angle / sin(angle).
  height = tall / math.hypot(end, y) * angle / math.sin(angle)
  aside = math.hypot(y, CAMERA_HEIGHT)
  down = math.atan2(aside, end)
  wheels = math.degrees(down * CAMERA_HEIGHT / aside) + CAMERA_PITCH * math.cos(down * y / aside)
  return math.degrees(math.atan2(y, far)), math.degrees(math.atan2(y + (width if near > 0 else 0), near)), math.log(height), wheels


def expected(state: np.ndarray, view: View, size: tuple[float, float, float] = CAR) -> np.ndarray:
  """Inner bearing, outer bearing and log height of a car in this state, as if nothing blocked the view."""
  return np.array(_predict(state[0], state[2], view, size)[:3])


def expected_wheels(state: np.ndarray, size: tuple[float, float, float] = CAR) -> float:
  """Degrees below the wide camera's axis of a car's nearest point on the road."""
  return _predict(state[0], state[2], VIEWS["left"][0], size)[3]


def visible(state: np.ndarray, view: View, size: tuple[float, float, float] = CAR) -> float:
  """Degrees of the car this view should show."""
  inner, outer, _, _ = _predict(float(state[0]), float(state[2]), view, size)
  return min(outer, view.outer) - max(inner, view.inner)


def shows_wheels(detection: Detection) -> bool:
  return bool(np.isfinite(detection.wheels) and detection.outer < WHEELS_OUTER)


def measure(state: np.ndarray, detection: Detection, view: View, size: tuple[float, float, float] = CAR):
  """Residual, Jacobian and noise of the edges that are the car's own, not a pillar's."""
  s, y = float(state[0]), float(state[2])
  here = _predict(s, y, view, size)
  guess = list(here)
  # Against a pillar both the measurement and the guess are cut off: agreement there says nothing about position.
  clipped = detection.inner <= view.inner + PILLAR_MARGIN, detection.outer >= view.outer - PILLAR_MARGIN
  rows = []
  if not (clipped[0] and guess[0] <= view.inner + PILLAR_MARGIN):
    rows.append(0)
  if not (clipped[1] and guess[1] >= view.outer - PILLAR_MARGIN):
    rows.append(1)
  # A cut-off car may show less than its full height, never more: a taller box than expected still means a nearer car.
  if not any(clipped) or math.log(detection.height) > guess[2]:
    rows.append(2)
  # The lower a car's wheels, the nearer it is, however tall it is.
  if shows_wheels(detection) and min(detection.wheels, guess[3]) < WHEELS_HIDDEN:
    rows.append(3)
    guess[3] = min(guess[3], WHEELS_HIDDEN + 3)
  moved = _predict(s + 0.05, y, view, size), _predict(s, y + 0.05, view, size)
  jacobian = np.array([[(moved[0][i] - here[i]) / 0.05, 0.0, (moved[1][i] - here[i]) / 0.05] for i in rows]).reshape(-1, 3)
  seen = detection.inner, detection.outer, math.log(detection.height), detection.wheels
  return np.array([seen[i] - guess[i] for i in rows]), jacobian, np.diag(NOISE[rows])


@lru_cache(maxsize=16)
def _first_table(view: View, size: tuple[float, float, float]) -> np.ndarray:
  """What each first guess would look like: sideways distance x position x (inner, outer, log height, wheels)."""
  return np.array([[_predict(view.sign * s, y, view, size) for s in FIRST_POSITIONS] for y in FIRST_GUESSES])


def first_costs(detection: Detection, view: View, size: tuple[float, float, float]) -> np.ndarray:
  """The mismatch of `measure` for every first guess at once."""
  guess = _first_table(view, size)
  seen = np.array([detection.inner, detection.outer, math.log(detection.height), detection.wheels])
  clipped = detection.inner <= view.inner + PILLAR_MARGIN, detection.outer >= view.outer - PILLAR_MARGIN
  used = np.ones(guess.shape, bool)
  if clipped[0]:
    used[..., 0] = guess[..., 0] > view.inner + PILLAR_MARGIN
  if clipped[1]:
    used[..., 1] = guess[..., 1] < view.outer - PILLAR_MARGIN
  if any(clipped):
    used[..., 2] = seen[2] > guess[..., 2]
  used[..., 3] = shows_wheels(detection) & (np.minimum(detection.wheels, guess[..., 3]) < WHEELS_HIDDEN)
  residual = seen - guess
  residual[..., 3] = seen[3] - np.minimum(guess[..., 3], WHEELS_HIDDEN + 3)
  return np.where(used, residual ** 2 / NOISE, 1.0).sum(-1)  # An edge that cannot be compared costs as much as a typical one.


@dataclass
class Guess:
  """One possible reading of a car. Its first few boxes fit both a near slow car and a far fast one."""
  state: np.ndarray
  covariance: np.ndarray
  weight: float  # Log likelihood so far.
  size: tuple[float, float, float] = CAR

  def predict(self, dt: float) -> None:
    f = np.array([[1, dt, 0], [0, 1, 0], [0, 0, 1]])
    q, a = np.zeros((3, 3)), ACCELERATION ** 2
    q[:2, :2] = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * a
    q[2, 2] = LATERAL_DRIFT ** 2 * dt
    self.state = f @ self.state
    self.covariance = f @ self.covariance @ f.T + q

  def mismatch(self, detection: Detection, view: View) -> float:
    if visible(self.state, view, self.size) < -6:
      return np.inf
    residual, jacobian, noise = measure(self.state, detection, view, self.size)
    if not len(residual):
      return 1.0
    return float(residual @ np.linalg.solve(jacobian @ self.covariance @ jacobian.T + noise, residual)) / len(residual)

  def update(self, detection: Detection, view: View) -> None:
    residual, jacobian, noise = measure(self.state, detection, view, self.size)
    if not len(residual):
      return
    spread = jacobian @ self.covariance @ jacobian.T + noise
    distance = float(residual @ np.linalg.solve(spread, residual))
    self.weight -= 0.5 * min(distance, 25.0 * len(residual)) + 0.5 * np.log(np.linalg.det(spread))
    self.weight += 0.5 * np.log(np.linalg.det(noise))  # So measuring fewer edges is neither a reward nor a penalty.
    gain = np.linalg.solve(spread, jacobian @ self.covariance).T
    self.state = self.state + gain @ residual
    self.state[2] = np.clip(self.state[2], 0.8, 30.0)
    left = np.eye(3) - gain @ jacobian
    self.covariance = left @ self.covariance @ left.T + gain @ noise @ gain.T


@dataclass
class Track:
  id: int
  guesses: list[Guess]  # Best first.
  born: float
  last_seen: float
  hits: int = 1
  wheels_seen: int = 0  # Boxes that showed where the car stands.
  cameras: dict[str, float] = field(default_factory=dict)  # Last time each camera saw it.
  confirmed: bool = False
  trust: float = 0.0  # Walls and shadows are seen weakly and on and off, cars clearly and steadily.
  trusted: bool = False
  best_score: float = 0.0  # Of this moment, over the cameras.
  road: Road = UNKNOWN

  @property
  def state(self) -> np.ndarray:
    return self.guesses[0].state

  @property
  def covariance(self) -> np.ndarray:
    return self.guesses[0].covariance

  def mismatch(self, detection: Detection, view: View) -> float:
    return min(guess.mismatch(detection, view) + max(self.guesses[0].weight - guess.weight, 0.0) for guess in self.guesses)

  def update(self, detection: Detection, view: View, now: float) -> None:
    for guess in self.guesses:
      guess.update(detection, view)
    self.wheels_seen += shows_wheels(detection)
    # Without wheels a truck looks just like a car at half the distance: keep both, and take it for the nearer car.
    told_apart = self.wheels_seen >= WHEELS_NEEDED
    self.guesses.sort(key=lambda guess: (not told_apart and guess.size != CAR, -guess.weight))
    kept: dict[tuple[float, float, float], float] = {}
    guesses = []
    for guess in self.guesses:
      if guess.size not in kept:  # The best of its size always stays: far away a car can pass for a truck for a while.
        guess.weight = max(guess.weight, self.guesses[0].weight - SECOND_THOUGHTS) if told_apart else guess.weight
        kept[guess.size] = max(guess.weight, self.guesses[0].weight) if told_apart else guess.weight
      elif guess.weight <= kept[guess.size] - UNLIKELY:
        continue
      guesses.append(guess)
    self.guesses = guesses
    if self.last_seen != now:
      self.hits += 1
    self.last_seen = now
    self.cameras[view.camera] = now
    self.best_score = max(self.best_score, detection.score)

  def _likely(self) -> list[Guess]:
    return [guess for guess in self.guesses if guess.weight > self.guesses[0].weight - UNSURE_WEIGHT and
            (guess.size == CAR or self.wheels_seen >= WHEELS_NEEDED)]

  def _in_next_lane(self, guess: Guess) -> bool:
    """Unsure counts as yes: a needless warning is better than a missing one."""
    if self.road.closed_at(guess.state[0]):
      return False
    limit = self.road.limit_at(guess.state[0])
    return guess.state[2] - UNSURE_DEVIATIONS * guess.covariance[2, 2] ** 0.5 < (NEXT_LANE if limit is None else limit)

  @property
  def lane(self) -> str:
    """"next" when the car may be in the lane beside ours, "further" when every likely reading puts it beyond."""
    return "next" if any(map(self._in_next_lane, self._likely())) else "further"

  @property
  def blind_spot(self) -> bool:
    """Trusted, and by some likely reading both in the next lane and beside us."""
    return self.trusted and any(self._in_next_lane(guess) and guess.state[0] - guess.size[0] / 2 < ALERT_AHEAD and
                                guess.state[0] + guess.size[0] / 2 > ALERT_BEHIND for guess in self._likely())

  def heading(self, ego_speed: float) -> str:
    """The car's own motion: with our traffic, against it, or parked."""
    speed = self.state[1] + ego_speed
    return "along" if speed > 2 else "oncoming" if speed < -2 else "still"


class SideTracker:
  """One side of the car. Call `step` once per frame time with that side's detections from each camera."""

  def __init__(self, views: tuple[View, ...]):
    self.views = views
    self.tracks: list[Track] = []
    self.now: float | None = None
    self.ego_speed = 0.0
    self.next_id = 1

  def _start(self, detection: Detection, view: View, now: float) -> Track:
    guesses = []
    for size, penalty in ((CAR, 0.0), (VAN, LARGE_PENALTY), (TRUCK, LARGE_PENALTY)):
      costs = first_costs(detection, view, size)
      for y, row in zip(FIRST_GUESSES, costs, strict=True):
        s = FIRST_POSITIONS[np.argmin(row)]
        guesses.append(Guess(np.array([view.sign * s, 0.0, y]), np.diag([4.0, FIRST_SPEED ** 2, (0.2 * y) ** 2]), -0.5 * row.min() - penalty, size))
    guesses.sort(key=lambda guess: (guess.size != CAR, -guess.weight))
    track = Track(self.next_id, guesses, now, now, cameras={view.camera: now}, best_score=detection.score)
    self.next_id += 1
    return track

  def step(self, now: float, detections: dict[str, list[Detection]], ego_speed: float = 0.0,
           road: Road = UNKNOWN) -> list[Track]:
    """Return the cars being followed. One with `last_seen` before `now` is a prediction."""
    dt, change = (0.0, 0.0) if self.now is None else (now - self.now, ego_speed - self.ego_speed)
    self.now, self.ego_speed = now, ego_speed
    for track in self.tracks:
      for guess in track.guesses:
        guess.predict(dt)
        guess.state[1] -= change  # Our own braking is not the other car's.
    for view in self.views:
      found = [d for d in detections.get(view.camera, []) if d.score >= KEEP_SCORE and d.outer > view.inner and d.inner < view.outer]
      pairs = sorted((track.mismatch(d, view) - track.confirmed, i, j) for i, track in enumerate(self.tracks) for j, d in enumerate(found))
      used_tracks, used = set(), set()
      for cost, i, j in pairs:
        if cost < GATE and i not in used_tracks and j not in used:
          self.tracks[i].update(found[j], view, now)
          used_tracks.add(i)
          used.add(j)
      for j, detection in enumerate(found):
        # A second box on a car that is already followed is not another car.
        if j in used or detection.score < BIRTH_SCORE or any(cost < GATE for cost, _, k in pairs if k == j):
          continue
        self.tracks.append(self._start(detection, view, now))
    for track in self.tracks:
      track.road = road
      if track.last_seen == now or self._in_view(track):
        track.trust += (track.best_score - track.trust) * (1 - np.exp(-(dt or 0.05) / TRUST_TIME))
      track.trusted = track.trust > (DOUBTED if track.trusted else TRUSTED)
      track.best_score = 0.0
      track.confirmed |= track.hits >= CONFIRM_HITS
    self.tracks = [t for t in self.tracks if self._alive(t, now)]
    return [t for t in self.tracks if t.confirmed]

  def _in_view(self, track: Track) -> bool:
    return max(visible(track.state, view, track.guesses[0].size) for view in self.views) > 10

  def _alive(self, track: Track, now: float) -> bool:
    missed = now - track.last_seen
    if not track.confirmed:
      return missed < 0.15
    if missed < MISSED_VISIBLE:
      return True
    between = abs(track.state[0]) < 6
    return not self._in_view(track) and between and missed < MISSED_HIDDEN and track.covariance[0, 0] < MAX_POSITION_ERROR ** 2
