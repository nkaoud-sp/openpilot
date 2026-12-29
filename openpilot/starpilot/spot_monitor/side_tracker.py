"""Follow cars along one side of ours, across the wide and cabin cameras (experimental).

A detection is two bearings, the car's inner and outer edges, plus an apparent height. A Kalman filter per car keeps
`s` (m, the car's centre, positive ahead of the cameras), `v` (m/s relative to us) and `y` (m from the cameras to the
car's near side). Both cameras update the same state, so a car is handed over by position, not by looks.

The lens is an equidistant fisheye (bearing proportional to distance from the centre), not the pinhole that
common/transformations/camera.py assumes. Nine cars passing a parked recording fit it within 1.3 degrees on both cameras,
at that file's focal length and with the device straight ahead. So the wide camera sees almost exactly sideways, and only
a few degrees are hidden between the two cameras: a car beside us is nearly always partly in view.

A truck far away and a car nearby look equally large. Where the wheels meet the road tells them apart, so each vehicle is
followed as a car, a van, a truck and a motorcycle at once until one fits best. If any likely reading puts it in the next lane, it counts.

The driving model's lane lines and road edges, when known, say where that lane ends and whether there is one (side_lanes.py).

Coarse on purpose: there are four sizes, cars move as on a straight road, and lane changes are only slow drifts of `y`.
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
MOTORCYCLE = (2.1, 0.8, 1.3)  # The detector's boxes on riders are 1.2 to 1.3 m tall: less than a rider.
LENGTHS = {"car": CAR[0], "van": VAN[0], "truck": TRUCK[0], "motorcycle": MOTORCYCLE[0]}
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
MOTORCYCLE_PENALTY = 2.0  # Log: and motorcycles are rarer still.
NARROW, STILL_NARROW = 0.95, 1.3  # Width over height, ahead of us: about half of the motorcycles look narrower than 0.95, and
# 2 to 5% of the cars. Coming closer, a motorcycle shows more of its side: one that looked narrow gets more room.
NARROW_OUTER = 45.0  # Degrees of bearing: further out we see a motorcycle's side, as wide for its height as a car's back.
TRUCK_TALL, VAN_TALL = 2.6, 1.95  # m. Boxes on cars come out at 1.5 to 2.1, on trucks and buses at 2.4 to 3.5.
LOOKS_SHARE, LOOKS_NEEDED = 0.25, 3  # Of the latest box in the average, and boxes before it counts.
WHEELS_TOO_FAR = 2.5  # Degrees below the horizon, some 23 m away: beyond, a height in m is mostly noise.
PILLAR_MARGIN = 3.0  # Degrees: a box ending this close to a pillar is cut off by it.
FIRST_GUESSES = (2.0, 3.0, 4.5, 6.5, 9.0, 13.0, 18.0)  # m sideways.
FIRST_POSITIONS = np.arange(-3.0, 45.0, 1.0)  # m along the way the camera looks.
FIRST_SPEED = 12.0  # m/s relative, standard deviation.
UNLIKELY = 8.0  # A guess this much less likely (log) than the best is dropped.
SECOND_THOUGHTS = 3.0  # The best reading of another size never gets less likely (log) than this.
GATE = 16.0  # Largest squared mismatch, per measured value, for a detection to belong to a track.
SURPRISE = 2.5  # A box that fits its track worse than this may be another, nearer car that came into view: follow both readings.
NEWCOMER_PENALTY = 2.0  # Log: but more likely it is still the same car.
SURPRISE_NEW = 0.5  # A track's first sightings allow almost any reading. Of two cameras, a box this much worse is another car's.
CONFIRM_HITS = 3
MOVING = 2.0  # m/s: slower than this a car counts as standing.
SLOW = 4.0  # m/s of our own: so slow, a car standing beside us may as well be waiting in the same traffic as parked.
BIRTH_SCORE, KEEP_SCORE = 0.4, 0.25
TRUST_TIME = 0.25  # s over which sightings count towards trusting a track.
TRUSTED = 0.45  # Average score, counting misses in plain view as 0, needed to call the blind spot occupied.
DOUBTED = 0.12  # A trusted track stays trusted until its score falls below this, so that alerts don't flicker.
MISSED_NEW = 0.32  # s without a detection before a track is confirmed: one missed look, at the live tracker's 150 ms.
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


def _predict(s, y, sign: int, size: np.ndarray) -> np.ndarray:
  """Inner bearing, outer bearing, log height and wheels (last axis) of cars at these positions, all at once."""
  s = s * sign
  length, width, tall = size[..., 0], size[..., 1], size[..., 2]
  near, far = s - length / 2, s + length / 2
  end = np.maximum(near, 0.3)
  angle = np.arctan2(y, end)
  # A fisheye stretches things upwards away from its axis, by angle / sin(angle).
  height = tall / np.hypot(end, y) * angle / np.sin(angle)
  aside = np.hypot(y, CAMERA_HEIGHT)
  down = np.arctan2(aside, end)
  wheels = np.degrees(down * CAMERA_HEIGHT / aside) + CAMERA_PITCH * np.cos(down * y / aside)
  return np.stack((np.degrees(np.arctan2(y, far)), np.degrees(np.arctan2(y + width * (near > 0), near)), np.log(height), wheels), -1)


def expected(state: np.ndarray, view: View, size: tuple[float, float, float] = CAR) -> np.ndarray:
  """Inner bearing, outer bearing and log height of a car in this state, as if nothing blocked the view."""
  return _predict(state[0], state[2], view.sign, np.array(size))[:3]


def expected_wheels(state: np.ndarray, size: tuple[float, float, float] = CAR) -> float:
  """Degrees below the wide camera's axis of a car's nearest point on the road."""
  return float(_predict(state[0], state[2], 1, np.array(size))[3])


def _shown(looks: np.ndarray, view: View) -> np.ndarray:
  """Degrees of the car this view should show."""
  return np.minimum(looks[..., 1], view.outer) - np.maximum(looks[..., 0], view.inner)


def visible(state: np.ndarray, view: View, size: tuple[float, float, float] = CAR) -> float:
  return float(_shown(_predict(state[0], state[2], view.sign, np.array(size)), view))


def shows_wheels(detection: Detection) -> bool:
  return bool(np.isfinite(detection.wheels) and detection.outer < WHEELS_OUTER)


def _seen(detections: list[Detection]) -> np.ndarray:
  return np.array([(d.inner, d.outer, math.log(d.height), d.wheels) for d in detections])


def _compare(looks: np.ndarray, seen: np.ndarray, view: View) -> tuple[np.ndarray, np.ndarray]:
  """What was seen minus how each guess looks, and which of the four values are the car's own, not a pillar's."""
  inner, outer = view.inner + PILLAR_MARGIN, view.outer - PILLAR_MARGIN
  cut_inner, cut_outer = seen[..., 0] <= inner, seen[..., 1] >= outer
  used = np.stack(np.broadcast_arrays(
    # Against a pillar both the measurement and the guess are cut off: agreement there says nothing about position.
    ~(cut_inner & (looks[..., 0] <= inner)),
    ~(cut_outer & (looks[..., 1] >= outer)),
    # A cut-off car may show less than its full height, never more: a taller box than expected still means a nearer car.
    ~(cut_inner | cut_outer) | (seen[..., 2] > looks[..., 2]),
    # The lower a car's wheels, the nearer it is, however tall it is.
    np.isfinite(seen[..., 3]) & (seen[..., 1] < WHEELS_OUTER) & (np.minimum(seen[..., 3], looks[..., 3]) < WHEELS_HIDDEN),
  ), -1)
  looks = np.concatenate((looks[..., :3], np.minimum(looks[..., 3:], WHEELS_HIDDEN + 3)), -1)
  return np.where(used, seen - looks, 0.0), used


@lru_cache(maxsize=16)
def _first_table(view: View, size: tuple[float, float, float]) -> np.ndarray:
  """What each first guess would look like: sideways distance x position x (inner, outer, log height, wheels)."""
  return _predict(view.sign * FIRST_POSITIONS, np.array(FIRST_GUESSES)[:, None], view.sign, np.array(size))


def first_costs(detection: Detection, view: View, size: tuple[float, float, float]) -> np.ndarray:
  """The mismatch of every first guess, before its position is adjusted to the detection."""
  residual, used = _compare(_first_table(view, size), _seen([detection])[0], view)
  return np.where(used, residual ** 2 / NOISE, 1.0).sum(-1)  # An edge that cannot be compared costs as much as a typical one.


@dataclass
class Guess:
  """One possible reading of a car. Its first few boxes fit both a near slow car and a far fast one."""
  state: np.ndarray
  covariance: np.ndarray
  weight: float  # Log likelihood so far.
  size: tuple[float, float, float] = CAR
  newcomer: bool = False  # Another car than the one followed so far: what is known about that one's size does not apply.


class Batch:
  """Many guesses at once: one numpy call for all of them costs about as much as one call for each."""

  def __init__(self, guesses: list[Guess]):
    self.guesses = guesses
    self.states = np.array([guess.state for guess in guesses]).reshape(-1, 3)
    self.covariances = np.array([guess.covariance for guess in guesses]).reshape(-1, 3, 3)
    self.sizes = np.array([guess.size for guess in guesses]).reshape(-1, 3)

  def _store(self) -> None:
    for guess, state, covariance in zip(self.guesses, self.states, self.covariances, strict=True):
      guess.state, guess.covariance = state, covariance

  def predict(self, dt: float, speed_change: float) -> None:
    f = np.array([[1, dt, 0], [0, 1, 0], [0, 0, 1]])
    q, a = np.zeros((3, 3)), ACCELERATION ** 2
    q[:2, :2] = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * a
    q[2, 2] = LATERAL_DRIFT ** 2 * dt
    self.states = self.states @ f.T
    self.states[:, 1] -= speed_change  # Our own braking is not the other car's.
    self.covariances = f @ self.covariances @ f.T + q
    self._store()

  def shown(self, view: View) -> np.ndarray:
    return _shown(_predict(self.states[:, 0], self.states[:, 2], view.sign, self.sizes), view)

  def _measure(self, view: View, seen: np.ndarray):
    """For `seen` of shape (guesses or 1, detections, 4): looks, residual, used, Jacobian and noise of the residual."""
    step = np.array([[0.0, 0.0], [0.05, 0.0], [0.0, 0.05]])[..., None]
    here, moved_s, moved_y = _predict(self.states[:, 0] + step[:, 0], self.states[:, 2] + step[:, 1], view.sign, self.sizes)
    residual, used = _compare(here[:, None], seen, view)
    slopes = np.stack(((moved_s - here) / 0.05, np.zeros_like(here), (moved_y - here) / 0.05), -1)[:, None]
    jacobian = np.where(used[..., None], slopes, 0.0)
    noise = np.where(used, NOISE, 1.0)  # An unused value has no residual, no slope and noise 1: it changes nothing.
    return here, residual, used.sum(-1), jacobian, noise[..., None] * np.eye(4)

  def mismatches(self, view: View, detections: list[Detection]) -> np.ndarray:
    """Guesses x detections: squared mismatch per measured value."""
    here, residual, count, jacobian, noise = self._measure(view, _seen(detections)[None])
    spread = jacobian @ self.covariances[:, None] @ np.swapaxes(jacobian, -1, -2) + noise
    distance = (residual * np.linalg.solve(spread, residual[..., None])[..., 0]).sum(-1)
    result = np.where(count > 0, distance / np.maximum(count, 1), 1.0)
    return np.where(_shown(here, view)[:, None] < -6, np.inf, result)

  def update(self, view: View, detections: list[Detection]) -> None:
    """One detection for each guess."""
    residual, count, jacobian, noise = (part[:, 0] for part in self._measure(view, _seen(detections)[:, None])[1:])
    turned = np.swapaxes(jacobian, -1, -2)
    spread = jacobian @ self.covariances @ turned + noise
    distance = (residual * np.linalg.solve(spread, residual[..., None])[..., 0]).sum(-1)
    # Relative to the noise, so that measuring fewer edges is neither a reward nor a penalty.
    surprise = np.log(np.linalg.det(spread) / np.linalg.det(noise))
    gain = np.swapaxes(np.linalg.solve(spread, jacobian @ self.covariances), -1, -2)
    self.states = self.states + (gain @ residual[..., None])[..., 0]
    self.states[:, 2] = np.clip(self.states[:, 2], 0.8, 30.0)
    left = np.eye(3) - gain @ jacobian
    self.covariances = left @ self.covariances @ np.swapaxes(left, -1, -2) + gain @ noise @ np.swapaxes(gain, -1, -2)
    for guess, change in zip(self.guesses, 0.5 * np.minimum(distance, 25.0 * count) + 0.5 * surprise, strict=True):
      guess.weight -= float(change)
    self._store()


@dataclass
class Track:
  id: int
  guesses: list[Guess]  # Best first.
  born: float
  last_seen: float
  hits: int = 1
  wheels_seen: int = 0  # Boxes that showed where the car stands.
  shape: float = 0.0  # Average width over height, of boxes ahead of us that nothing cut off.
  shapes_seen: int = 0
  narrow: bool = False
  tall: float = 0.0  # m, average over the same boxes when they show the wheels.
  talls_seen: int = 0
  cameras: dict[str, float] = field(default_factory=dict)  # Last time each camera saw it.
  confirmed: bool = False
  trust: float = 0.0  # Walls and shadows are seen weakly and on and off, cars clearly and steadily.
  trusted: bool = False
  best_score: float = 0.0  # Of this moment, over the cameras.
  road: Road = UNKNOWN
  sizes: dict[tuple[float, float, float], float] = field(default_factory=dict)  # Best weight of each size, below the best of all.

  def _best_of_sizes(self) -> dict[tuple[float, float, float], float]:
    best: dict[tuple[float, float, float], float] = {}
    for guess in self.guesses:
      if guess.newcomer:
        continue
      best[guess.size] = max(guess.weight, best.get(guess.size, -np.inf))
    return best

  @property
  def state(self) -> np.ndarray:
    return self.guesses[0].state

  @property
  def kind(self) -> str:
    """For the picture on the screen only. By size alone many cars pass for a truck or a motorcycle for a while, so
    one must also look the part ahead of us, on average. When in doubt it is a car."""
    size = self.guesses[0].size
    if size == MOTORCYCLE:
      return "motorcycle" if self.narrow else "car"
    if size == CAR or self.talls_seen < LOOKS_NEEDED:
      return "car"
    return "truck" if self.tall > TRUCK_TALL else "van" if self.tall > VAN_TALL else "car"

  @property
  def covariance(self) -> np.ndarray:
    return self.guesses[0].covariance

  def update(self, detection: Detection, view: View, now: float) -> None:
    """After Batch.update adjusted the guesses to this detection."""
    if not shows_wheels(detection):  # Then no size fits really better: small misfits must not add up to one.
      best = self._best_of_sizes()
      for guess in self.guesses:
        if not guess.newcomer:
          guess.weight += self.sizes.get(guess.size, 0.0) + max(best.values()) - best[guess.size]
    self.wheels_seen += shows_wheels(detection)
    if view.camera == "wide" and detection.outer < NARROW_OUTER and detection.inner > view.inner + 1:
      shape = math.radians(detection.outer - detection.inner) / detection.height
      self.shapes_seen += 1
      self.shape += (shape - self.shape) * max(LOOKS_SHARE, 1 / self.shapes_seen)
      self.narrow = self.shapes_seen >= LOOKS_NEEDED and self.shape < (STILL_NARROW if self.narrow else NARROW)
      below = detection.wheels - CAMERA_PITCH * math.cos(math.radians(detection.inner))
      if WHEELS_TOO_FAR < below and detection.wheels < WHEELS_HIDDEN:
        self.talls_seen += 1
        self.tall += (CAMERA_HEIGHT * detection.height / math.radians(below) - self.tall) * max(LOOKS_SHARE, 1 / self.talls_seen)
    # Without wheels a truck looks just like a car at half the distance: keep both, and take it for the nearer car.
    told_apart = self.wheels_seen >= WHEELS_NEEDED
    self.guesses.sort(key=lambda guess: (not told_apart and guess.size != CAR, -guess.weight))
    kept: dict[tuple[float, float, float], float] = {}
    guesses = []
    if self.guesses[0].newcomer:  # Another car took over: start learning its size.
      self.guesses = [guess for guess in self.guesses if guess.newcomer or guess.size != CAR]
      for guess in self.guesses:
        guess.newcomer = False
      self.wheels_seen = int(shows_wheels(detection))
      told_apart = False
    for guess in self.guesses:
      if guess.newcomer:
        if guess.weight <= self.guesses[0].weight - UNLIKELY:
          continue
      elif guess.size not in kept:  # The best of its size always stays: far away a car can pass for a truck for a while.
        guess.weight = max(guess.weight, self.guesses[0].weight - SECOND_THOUGHTS) if told_apart else guess.weight
        kept[guess.size] = max(guess.weight, self.guesses[0].weight) if told_apart else guess.weight
      elif guess.weight <= kept[guess.size] - UNLIKELY:
        continue
      guesses.append(guess)
    self.guesses = guesses
    self.remember_sizes()
    if self.last_seen != now:
      self.hits += 1
    self.last_seen = now
    self.cameras[view.camera] = now
    self.best_score = max(self.best_score, detection.score)

  def remember_sizes(self) -> None:
    best = self._best_of_sizes()
    self.sizes = {size: weight - max(best.values()) for size, weight in best.items()}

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
    return "along" if speed > MOVING else "oncoming" if speed < -MOVING else "still"

  def in_traffic(self, ego_speed: float) -> bool:
    """Worth a warning: not a parked car we drive past, nor one coming the other way."""
    heading = self.heading(ego_speed)
    return heading == "along" or (heading == "still" and ego_speed < SLOW)


class SideTracker:
  """One side of the car. Call `step` once per frame time with that side's detections from each camera."""

  def __init__(self, views: tuple[View, ...]):
    self.views = views
    self.tracks: list[Track] = []
    self.now: float | None = None
    self.ego_speed = 0.0
    self.next_id = 1

  @staticmethod
  def _newcomer(track: Track, detection: Detection, view: View) -> list[Guess]:
    """Where a car would be if this box were its first, nearer than the track so far."""
    best, guesses = max(guess.weight for guess in track.guesses), []
    for y, row in zip(FIRST_GUESSES, first_costs(detection, view, CAR), strict=True):
      if y < track.state[2] - 1:
        state = np.array([view.sign * FIRST_POSITIONS[np.argmin(row)], track.state[1], y])
        guesses.append(Guess(state, np.diag([4.0, FIRST_SPEED ** 2, (0.2 * y) ** 2]), best - 0.5 * float(row.min()) - NEWCOMER_PENALTY, newcomer=True))
    return guesses

  def _start(self, detection: Detection, view: View, now: float) -> Track:
    guesses = []
    for size, penalty in ((CAR, 0.0), (VAN, LARGE_PENALTY), (TRUCK, LARGE_PENALTY), (MOTORCYCLE, MOTORCYCLE_PENALTY)):
      costs = first_costs(detection, view, size)
      for y, row in zip(FIRST_GUESSES, costs, strict=True):
        s = FIRST_POSITIONS[np.argmin(row)]
        guesses.append(Guess(np.array([view.sign * s, 0.0, y]), np.diag([4.0, FIRST_SPEED ** 2, (0.2 * y) ** 2]), -0.5 * row.min() - penalty, size))
    guesses.sort(key=lambda guess: (guess.size != CAR, -guess.weight))
    track = Track(self.next_id, guesses, now, now, cameras={view.camera: now}, best_score=detection.score)
    track.remember_sizes()
    self.next_id += 1
    return track

  def step(self, now: float, detections: dict[str, list[Detection]], ego_speed: float = 0.0,
           road: Road = UNKNOWN) -> list[Track]:
    """Return the cars being followed. One with `last_seen` before `now` is a prediction."""
    dt, change = (0.0, 0.0) if self.now is None else (now - self.now, ego_speed - self.ego_speed)
    self.now, self.ego_speed = now, ego_speed
    Batch([guess for track in self.tracks for guess in track.guesses]).predict(dt, change)
    seen = {view: [d for d in detections.get(view.camera, []) if d.score >= KEEP_SCORE and d.outer > view.inner and d.inner < view.outer]
            for view in reversed(self.views)}  # The cabin camera first: it sees the blind spot best.
    # Before any camera moves a track: how well each one's boxes fit it.
    first = {view: self._pairs(view, found) for view, found in seen.items() if found}
    fits = {view: {i: cost for cost, i, _ in reversed(pairs)} for view, pairs in first.items()}
    for number, (view, pairs) in enumerate(first.items()):
      found = seen[view]
      if number:
        pairs = self._pairs(view, found)
      # A poor match must not pull a car away from where another camera plainly sees it.
      pairs = [(cost, i, j) for cost, i, j in pairs
               if not any(fit.get(i, np.inf) < cost - (SURPRISE if self.tracks[i].confirmed else SURPRISE_NEW)
                          for other, fit in fits.items() if other != view)]
      used_tracks, used, newcomers = {}, set(), {}
      for cost, i, j in pairs:
        if cost < GATE and i not in used_tracks and j not in used:
          used_tracks[i] = found[j]
          if cost + self.tracks[i].confirmed > SURPRISE and not any(guess.newcomer for guess in self.tracks[i].guesses):
            newcomers[i] = self._newcomer(self.tracks[i], found[j], view)
          used.add(j)
      if used_tracks:
        matched = [(guess, d) for i, d in used_tracks.items() for guess in self.tracks[i].guesses]
        Batch([guess for guess, _ in matched]).update(view, [d for _, d in matched])
        for i, d in used_tracks.items():
          self.tracks[i].guesses += newcomers.get(i, [])
          self.tracks[i].update(d, view, now)
      for j, detection in enumerate(found):
        # A second box on a car that is already followed is not another car.
        if j in used or detection.score < BIRTH_SCORE or any(cost < GATE for cost, _, k in pairs if k == j):
          continue
        self.tracks.append(self._start(detection, view, now))
    in_view = self._in_view()
    for track in self.tracks:
      track.road = road
      if track.last_seen == now or in_view[track.id]:
        track.trust += (track.best_score - track.trust) * (1 - np.exp(-(dt or 0.05) / TRUST_TIME))
      track.trusted = track.trust > (DOUBTED if track.trusted else TRUSTED)
      track.best_score = 0.0
      track.confirmed |= track.hits >= CONFIRM_HITS
    self.tracks = [t for t in self.tracks if self._alive(t, now, in_view[t.id])]
    return [t for t in self.tracks if t.confirmed]

  def _pairs(self, view: View, found: list[Detection]) -> list[tuple[float, int, int]]:
    """(cost, track, detection), cheapest first."""
    if not self.tracks:
      return []
    guesses = [guess for track in self.tracks for guess in track.guesses]
    worse = np.array([max(track.guesses[0].weight - guess.weight, 0.0) for track in self.tracks for guess in track.guesses])
    costs = Batch(guesses).mismatches(view, found) + worse[:, None]
    starts = np.cumsum([0, *(len(track.guesses) for track in self.tracks[:-1])])
    best = np.minimum.reduceat(costs, starts, axis=0) - np.array([track.confirmed for track in self.tracks])[:, None]
    return sorted((cost, i, j) for i, row in enumerate(best.tolist()) for j, cost in enumerate(row))

  def _in_view(self) -> dict[int, bool]:
    """By track: whether some camera should plainly see it."""
    batch = Batch([track.guesses[0] for track in self.tracks])
    shown = np.max([batch.shown(view) for view in self.views], axis=0)
    return dict(zip([track.id for track in self.tracks], (shown > 10).tolist(), strict=True))

  def _alive(self, track: Track, now: float, in_view: bool) -> bool:
    missed = now - track.last_seen
    if not track.confirmed:
      return missed < MISSED_NEW
    if missed < MISSED_VISIBLE:
      return True
    between = abs(track.state[0]) < 6
    return not in_view and between and missed < MISSED_HIDDEN and track.covariance[0, 0] < MAX_POSITION_ERROR ** 2
