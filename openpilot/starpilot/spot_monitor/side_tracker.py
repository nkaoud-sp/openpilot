"""Follow cars along one side of ours, across the wide and cabin cameras (experimental, not running on the device).

A detection is two bearings, the car's inner and outer edges, plus an apparent height. A Kalman filter per car keeps
`s` (m, the car's centre, positive ahead of the cameras), `v` (m/s relative to us) and `y` (m from the cameras to the
car's near side). Both cameras update the same state, so a car is handed over by position, not by looks.

The lens is an equidistant fisheye (bearing proportional to distance from the centre), not the pinhole that
common/transformations/camera.py assumes. Nine cars passing a parked recording fit it within 1.3 degrees on both cameras,
at that file's focal length and with the device straight ahead. So the wide camera sees almost exactly sideways, and only
a few degrees are hidden between the two cameras: a car beside us is nearly always partly in view.

Coarse on purpose: cars are 4.7 x 1.8 m, the road is straight, and lane changes are only slow drifts of `y`.
"""

from dataclasses import dataclass, field

import numpy as np

from openpilot.starpilot.spot_monitor.side_windows import FRAME_SIZE, INPUT_SIZE, WINDOWS

LENGTH, WIDTH, HEIGHT = 4.7, 1.8, 1.75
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
NEXT_LANE = 5.0  # Near side closer than this is the next lane.
ACCELERATION = 2.0  # m/s^2 a car may speed up or slow down against the constant-speed prediction.
LATERAL_DRIFT = 0.3  # m per square root of a second.
NOISE = np.array([2.5, 2.5, 0.3]) ** 2  # Inner and outer bearing in degrees, log height.
PILLAR_MARGIN = 3.0  # Degrees: a box ending this close to a pillar is cut off by it.
FIRST_GUESSES = (2.0, 3.0, 4.5, 6.5, 9.0, 13.0, 18.0)  # m sideways.
FIRST_POSITIONS = np.arange(-3.0, 45.0, 1.0)  # m along the way the camera looks.
FIRST_SPEED = 12.0  # m/s relative, standard deviation.
UNLIKELY = 8.0  # A guess this much less likely (log) than the best is dropped.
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


def from_box(box, camera: str, side: str) -> Detection:
  """`box` is x0, y0, x1, y1, score in INPUT_SIZE pixels of the car side's window."""
  x0, _, x1, _ = WINDOWS[camera, CAMERA_SIDES[side][camera]]
  scale = (x1 - x0) / INPUT_SIZE[0]
  bearings = sorted(np.degrees(abs(x0 + np.asarray(box[[0, 2]]) * scale - FRAME_SIZE[0] / 2) / FOCAL))
  return Detection(bearings[0], bearings[1], max((box[3] - box[1]) * scale / FOCAL, 1e-3), float(box[4]))


def expected(state: np.ndarray, view: View) -> np.ndarray:
  """Inner bearing, outer bearing and log height of a car in this state, as if nothing blocked the view."""
  s, y = view.sign * state[0], state[2]
  near, far = s - LENGTH / 2, s + LENGTH / 2
  end = max(near, 0.3)
  angle = np.arctan2(y, end)
  # A fisheye stretches things upwards away from its axis, by angle / sin(angle).
  height = HEIGHT / np.hypot(end, y) * angle / np.sin(angle)
  return np.array([np.degrees(np.arctan2(y, far)), np.degrees(np.arctan2(y + (WIDTH if near > 0 else 0), near)), np.log(height)])


def visible(state: np.ndarray, view: View) -> float:
  """Degrees of the car this view should show."""
  inner, outer, _ = expected(state, view)
  return min(outer, view.outer) - max(inner, view.inner)


def measure(state: np.ndarray, detection: Detection, view: View):
  """Residual, Jacobian and noise of the edges that are the car's own, not a pillar's."""
  guess = expected(state, view)
  # Against a pillar both the measurement and the guess are cut off: agreement there says nothing about position.
  clipped = detection.inner <= view.inner + PILLAR_MARGIN, detection.outer >= view.outer - PILLAR_MARGIN
  rows = []
  if not (clipped[0] and guess[0] <= view.inner + PILLAR_MARGIN):
    rows.append(0)
  if not (clipped[1] and guess[1] >= view.outer - PILLAR_MARGIN):
    rows.append(1)
  # A cut-off car may show less than its full height, never more: a taller box than expected still means a nearer car.
  if not any(clipped) or np.log(detection.height) > guess[2]:
    rows.append(2)
  jacobian = np.zeros((3, 3))
  for j in (0, 2):
    moved = state.copy()
    moved[j] += 0.05
    jacobian[:, j] = (expected(moved, view) - guess) / 0.05
  seen = np.array([detection.inner, detection.outer, np.log(detection.height)])
  return (seen - guess)[rows], jacobian[rows], np.diag(NOISE[rows])


@dataclass
class Guess:
  """One possible reading of a car. Its first few boxes fit both a near slow car and a far fast one."""
  state: np.ndarray
  covariance: np.ndarray
  weight: float  # Log likelihood so far.

  def predict(self, dt: float) -> None:
    f = np.array([[1, dt, 0], [0, 1, 0], [0, 0, 1]])
    q, a = np.zeros((3, 3)), ACCELERATION ** 2
    q[:2, :2] = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * a
    q[2, 2] = LATERAL_DRIFT ** 2 * dt
    self.state = f @ self.state
    self.covariance = f @ self.covariance @ f.T + q

  def mismatch(self, detection: Detection, view: View) -> float:
    if visible(self.state, view) < -6:
      return np.inf
    residual, jacobian, noise = measure(self.state, detection, view)
    if not len(residual):
      return 1.0
    return float(residual @ np.linalg.solve(jacobian @ self.covariance @ jacobian.T + noise, residual)) / len(residual)

  def update(self, detection: Detection, view: View) -> None:
    residual, jacobian, noise = measure(self.state, detection, view)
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
  cameras: dict[str, float] = field(default_factory=dict)  # Last time each camera saw it.
  confirmed: bool = False
  trust: float = 0.0  # Walls and shadows are seen weakly and on and off, cars clearly and steadily.
  trusted: bool = False
  best_score: float = 0.0  # Of this moment, over the cameras.

  @property
  def state(self) -> np.ndarray:
    return self.guesses[0].state

  @property
  def covariance(self) -> np.ndarray:
    return self.guesses[0].covariance

  def mismatch(self, detection: Detection, view: View) -> float:
    return min(guess.mismatch(detection, view) + (self.guesses[0].weight - guess.weight) for guess in self.guesses)

  def update(self, detection: Detection, view: View, now: float) -> None:
    for guess in self.guesses:
      guess.update(detection, view)
    self.guesses.sort(key=lambda guess: -guess.weight)
    self.guesses = [guess for guess in self.guesses if guess.weight > self.guesses[0].weight - UNLIKELY]
    if self.last_seen != now:
      self.hits += 1
    self.last_seen = now
    self.cameras[view.camera] = now
    self.best_score = max(self.best_score, detection.score)

  @property
  def blind_spot(self) -> bool:
    return self.trusted and self.state[2] < NEXT_LANE and self.state[0] - LENGTH / 2 < ALERT_AHEAD and self.state[0] + LENGTH / 2 > ALERT_BEHIND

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
    for y in FIRST_GUESSES:
      costs = []
      for s in FIRST_POSITIONS:
        state = np.array([view.sign * s, 0.0, y])
        residual, _, noise = measure(state, detection, view)
        costs.append((float(residual ** 2 @ (1 / np.diag(noise))) + 3 - len(residual), s))
      cost, s = min(costs)
      guesses.append(Guess(np.array([view.sign * s, 0.0, y]), np.diag([4.0, FIRST_SPEED ** 2, (0.2 * y) ** 2]), -0.5 * cost))
    guesses.sort(key=lambda guess: -guess.weight)
    track = Track(self.next_id, guesses, now, now, cameras={view.camera: now}, best_score=detection.score)
    self.next_id += 1
    return track

  def step(self, now: float, detections: dict[str, list[Detection]], ego_speed: float = 0.0) -> list[Track]:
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
      if track.last_seen == now or self._in_view(track):
        track.trust += (track.best_score - track.trust) * (1 - np.exp(-(dt or 0.05) / TRUST_TIME))
      track.trusted = track.trust > (DOUBTED if track.trusted else TRUSTED)
      track.best_score = 0.0
      track.confirmed |= track.hits >= CONFIRM_HITS
    self.tracks = [t for t in self.tracks if self._alive(t, now)]
    return [t for t in self.tracks if t.confirmed]

  def _in_view(self, track: Track) -> bool:
    return max(visible(track.state, view) for view in self.views) > 10

  def _alive(self, track: Track, now: float) -> bool:
    missed = now - track.last_seen
    if not track.confirmed:
      return missed < 0.15
    if missed < MISSED_VISIBLE:
      return True
    between = abs(track.state[0]) < 6
    return not self._in_view(track) and between and missed < MISSED_HIDDEN and track.covariance[0, 0] < MAX_POSITION_ERROR ** 2
