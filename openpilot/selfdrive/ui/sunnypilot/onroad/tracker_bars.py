"""Moving edge bars for the car tracker: one per car in the lane beside ours.

The higher the bar, the further ahead the car; at the bottom it is alongside or just behind. White is a car being followed,
red is one in the blind spot. The more solid the bar, the surer the tracker is of the car.
"""
import numpy as np
import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter

BAR_WIDTH, BAR_HEIGHT = 0.015, 0.1  # Of the screen. This height is 3.8 m of road; cars in a queue are 6 to 7 m apart.
TOP_AHEAD, BOTTOM_AHEAD = 30.0, -4.0  # m from the cameras to the car's middle with the bar at the top and at the bottom.
SHOWN_AHEAD = 40.0  # Cars further ahead have no bar.
OUTLINE = 3
FOLLOWED_COLOR, WARNING_COLOR = (255, 255, 255), (255, 40, 40)
UNSURE, SURE = 0.25, 0.9  # Confidence of the faintest and the most solid bars; the tracker drops most cars below 0.25.
FOLLOWED_ALPHA, WARNING_ALPHA = (0.2, 0.85), (0.6, 1.0)  # At those two. An unsure warning still has to be noticed.
FADE_SECONDS, MOVE_SECONDS, CONFIDENCE_SECONDS = 0.15, 0.12, 0.3


def bar_top(ahead: float) -> float:
  """Top of the bar as a share of the screen's height, from 0 to 1 - BAR_HEIGHT."""
  return float(np.clip((TOP_AHEAD - ahead) / (TOP_AHEAD - BOTTOM_AHEAD), 0.0, 1.0)) * (1 - BAR_HEIGHT)


def bar_alpha(confidence: float, red: float) -> float:
  """`red`: 0 for a followed car to 1 for a warning."""
  followed, warning = (np.interp(confidence, (UNSURE, SURE), alphas) for alphas in (FOLLOWED_ALPHA, WARNING_ALPHA))
  return float(followed + (warning - followed) * red)


class _Bar:
  def __init__(self, car, dt: float):
    self.left = bool(car.left)
    self.top = FirstOrderFilter(bar_top(car.ahead), MOVE_SECONDS, dt)
    self.shown = FirstOrderFilter(0.0, FADE_SECONDS, dt)
    self.red = FirstOrderFilter(1.0 if car.warning else 0.0, FADE_SECONDS, dt)
    self.confidence = FirstOrderFilter(car.confidence, CONFIDENCE_SECONDS, dt)


class TrackerBars:
  def __init__(self, dt: float):
    self._dt = dt
    self._bars: dict[tuple[bool, int], _Bar] = {}
    self._warned: set[bool] = set()

  def update(self, cars) -> None:
    current = {(bool(car.left), int(car.id)): car for car in cars if car.ahead <= SHOWN_AHEAD or car.warning}
    self._warned = {left for (left, _), car in current.items() if car.warning}
    for key, car in current.items():
      bar = self._bars.setdefault(key, _Bar(car, self._dt))
      bar.top.update(bar_top(car.ahead))
      bar.red.update(1.0 if car.warning else 0.0)
      bar.confidence.update(car.confidence)
      bar.shown.update(1.0)
    for key in [key for key in self._bars if key not in current]:
      if self._bars[key].shown.update(0.0) < 0.02:
        del self._bars[key]

  def warns(self, *, left: bool) -> bool:
    return left in self._warned

  def render(self, rect: rl.Rectangle) -> None:
    width = max(rect.width * BAR_WIDTH, 8)
    for bar in sorted(self._bars.values(), key=lambda bar: bar.red.x):  # Warnings on top.
      red = bar.red.x
      alpha = bar.shown.x * bar_alpha(bar.confidence.x, red)
      x = rect.x if bar.left else rect.x + rect.width - width
      box = rl.Rectangle(x, rect.y + bar.top.x * rect.height, width, BAR_HEIGHT * rect.height)
      # A dark edge keeps a white bar visible against a bright sky.
      edge = rl.Rectangle(box.x - OUTLINE, box.y - OUTLINE, box.width + 2 * OUTLINE, box.height + 2 * OUTLINE)
      rl.draw_rectangle_rounded(edge, 0.5, 8, rl.Color(0, 0, 0, int(130 * alpha)))
      color = [round(a + (b - a) * red) for a, b in zip(FOLLOWED_COLOR, WARNING_COLOR, strict=True)]
      rl.draw_rectangle_rounded(box, 0.5, 8, rl.Color(*color, int(255 * alpha)))
