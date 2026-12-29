"""Moving silhouettes at the screen's edges for the car tracker: one per vehicle in the lane beside ours.

The higher it is, the further ahead the vehicle; at the bottom it is alongside or just behind. Its length is to that same
scale. White is a vehicle being followed, red is one in the blind spot. The more solid, the surer the tracker is of it.
"""
import numpy as np
import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.sunnypilot.onroad.silhouettes import EDGE, drawn_size, silhouette

TOP_AHEAD, BOTTOM_AHEAD = 32.0, -6.0  # m from the cameras to the top and bottom of the screen. Vehicles are kept whole on it.
MARGIN = 0.004  # Of the screen's width, to its edge.
SHOWN_AHEAD = 40.0  # Cars further ahead are not shown.
FOLLOWED_COLOR, WARNING_COLOR = (255, 255, 255), (255, 40, 40)
UNSURE, SURE = 0.25, 0.9  # Confidence of the faintest and the most solid bars; the tracker drops most cars below 0.25.
FOLLOWED_ALPHA, WARNING_ALPHA = (0.2, 0.85), (0.6, 1.0)  # At those two. An unsure warning still has to be noticed.
FADE_SECONDS, MOVE_SECONDS, CONFIDENCE_SECONDS = 0.15, 0.12, 0.3


def middle(ahead: float, kind: str) -> float:
  """Height of the vehicle's middle on the screen as a share of it, 0 at the top."""
  half = (drawn_size(kind)[0] / 2 + EDGE) / (TOP_AHEAD - BOTTOM_AHEAD)
  return float(np.clip((TOP_AHEAD - ahead) / (TOP_AHEAD - BOTTOM_AHEAD), half, 1 - half))


def bar_alpha(confidence: float, red: float) -> float:
  """`red`: 0 for a followed car to 1 for a warning."""
  followed, warning = (np.interp(confidence, (UNSURE, SURE), alphas) for alphas in (FOLLOWED_ALPHA, WARNING_ALPHA))
  return float(followed + (warning - followed) * red)


class _Bar:
  def __init__(self, car, dt: float):
    self.left = bool(car.left)
    self.kind = str(car.kind)
    self.middle = FirstOrderFilter(middle(car.ahead, self.kind), MOVE_SECONDS, dt)
    self.shown = FirstOrderFilter(0.0, FADE_SECONDS, dt)
    self.red = FirstOrderFilter(1.0 if car.warning else 0.0, FADE_SECONDS, dt)
    self.confidence = FirstOrderFilter(car.confidence, CONFIDENCE_SECONDS, dt)


class TrackerBars:
  def __init__(self, dt: float):
    self._dt = dt
    self._bars: dict[tuple[bool, int], _Bar] = {}
    self._warned: set[bool] = set()
    self._textures: dict[tuple[str, float], rl.Texture] = {}

  def update(self, cars) -> None:
    current = {(bool(car.left), int(car.id)): car for car in cars if car.ahead <= SHOWN_AHEAD or car.warning}
    self._warned = {left for (left, _), car in current.items() if car.warning}
    for key, car in current.items():
      bar = self._bars.setdefault(key, _Bar(car, self._dt))
      bar.kind = str(car.kind)
      bar.middle.update(middle(car.ahead, bar.kind))
      bar.red.update(1.0 if car.warning else 0.0)
      bar.confidence.update(car.confidence)
      bar.shown.update(1.0)
    for key in [key for key in self._bars if key not in current]:
      if self._bars[key].shown.update(0.0) < 0.02:
        del self._bars[key]

  def warns(self, *, left: bool) -> bool:
    return left in self._warned

  def _texture(self, kind: str, pixels_per_m: float) -> rl.Texture:
    key = kind, pixels_per_m
    if key not in self._textures:
      picture = silhouette(kind, pixels_per_m)
      image = rl.Image(None, picture.shape[1], picture.shape[0], 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)
      self._textures[key] = rl.load_texture_from_image(image)
      rl.update_texture(self._textures[key], np.ascontiguousarray(picture))
      rl.set_texture_filter(self._textures[key], rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
    return self._textures[key]

  def render(self, rect: rl.Rectangle) -> None:
    pixels_per_m = rect.height / (TOP_AHEAD - BOTTOM_AHEAD)
    for bar in sorted(self._bars.values(), key=lambda bar: bar.red.x):  # Warnings on top.
      texture = self._texture(bar.kind, pixels_per_m)
      margin = MARGIN * rect.width
      x = rect.x + (margin if bar.left else rect.width - margin - texture.width)
      y = rect.y + bar.middle.x * rect.height - texture.height / 2
      color = [round(a + (b - a) * bar.red.x) for a, b in zip(FOLLOWED_COLOR, WARNING_COLOR, strict=True)]
      alpha = bar.shown.x * bar_alpha(bar.confidence.x, bar.red.x)
      rl.draw_texture_ex(texture, rl.Vector2(x, y), 0.0, 1.0, rl.Color(*color, int(255 * alpha)))
