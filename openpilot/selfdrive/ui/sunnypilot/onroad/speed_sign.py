"""The last speed limit sign the front wide camera read (starpilot/sign_reader), drawn as the sign itself.

A tap ignores that sign from now on, which turns it grey; a tap on the grey one uses it again. Holding it deletes what is saved of it.
The reader does all that (starpilot/sign_reader/runtime.py), here we only say what was touched.
"""
import math
import time

import raylib_nb as rl

from openpilot.cereal import messaging
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.onroad.hud_renderer import UI_CONFIG
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Mode as SpeedLimitMode
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached

RED, WHITE, BLACK = (235, 32, 32), (255, 255, 255), (0, 0, 0)
GREY_RED, GREY_WHITE, GREY_BLACK = (120, 120, 120), (185, 185, 185), (95, 95, 95)  # Of an ignored sign.
RADIUS = 80
RING = 0.78  # Inner edge of the red ring.
FADE_SECONDS = 0.2
REMEMBERED = 0.55  # How strongly a limit from an earlier drive is drawn: paler than a sign just read.
APART = 50  # Between two signs.
TOUCH_ROOM = APART / 2  # Around a sign, for the finger.
TAP_SECONDS = 0.7  # Longer is no tap any more; let go before HOLD_SECONDS and nothing happens.
HOLD_SECONDS = 2.0
PAUSE_SECONDS = 1.0  # After a touch, as the signs may change places.
MAX_AGE_SECONDS = 5.0  # Without news from the reader, its limit is not shown.


def sign_centre(rect: rl.Rectangle, *, metric: bool, limit_shown: bool) -> tuple[float, float]:
  """Right of the set speed; below it when openpilot's own speed limit is shown there."""
  width = UI_CONFIG.set_speed_width_metric if metric else UI_CONFIG.set_speed_width_imperial
  left, top = rect.x + 60 + (UI_CONFIG.set_speed_width_imperial - width) // 2, rect.y + 45
  if limit_shown:
    return left + width / 2, top + UI_CONFIG.set_speed_height + 30 + RADIUS
  return left + width + 40 + RADIUS, top + UI_CONFIG.set_speed_height / 2


class _Shown:
  """A sign on the screen, which fades in and out."""

  def __init__(self, ignored: bool):
    self.ignored = ignored
    self.limit = 0  # Kept while fading out.
    self.there = False
    self.strength = FirstOrderFilter(0.0, FADE_SECONDS, 1 / gui_app.target_fps)
    self.centre = rl.Vector2(0, 0)

  def update(self, limit: int, strength: float = 1.0) -> None:
    self.there = limit != 0
    self.limit = limit or self.limit
    self.strength.update(strength if limit else 0.0)


class SpeedSignRenderer:
  def __init__(self):
    self._font = gui_app.font(FontWeight.BOLD)
    self._used, self._ignored = _Shown(ignored=False), _Shown(ignored=True)
    self._touched: tuple[_Shown, int, float] | None = None  # Sign, limit, and since when.
    self._last_touch = self._last_update = -math.inf
    self._publisher: messaging.PubMaster | None = None

  def update(self) -> None:
    sm, now = ui_state.sm, time.monotonic()
    fresh = sm.seen["speedSignState"] and sm.valid["speedSignState"] and now - sm.recv_time["speedSignState"] < MAX_AGE_SECONDS
    state = sm["speedSignState"]
    self._used.update(int(state.limitKph) if fresh else 0, REMEMBERED if state.remembered else 1.0)
    self._ignored.update(int(state.ignoredKph) if fresh else 0)
    if now - self._last_update > PAUSE_SECONDS:
      self._touched = None  # We were not on the screen, and may have missed that the finger went up.
    self._last_update = now
    if self._touched is not None:
      sign, limit, since = self._touched
      if not sign.there or sign.limit != limit:
        self._touched = None  # Not the sign that was touched any more.
      elif now - since >= HOLD_SECONDS:
        self._send(sign, forget=True)

  def press(self, x: float, y: float) -> bool:
    """A finger comes down. Returns whether it is on a sign."""
    near = [(away, sign) for sign in (self._used, self._ignored) if sign.there
            and (away := math.hypot(x - sign.centre.x, y - sign.centre.y)) <= RADIUS + TOUCH_ROOM]
    if not near:
      return False
    now = time.monotonic()
    if now - self._last_touch >= PAUSE_SECONDS:
      sign = min(near, key=lambda item: item[0])[1]
      self._touched = (sign, sign.limit, now)
    return True

  def move(self, x: float, y: float, released: bool) -> None:
    if self._touched is None:
      return
    sign, _, since = self._touched
    if math.hypot(x - sign.centre.x, y - sign.centre.y) > RADIUS + TOUCH_ROOM:
      self._touched = None
    elif released:
      if time.monotonic() - since <= TAP_SECONDS:
        self._send(sign, forget=False)
      self._touched = None

  def _send(self, sign: _Shown, forget: bool) -> None:
    self._touched, self._last_touch = None, time.monotonic()
    if self._publisher is None:
      self._publisher = messaging.PubMaster(["speedSignTouch"])
    message = messaging.new_message("speedSignTouch", valid=True)
    touch = message.speedSignTouch
    touch.limitKph, touch.ignored, touch.forget = sign.limit, sign.ignored, forget
    self._publisher.send("speedSignTouch", message)

  def render(self, rect: rl.Rectangle) -> None:
    x, y = sign_centre(rect, metric=ui_state.is_metric, limit_shown=ui_state.speed_limit_mode != SpeedLimitMode.off)
    self._used.centre = rl.Vector2(x, y)
    self._ignored.centre = rl.Vector2(x + 2 * RADIUS + APART if self._used.there else x, y)  # Beside the one that applies.
    for sign in (self._ignored, self._used):
      if sign.limit and sign.strength.x >= 0.02:
        self._draw(sign)
    if self._touched is not None:
      sign, _, since = self._touched
      if (held := time.monotonic() - since) > TAP_SECONDS / 2:
        rl.draw_ring(sign.centre, RADIUS + 6, RADIUS + 20, -90, -90 + 360 * min(held / HOLD_SECONDS, 1.0), 48, rl.Color(*WHITE, 230))

  def _draw(self, sign: _Shown) -> None:
    colors = (GREY_RED, GREY_WHITE, GREY_BLACK) if sign.ignored else (RED, WHITE, BLACK)
    red, white, black = (rl.Color(*color, int(255 * sign.strength.x)) for color in colors)
    rl.draw_circle_v(sign.centre, RADIUS, white)
    rl.draw_ring(sign.centre, RADIUS * RING, RADIUS, 0, 360, 48, red)
    text, size = str(sign.limit), 78 if sign.limit < 100 else 62
    space = measure_text_cached(self._font, text, size)
    rl.draw_text_ex(self._font, text, rl.Vector2(sign.centre.x - space.x / 2, sign.centre.y - space.y / 2), size, 0, black)
