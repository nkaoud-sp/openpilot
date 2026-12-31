"""The last speed limit sign the front wide camera read (starpilot/sign_reader), drawn as the sign itself."""
import time

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.onroad.hud_renderer import UI_CONFIG
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Mode as SpeedLimitMode
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached

RED, WHITE, BLACK = (235, 32, 32), (255, 255, 255), (0, 0, 0)
RADIUS = 80
RING = 0.78  # Inner edge of the red ring.
FADE_SECONDS = 0.2
REMEMBERED = 0.55  # How strongly a limit from an earlier drive is drawn: paler than a sign just read.
MAX_AGE_SECONDS = 5.0  # Without news from the reader, its limit is not shown.


def sign_centre(rect: rl.Rectangle, *, metric: bool, limit_shown: bool) -> tuple[float, float]:
  """Right of the set speed; below it when openpilot's own speed limit is shown there."""
  width = UI_CONFIG.set_speed_width_metric if metric else UI_CONFIG.set_speed_width_imperial
  left, top = rect.x + 60 + (UI_CONFIG.set_speed_width_imperial - width) // 2, rect.y + 45
  if limit_shown:
    return left + width / 2, top + UI_CONFIG.set_speed_height + 30 + RADIUS
  return left + width + 40 + RADIUS, top + UI_CONFIG.set_speed_height / 2


class SpeedSignRenderer:
  def __init__(self):
    self._font = gui_app.font(FontWeight.BOLD)
    self._shown = FirstOrderFilter(0.0, FADE_SECONDS, 1 / gui_app.target_fps)
    self.display_id = self.dismissed_id = ""
    self.pending_notice_id = ""
    self.notice_until = 0.0
    self.centre = None
    self.limit = 0  # Kept while fading out.

  def update(self) -> None:
    sm = ui_state.sm
    fresh = sm.seen["speedSignState"] and sm.valid["speedSignState"] and time.monotonic() - sm.recv_time["speedSignState"] < MAX_AGE_SECONDS
    if fresh and self.pending_notice_id and sm["speedSignState"].dismissedId == self.pending_notice_id:
      self.notice_until = time.monotonic() + 2.0
      self.pending_notice_id = ""
    limit = int(sm["speedSignState"].limitKph) if fresh else 0
    self.display_id = sm["speedSignState"].displayId if limit else ""
    if self.display_id and self.display_id == self.dismissed_id:
      self.limit = limit = 0
    if limit:
      self.limit = limit
    self._shown.update((REMEMBERED if sm["speedSignState"].remembered else 1.0) if limit else 0.0)

  def dismiss_at(self, pos) -> bool:
    if not self.display_id or self.centre is None or (pos.x - self.centre.x)**2 + (pos.y - self.centre.y)**2 > RADIUS**2:
      return False
    ui_state.params.put("DismissSpeedSign", self.display_id)
    self.pending_notice_id = self.dismissed_id = self.display_id
    self.limit, self.centre = 0, None
    return True

  def render(self, rect: rl.Rectangle) -> None:
    self.centre = None
    if time.monotonic() < self.notice_until:
      x, y = sign_centre(rect, metric=ui_state.is_metric, limit_shown=ui_state.speed_limit_mode != SpeedLimitMode.off)
      text, size = "Speed Limit Deleted", 28
      space = measure_text_cached(self._font, text, size)
      pill = rl.Rectangle(max(rect.x, x - space.x / 2 - 16), y + RADIUS + 8, space.x + 32, space.y + 16)
      rl.draw_rectangle_rounded(pill, 1.0, 12, rl.Color(180, 24, 24, 255))
      rl.draw_text_ex(self._font, text, rl.Vector2(pill.x + 16, pill.y + 8), size, 0, rl.WHITE)
    if not self.limit or self._shown.x < 0.02:
      return
    red, white, black = (rl.Color(*color, int(255 * self._shown.x)) for color in (RED, WHITE, BLACK))
    centre = rl.Vector2(*sign_centre(rect, metric=ui_state.is_metric, limit_shown=ui_state.speed_limit_mode != SpeedLimitMode.off))
    self.centre = centre
    rl.draw_circle_v(centre, RADIUS, white)
    rl.draw_ring(centre, RADIUS * RING, RADIUS, 0, 360, 48, red)
    text, size = str(self.limit), 78 if self.limit < 100 else 62
    space = measure_text_cached(self._font, text, size)
    rl.draw_text_ex(self._font, text, rl.Vector2(centre.x - space.x / 2, centre.y - space.y / 2), size, 0, black)
