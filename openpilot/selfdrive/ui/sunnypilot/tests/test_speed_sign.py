from types import SimpleNamespace

import pytest
import raylib_nb as rl

from openpilot.selfdrive.ui.sunnypilot.onroad import speed_sign
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Mode

RECT = rl.Rectangle(30, 30, 2100, 1020)


class Messages(dict):
  seen, valid, recv_time = {"speedSignState": True}, {"speedSignState": True}, {"speedSignState": 100.0}


@pytest.fixture
def screen(monkeypatch):
  """What is written, and the state behind it."""
  written, now = [], [100.0]
  state = SimpleNamespace(sm=Messages(speedSignState=SimpleNamespace(displayId="sign", dismissedId="", limitKph=0, remembered=False)), is_metric=True, speed_limit_mode=Mode.off)
  monkeypatch.setattr(speed_sign, "ui_state", state)
  monkeypatch.setattr(speed_sign, "time", SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(speed_sign, "gui_app", SimpleNamespace(font=lambda _weight: None, target_fps=20))
  monkeypatch.setattr(speed_sign, "measure_text_cached", lambda _font, text, size: rl.Vector2(len(text) * size / 2, size))
  for name in ("draw_circle_v", "draw_ring", "draw_rectangle_rounded"):
    monkeypatch.setattr(speed_sign.rl, name, lambda *_: None)
  monkeypatch.setattr(speed_sign.rl, "draw_text_ex", lambda _font, text, *_: written.append(text))
  renderer = speed_sign.SpeedSignRenderer()

  def show(limit, seconds=2.0):
    state.sm["speedSignState"].limitKph = limit
    for _ in range(int(seconds * 20)):
      renderer.update()
    written.clear()
    renderer.render(RECT)
    return written
  return SimpleNamespace(show=show, now=now, renderer=renderer, state=state)


def test_the_sign_shows_the_limit_and_goes_with_it(screen):
  assert screen.show(0) == []
  assert screen.show(80) == ["80"] and screen.show(120) == ["120"]
  assert screen.show(0) == []


def test_a_remembered_limit_is_paler(screen):
  screen.show(80)
  read = screen.renderer._shown.x
  screen.state.sm["speedSignState"].remembered = True
  assert screen.show(80) == ["80"] and 0.4 < screen.renderer._shown.x < 0.7 < read


def test_nothing_is_shown_when_the_reader_is_silent(screen):
  assert screen.show(80) == ["80"]
  screen.now[0] += speed_sign.MAX_AGE_SECONDS + 1
  assert screen.show(80) == []


@pytest.mark.parametrize("metric", [True, False])
def test_the_sign_covers_neither_the_set_speed_nor_openpilots_limit(metric):
  x, y = speed_sign.sign_centre(RECT, metric=metric, limit_shown=False)
  left = RECT.x + 60 + (0 if not metric else (speed_sign.UI_CONFIG.set_speed_width_imperial - speed_sign.UI_CONFIG.set_speed_width_metric) // 2)
  right = left + (speed_sign.UI_CONFIG.set_speed_width_metric if metric else speed_sign.UI_CONFIG.set_speed_width_imperial)
  assert x - speed_sign.RADIUS > right
  x, y = speed_sign.sign_centre(RECT, metric=metric, limit_shown=True)
  assert left - 10 < x - speed_sign.RADIUS and x + speed_sign.RADIUS < right + 10
  assert y - speed_sign.RADIUS > RECT.y + 45 + speed_sign.UI_CONFIG.set_speed_height


def test_touch_only_forgets_the_drawn_circle(screen):
  writes = []
  screen.state.params = SimpleNamespace(put=lambda *args: writes.append(args))
  assert screen.show(80)
  centre = screen.renderer.centre
  assert not screen.renderer.dismiss_at(rl.Vector2(centre.x + speed_sign.RADIUS + 1, centre.y))
  assert screen.renderer.dismiss_at(centre)
  assert writes == [("DismissSpeedSign", "sign")]
  assert screen.show(80) == []
  screen.state.sm["speedSignState"].displayId = "next"
  assert screen.show(80) == ["80"]


def test_deleted_notice_lasts_two_seconds_from_reader_acknowledgment(screen):
  screen.state.params = SimpleNamespace(put=lambda *_: None)
  screen.show(80)
  assert screen.renderer.dismiss_at(screen.renderer.centre)
  assert screen.show(0) == []
  screen.state.sm["speedSignState"].dismissedId = "sign"
  assert screen.show(0) == ["Speed Limit Deleted"]
  screen.now[0] = 101.99
  assert screen.show(0) == ["Speed Limit Deleted"]
  screen.now[0] = 102.0
  assert screen.show(0) == []
