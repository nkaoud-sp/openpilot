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
  state = SimpleNamespace(sm=Messages(speedSignState=SimpleNamespace(limitKph=0, remembered=False, ignoredKph=0)), is_metric=True, speed_limit_mode=Mode.off)
  monkeypatch.setattr(speed_sign, "ui_state", state)
  monkeypatch.setattr(speed_sign, "time", SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(speed_sign, "gui_app", SimpleNamespace(font=lambda _weight: None, target_fps=20))
  monkeypatch.setattr(speed_sign, "measure_text_cached", lambda _font, text, size: rl.Vector2(len(text) * size / 2, size))
  for name in ("draw_circle_v", "draw_ring"):
    monkeypatch.setattr(speed_sign.rl, name, lambda *_: None)
  monkeypatch.setattr(speed_sign.rl, "draw_text_ex", lambda _font, text, *_: written.append(text))
  sent = []
  monkeypatch.setattr(speed_sign.messaging, "PubMaster", lambda _: SimpleNamespace(send=lambda _, message: sent.append(message.speedSignTouch)))
  renderer = speed_sign.SpeedSignRenderer()

  def show(limit, seconds=2.0, ignored=0):
    state.sm["speedSignState"].limitKph, state.sm["speedSignState"].ignoredKph = limit, ignored
    for _ in range(int(seconds * 20)):
      renderer.update()
    written.clear()
    renderer.render(RECT)
    return written

  def touch(x, y, seconds, to=None):
    """Whether it was on a sign, and what was sent: limit, grey, held."""
    on_sign = renderer.press(x, y)
    for _ in range(round(seconds * 20)):
      now[0] += 0.05
      state.sm.recv_time["speedSignState"] = now[0]
      renderer.update()
    renderer.move(*(to or (x, y)), True)
    now[0] += 2
    state.sm.recv_time["speedSignState"] = now[0]
    renderer.update()
    touched = [(touch.limitKph, touch.ignored, touch.forget) for touch in sent]
    sent.clear()
    return on_sign, touched
  yield SimpleNamespace(show=show, now=now, renderer=renderer, state=state, touch=touch)
  Messages.recv_time["speedSignState"] = 100.0


def test_the_sign_shows_the_limit_and_goes_with_it(screen):
  assert screen.show(0) == []
  assert screen.show(80) == ["80"] and screen.show(120) == ["120"]
  assert screen.show(0) == []


def test_a_remembered_limit_is_paler(screen):
  screen.show(80)
  read = screen.renderer._used.strength.x
  screen.state.sm["speedSignState"].remembered = True
  assert screen.show(80) == ["80"] and 0.4 < screen.renderer._used.strength.x < 0.7 < read


def test_nothing_is_shown_when_the_reader_is_silent(screen):
  assert screen.show(80) == ["80"]
  screen.now[0] += speed_sign.MAX_AGE_SECONDS + 1
  assert screen.show(80) == []


def test_a_tap_ignores_and_a_hold_deletes(screen):
  screen.show(80)
  x, y = speed_sign.sign_centre(RECT, metric=True, limit_shown=False)
  assert screen.touch(x + 60, y, 0.2) == (True, [(80, False, False)])
  assert screen.touch(x, y, 1.2) == (True, [])  # Changed their mind.
  assert screen.touch(x, y, 0.2, to=(x + 300, y)) == (True, [])
  assert screen.touch(x, y, 2.5) == (True, [(80, False, True)])
  assert screen.touch(x + 400, y, 0.2) == (False, [])
  screen.show(0)
  assert screen.touch(x, y, 0.2) == (False, [])


def test_an_ignored_sign_is_grey_and_beside_the_one_that_applies(screen):
  x, y = speed_sign.sign_centre(RECT, metric=True, limit_shown=False)
  assert screen.show(0, ignored=60) == ["60"]
  assert screen.touch(x, y, 0.2) == (True, [(60, True, False)])
  assert screen.show(100, ignored=60) == ["60", "100"]
  assert screen.touch(x, y, 0.2) == (True, [(100, False, False)])
  assert screen.touch(x + 210, y, 2.5) == (True, [(60, True, True)])


def test_a_finger_on_a_sign_that_changes_or_off_the_screen_does_nothing(screen):
  screen.show(80)
  x, y = speed_sign.sign_centre(RECT, metric=True, limit_shown=False)
  screen.renderer.press(x, y)
  screen.show(60)
  assert screen.touch(x + 400, y, 2.5) == (False, [])
  screen.renderer.press(x, y)
  screen.now[0] += 30  # In the settings meanwhile.
  assert screen.touch(x + 400, y, 0.2) == (False, [])


@pytest.mark.parametrize("metric", [True, False])
def test_the_sign_covers_neither_the_set_speed_nor_openpilots_limit(metric):
  x, y = speed_sign.sign_centre(RECT, metric=metric, limit_shown=False)
  left = RECT.x + 60 + (0 if not metric else (speed_sign.UI_CONFIG.set_speed_width_imperial - speed_sign.UI_CONFIG.set_speed_width_metric) // 2)
  right = left + (speed_sign.UI_CONFIG.set_speed_width_metric if metric else speed_sign.UI_CONFIG.set_speed_width_imperial)
  assert x - speed_sign.RADIUS > right
  x, y = speed_sign.sign_centre(RECT, metric=metric, limit_shown=True)
  assert left - 10 < x - speed_sign.RADIUS and x + speed_sign.RADIUS < right + 10
  assert y - speed_sign.RADIUS > RECT.y + 45 + speed_sign.UI_CONFIG.set_speed_height
