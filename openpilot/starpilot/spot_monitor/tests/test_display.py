from openpilot.starpilot.spot_monitor.display import (HIDE_DEBUG_KEY, HIDE_INDICATORS_KEY, debug_shown, indicators_shown,
                                                      set_debug_shown, set_indicators_shown)


class FakeParams:
  def __init__(self):
    self.values = {}

  def get_bool(self, key, block=False):
    return self.values.get(key, False)

  def put_bool(self, key, value, block=False):
    self.values[key] = value


def test_unset_shows_everything():
  params = FakeParams()
  assert indicators_shown(params) and debug_shown(params)


def test_hiding_indicators_leaves_debug_alone():
  params = FakeParams()
  set_indicators_shown(params, False)
  assert params.values == {HIDE_INDICATORS_KEY: True}
  assert not indicators_shown(params) and debug_shown(params)


def test_showing_again_clears_the_hide_flag():
  params = FakeParams()
  set_debug_shown(params, False)
  set_debug_shown(params, True)
  assert debug_shown(params)
