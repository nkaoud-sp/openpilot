from openpilot.starpilot.spot_monitor.display import (HIDE_CONFIDENCE_KEY, HIDE_INDICATORS_KEY, confidence_shown,
                                                      debug_shown, indicators_shown, set_confidence_shown,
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


def test_confidence_visibility_is_independent_from_edge_bars():
  params = FakeParams()
  set_indicators_shown(params, False)
  set_confidence_shown(params, False)
  assert params.values == {HIDE_INDICATORS_KEY: True, HIDE_CONFIDENCE_KEY: True}
  assert not indicators_shown(params) and not confidence_shown(params)


def test_every_display_key_is_registered_in_params_keys():
  # An unregistered key raises in Params, which stalls the UI every frame. Keep the header and display.py in step.
  from pathlib import Path

  from openpilot.starpilot.spot_monitor import display

  header = (Path(__file__).resolve().parents[3] / "common" / "params_keys.h").read_text()
  for key in (display.HIDE_INDICATORS_KEY, display.HIDE_CONFIDENCE_KEY, display.HIDE_DEBUG_KEY, display.FEEDS_KEY):
    assert f'{{"{key}",' in header, key
