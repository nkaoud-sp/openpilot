import pytest

from openpilot.starpilot.spot_monitor.default_regions import DEFAULT_REGIONS, setup_preferences
from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import Preferences, SavedPreferences, encode


def test_first_setup_is_prepopulated_but_disabled():
  saved = SavedPreferences(None, True, True)
  preferences = setup_preferences(saved)
  assert not preferences.enabled
  assert preferences.annotation.configured_sides == ("left", "right")
  assert saved.raw is None
  draft = AnnotationDraft(preferences)
  restored = draft.preferences(1928, 1208)
  for side in ("left", "right"):
    actual = getattr(restored.annotation, f"camera_{side}_source")
    for point, expected in zip(actual, DEFAULT_REGIONS[f"poly_{side}"], strict=True):
      assert point == pytest.approx(expected)
  # Raw camera-right (white car) is on the left of the mirrored editor.
  assert all(x < 0.3 for x, _ in draft.points["left"])
  assert all(x > 0.7 for x, _ in draft.points["right"])


def test_saved_clear_and_invalid_settings_are_not_replaced():
  cleared = Preferences()
  for saved in (SavedPreferences(encode(cleared), True, True, cleared),
                SavedPreferences(b"invalid", True, False), SavedPreferences(None, False, False)):
    assert setup_preferences(saved).annotation is None


def test_saved_custom_regions_are_preserved():
  preferences = setup_preferences(SavedPreferences(None, True, True))
  saved = SavedPreferences(encode(preferences), True, True, preferences)
  assert setup_preferences(saved) is preferences
