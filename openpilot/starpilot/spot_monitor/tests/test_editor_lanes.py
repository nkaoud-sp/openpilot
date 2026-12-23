import pytest

from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import Preferences, default_annotation

SQUARE = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3)]


def _front_draft_with_points(prefs):
  draft = AnnotationDraft(prefs, lane="front")
  draft.points["left"] = list(SQUARE)
  return draft


def test_front_lane_is_not_mirrored():
  prefs = _front_draft_with_points(Preferences()).preferences(1928, 1208)
  assert prefs.wide_annotation is not None and prefs.annotation is None
  assert prefs.wide_annotation.camera_left_source[0] == pytest.approx((0.1 * 1928, 0.1 * 1208), abs=1e-3)


def test_front_save_keeps_the_cabin_regions():
  cabin = Preferences(enabled=False, annotation=default_annotation())
  saved = _front_draft_with_points(cabin).preferences(1928, 1208)
  assert saved.annotation == default_annotation()
  assert saved.wide_annotation is not None


def test_cabin_save_keeps_the_front_regions():
  front = _front_draft_with_points(Preferences()).preferences(1928, 1208)
  cabin = AnnotationDraft(front, lane="cabin")
  cabin.points["left"] = list(SQUARE)
  saved = cabin.preferences(1928, 1208)
  assert saved.wide_annotation == front.wide_annotation
  assert saved.annotation is not None


def test_front_only_can_be_enabled():
  prefs = _front_draft_with_points(Preferences(enabled=True)).preferences(1928, 1208)
  draft = AnnotationDraft(prefs, lane="front")
  draft.enabled = True
  saved = draft.preferences(1928, 1208)
  assert saved.wide_enabled and saved.lane_enabled("front")


def test_enabling_with_no_regions_on_either_camera_is_refused():
  draft = AnnotationDraft(Preferences(), lane="front")
  draft.enabled = True
  with pytest.raises(ValueError):
    draft.preferences(1928, 1208)


def test_unknown_lane_is_refused():
  with pytest.raises(ValueError):
    AnnotationDraft(Preferences(), lane="rear")
