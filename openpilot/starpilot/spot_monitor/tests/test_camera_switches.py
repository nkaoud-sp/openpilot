from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import Preferences, decode, default_annotation, encode

SQUARE = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3)]


def _both_regions() -> Preferences:
  return Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation(),
                     cabin_enabled=True, wide_enabled=True)


def test_each_camera_switch_is_independent():
  prefs = Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation(),
                      cabin_enabled=True, wide_enabled=False)
  back = decode(encode(prefs))
  assert back.lane_enabled("cabin") and not back.lane_enabled("front")


def test_master_switch_off_stops_both_cameras():
  prefs = Preferences(enabled=False, annotation=default_annotation(), wide_annotation=default_annotation(),
                      cabin_enabled=True, wide_enabled=True)
  assert not prefs.lane_enabled("cabin") and not prefs.lane_enabled("front")


def test_unset_camera_switch_follows_the_master():
  prefs = Preferences(enabled=True, annotation=default_annotation())
  assert prefs.lane_enabled("cabin")


def test_camera_switch_without_its_regions_is_not_running():
  prefs = Preferences(enabled=True, annotation=default_annotation(), cabin_enabled=True, wide_enabled=True)
  assert not prefs.lane_enabled("front")


def test_saving_one_camera_leaves_the_other_switch_alone():
  saved = _both_regions()
  draft = AnnotationDraft(saved, lane="front")
  draft.enabled = False
  after = draft.preferences(1928, 1208)
  assert after.lane_enabled("cabin") and not after.lane_enabled("front")
  assert after.enabled is True


def test_front_switch_needs_front_regions_to_save():
  draft = AnnotationDraft(Preferences(), lane="front")
  draft.enabled = True
  try:
    draft.preferences(1928, 1208)
  except ValueError:
    return
  raise AssertionError("front switch saved without front regions")


def test_draft_can_add_points_for_its_camera():
  draft = AnnotationDraft(Preferences(enabled=True, annotation=default_annotation()), lane="front")
  draft.points["left"] = list(SQUARE)
  draft.enabled = True
  after = draft.preferences(1928, 1208)
  assert after.lane_enabled("front") and after.lane_enabled("cabin")
