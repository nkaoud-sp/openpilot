import json

import pytest

from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import Preferences, decode, default_annotation, encode


def _cabin_only() -> Preferences:
  return Preferences(enabled=True, annotation=default_annotation(), confidence=0.85, smooth_seconds=0.3)


def test_cameras_follow_the_cabin_unless_they_have_their_own_values():
  prefs = _cabin_only()
  assert prefs.tuning("front") == (0.85, 0.3) and prefs.tuning("road") == (0.85, 0.3)


def test_cabin_only_settings_keep_the_version_2_bytes():
  assert json.loads(encode(_cabin_only()))["version"] == 2


def test_own_values_round_trip_as_version_5():
  prefs = Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation(),
                      road_annotation=default_annotation(), cabin_enabled=True, wide_enabled=True, road_enabled=True,
                      front_confidence=0.6, front_smooth_seconds=0.1, road_confidence=0.95, road_smooth_seconds=0.45)
  raw = encode(prefs)
  assert json.loads(raw)["version"] == 5
  back = decode(raw)
  assert back.tuning("front") == (0.6, 0.1) and back.tuning("road") == (0.95, 0.45) and back.tuning("cabin") == (0.85, 0.3)


def test_version_5_requires_all_four_values():
  data = json.loads(encode(Preferences(enabled=True, annotation=default_annotation(), front_confidence=0.6,
                                       front_smooth_seconds=0.1, road_confidence=0.7, road_smooth_seconds=0.2)))
  del data["roadSmoothSeconds"]
  assert decode(json.dumps(data, sort_keys=True).encode()) is None


def test_out_of_range_camera_values_are_refused():
  with pytest.raises(ValueError):
    encode(Preferences(enabled=True, annotation=default_annotation(), front_confidence=0.1))


def test_editing_front_confidence_does_not_change_cabin():
  draft = AnnotationDraft(_cabin_only(), lane="front")
  draft.confidence = 0.5
  draft.enabled = False
  after = draft.preferences(1928, 1208)
  assert after.tuning("cabin") == (0.85, 0.3) and after.tuning("front") == (0.5, 0.3)


def test_saving_cabin_does_not_freeze_a_front_camera_that_follows_it():
  prefs = _cabin_only()
  draft = AnnotationDraft(prefs, lane="cabin")
  draft.confidence = 0.6
  after = draft.preferences(1928, 1208)
  assert after.front_confidence is None and after.tuning("front") == (0.6, 0.3)


def test_matching_the_cabin_means_following_it():
  draft = AnnotationDraft(_cabin_only(), lane="front")
  draft.confidence = 0.85
  draft.enabled = False
  after = draft.preferences(1928, 1208)
  assert after.front_confidence is None
