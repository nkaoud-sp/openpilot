import json

import pytest

from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import Preferences, decode, default_annotation, encode


def _cabin_only() -> Preferences:
  return Preferences(enabled=True, annotation=default_annotation(), confidence=0.85, smooth_seconds=0.3)


def test_every_camera_starts_at_the_same_default():
  prefs = _cabin_only()
  assert prefs.tuning("cabin") == prefs.tuning("front") == prefs.tuning("road") == (0.85, 0.3)


def test_cabin_only_settings_keep_the_version_2_bytes():
  assert json.loads(encode(_cabin_only()))["version"] == 2


def test_each_camera_keeps_its_own_values_as_version_5():
  prefs = Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation(),
                      road_annotation=default_annotation(), cabin_enabled=True, wide_enabled=True, road_enabled=True,
                      confidence=0.7, smooth_seconds=0.2, front_confidence=0.6, front_smooth_seconds=0.1,
                      road_confidence=0.95, road_smooth_seconds=0.45)
  raw = encode(prefs)
  assert json.loads(raw)["version"] == 5
  back = decode(raw)
  assert back.tuning("cabin") == (0.7, 0.2)
  assert back.tuning("front") == (0.6, 0.1)
  assert back.tuning("road") == (0.95, 0.45)


def test_changing_the_cabin_does_not_change_the_front_or_road():
  draft = AnnotationDraft(_cabin_only(), lane="cabin")
  draft.confidence = 0.6
  draft.confirmation = 0.1
  after = draft.preferences(1928, 1208)
  assert after.tuning("cabin") == (0.6, 0.1)
  assert after.tuning("front") == (0.85, 0.3) and after.tuning("road") == (0.85, 0.3)


def test_changing_the_front_does_not_change_the_cabin_or_road():
  draft = AnnotationDraft(_cabin_only(), lane="front")
  draft.confidence = 0.5
  draft.enabled = False
  after = draft.preferences(1928, 1208)
  assert after.tuning("cabin") == (0.85, 0.3)
  assert after.tuning("front") == (0.5, 0.3) and after.tuning("road") == (0.85, 0.3)


def test_matching_the_cabin_is_still_independent():
  saved = Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation(),
                      cabin_enabled=True, wide_enabled=True, front_confidence=0.6)
  draft = AnnotationDraft(saved, lane="cabin")
  draft.confidence = 0.6
  after = draft.preferences(1928, 1208)
  assert after.tuning("front") == (0.6, 0.3)
  draft = AnnotationDraft(after, lane="cabin")
  draft.confidence = 0.9
  assert draft.preferences(1928, 1208).tuning("front") == (0.6, 0.3)


def test_version_5_requires_all_four_values():
  data = json.loads(encode(Preferences(enabled=True, annotation=default_annotation(), front_confidence=0.6,
                                       front_smooth_seconds=0.1, road_confidence=0.7, road_smooth_seconds=0.2)))
  del data["roadSmoothSeconds"]
  assert decode(json.dumps(data, sort_keys=True).encode()) is None


def test_out_of_range_camera_values_are_refused():
  with pytest.raises(ValueError):
    encode(Preferences(enabled=True, annotation=default_annotation(), front_confidence=0.1))
