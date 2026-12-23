import json

import pytest

from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import LANES, Preferences, decode, default_annotation, encode

SQUARE = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3)]


def _all_three() -> Preferences:
  return Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation(),
                     road_annotation=default_annotation(), cabin_enabled=True, wide_enabled=True, road_enabled=True)


def test_all_three_cameras_round_trip_as_version_4():
  raw = encode(_all_three())
  assert json.loads(raw)["version"] == 4
  back = decode(raw)
  assert all(back.lane_enabled(lane) for lane in LANES)


def test_without_road_the_saved_bytes_stay_version_3():
  raw = encode(Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation(),
                           cabin_enabled=True, wide_enabled=True))
  assert json.loads(raw)["version"] == 3


def test_road_switch_without_road_regions_is_refused_when_read():
  data = json.loads(encode(_all_three()))
  data["roadAnnotation"] = None
  assert decode(json.dumps(data, sort_keys=True).encode()) is None


def test_version_3_cannot_carry_road_keys():
  data = json.loads(encode(_all_three()))
  data["version"] = 3
  assert decode(json.dumps(data, sort_keys=True).encode()) is None


def test_road_draft_is_not_mirrored():
  draft = AnnotationDraft(Preferences(enabled=True, annotation=default_annotation()), lane="road")
  draft.points["left"] = list(SQUARE)
  draft.enabled = True
  saved = draft.preferences(1928, 1208)
  assert saved.road_annotation.camera_left_source[0][0] == pytest.approx(0.1 * 1928, abs=1e-3)


def test_saving_road_keeps_cabin_and_front():
  saved = _all_three()
  draft = AnnotationDraft(saved, lane="road")
  draft.enabled = False
  after = draft.preferences(1928, 1208)
  assert after.lane_enabled("cabin") and after.lane_enabled("front") and not after.lane_enabled("road")
  assert after.wide_annotation == saved.wide_annotation and after.annotation == saved.annotation


def test_saving_cabin_keeps_road():
  saved = _all_three()
  after = AnnotationDraft(saved, lane="cabin").preferences(1928, 1208)
  assert after.road_annotation == saved.road_annotation and after.lane_enabled("road")
