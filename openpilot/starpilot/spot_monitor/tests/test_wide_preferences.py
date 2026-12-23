import json
from dataclasses import replace

import pytest

from openpilot.starpilot.spot_monitor.preferences import Preferences, decode, default_annotation, encode


def test_cabin_only_settings_keep_the_version_2_bytes():
  prefs = Preferences(enabled=True, annotation=default_annotation())
  raw = encode(prefs)
  assert json.loads(raw)["version"] == 2
  assert decode(raw) == prefs


def test_wide_annotation_round_trips_as_version_3():
  prefs = Preferences(enabled=True, annotation=default_annotation(), wide_annotation=default_annotation())
  raw = encode(prefs)
  assert json.loads(raw)["version"] == 3
  back = decode(raw)
  assert back.lane_enabled("cabin") and back.lane_enabled("front")
  assert back.annotation == prefs.annotation and back.wide_annotation == prefs.wide_annotation


def test_front_only_settings_can_be_enabled():
  prefs = Preferences(enabled=True, annotation=None, wide_annotation=default_annotation())
  back = decode(encode(prefs))
  assert back.lane_enabled("front") and not back.lane_enabled("cabin")


def test_enabling_with_no_regions_at_all_is_refused():
  with pytest.raises(ValueError):
    encode(Preferences(enabled=True))


def test_version_2_cannot_carry_the_wide_field():
  raw = encode(Preferences(enabled=True, annotation=default_annotation()))
  data = json.loads(raw)
  data["wideAnnotation"] = data["annotation"]
  assert decode(json.dumps(data, sort_keys=True).encode()) is None


def test_version_3_requires_the_wide_field():
  raw = encode(replace(Preferences(enabled=True, annotation=default_annotation()), wide_annotation=default_annotation()))
  data = json.loads(raw)
  del data["wideAnnotation"]
  assert decode(json.dumps(data, sort_keys=True).encode()) is None
