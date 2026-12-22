"""Port-specific geometry, offroad writes, display separation and schema checks."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.starpilot.spot_monitor.actions import save
from openpilot.starpilot.spot_monitor.editor import AnnotationDraft
from openpilot.starpilot.spot_monitor.preferences import Preferences, decode, encode
from openpilot.starpilot.spot_monitor.lifecycle import vasm_monitor


def test_mirrored_preview_maps_display_left_to_camera_right():
  draft = AnnotationDraft(Preferences())
  draft.enabled = True
  draft.points["left"] = [(0.1, 0.2), (0.3, 0.2), (0.3, 0.7), (0.1, 0.7)]
  prefs = draft.preferences(1928, 1208)
  assert prefs.annotation.camera_left is None
  assert prefs.annotation.camera_right == ((0.9, 0.2), (0.7, 0.2), (0.7, 0.7), (0.9, 0.7))
  loaded = AnnotationDraft(decode(encode(prefs)))
  for actual, expected in zip(loaded.points["left"], draft.points["left"], strict=True):
    assert actual == pytest.approx(expected)
  assert loaded.points["right"] == []


def test_invalid_and_empty_drafts_fail_closed():
  draft = AnnotationDraft(Preferences())
  draft.enabled = True
  with pytest.raises(ValueError):
    draft.preferences(1928, 1208)
  draft.points["left"] = [(0.1, 0.1), (0.8, 0.8), (0.8, 0.1), (0.1, 0.8)]
  with pytest.raises(ValueError):
    draft.preferences(1928, 1208)


def test_save_requires_offroad_and_unchanged_source(tmp_path):
  params = Params(str(tmp_path / "params"))
  with pytest.raises(ValueError):
    save(params, Preferences(), None, offroad=True)
  params.put_bool("IsOffroad", True, block=True)
  with pytest.raises(ValueError):
    save(params, Preferences(), None, offroad=False)
  save(params, Preferences(), None, offroad=True)
  assert params.get("VASMPreferences") == encode(Preferences())
  with pytest.raises(ValueError):
    save(params, Preferences(), None, offroad=True)


def test_no_inference_on_unsupported_hardware(monkeypatch):
  monkeypatch.setattr("openpilot.starpilot.spot_monitor.lifecycle.supported_hardware", lambda: False)
  assert not vasm_monitor(True, None, None)


def test_existing_gps_and_new_observation_round_trip():
  for name in ("gpsLocationSP", "spotMonitorState"):
    event = log.Event.new_message()
    event.init(name)
    with log.Event.from_bytes(event.to_bytes()) as parsed:
      assert parsed.which() == name


def test_display_clears_when_forward_authority_is_lost(monkeypatch):
  from openpilot.starpilot.spot_monitor import display
  saved = SimpleNamespace(readable=True, valid=True, preferences=Preferences(enabled=True), fingerprint="a" * 64)
  monkeypatch.setattr(display, "read_preferences", lambda _: saved)
  monkeypatch.setattr(display, "clock_pair_ns", lambda: (1_000_000_000, 1_000_000_000))
  monkeypatch.setattr(display, "vision_drive_ready", lambda *_: False)
  view = display.VisionASMDisplay()
  view.source = Mock()
  view.source.sample.return_value = (False, False)
  assert view.update(None, None) == (False, False)
  assert view.source.sample.call_args.kwargs["enabled"] is False
  saved.preferences = Preferences()
  assert view.update(None, None) == (False, False)
  view.source.close.assert_called_once()
