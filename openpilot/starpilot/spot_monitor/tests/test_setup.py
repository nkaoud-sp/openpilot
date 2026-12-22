"""Native editor lifecycle with real parameter persistence and a camera stand-in."""
from types import SimpleNamespace

import pytest

from openpilot.common.params import Params
from openpilot.starpilot.spot_monitor.preferences import read_preferences


@pytest.fixture
def setup(tmp_path, monkeypatch):
  pytest.importorskip("raylib_nb")
  from openpilot.selfdrive.ui.sunnypilot.layouts.settings import vision_asm
  params = Params(str(tmp_path / "params"))
  params.put_bool("IsOffroad", True, block=True)
  state = SimpleNamespace(params=params, is_offroad=lambda: params.get_bool("IsOffroad"))
  monkeypatch.setattr(vision_asm, "ui_state", state)
  monkeypatch.setattr(vision_asm, "CameraView", lambda *_: SimpleNamespace(frame=None))
  return vision_asm.VisionASMSetup(), params


def test_preview_request_is_restored_on_close(setup):
  editor, params = setup
  for original in (False, True):
    params.put_bool("IsDriverViewEnabled", original, block=True)
    editor.show_event()
    assert params.get_bool("IsDriverViewEnabled")
    editor.hide_event()
    assert params.get_bool("IsDriverViewEnabled") == original


def test_missing_camera_allows_disable_but_not_enable(setup):
  editor, params = setup
  editor.show_event()
  editor.draft.enabled = True
  editor._action(8)
  assert read_preferences(params).raw is None
  editor.draft.enabled = False
  editor._action(8)
  saved = read_preferences(params)
  assert saved.raw is not None and saved.valid and not saved.preferences.enabled
  editor.hide_event()


def test_save_is_rejected_if_vehicle_started(setup):
  editor, params = setup
  editor.show_event()
  params.put_bool("IsOffroad", False, block=True)
  editor._action(8)
  assert read_preferences(params).raw is None
  assert "Park" in editor.message
  editor.hide_event()


def test_loading_preset_changes_only_unsaved_draft(setup):
  editor, params = setup
  editor.show_event()
  editor._action(4)
  assert not any(editor.draft.points.values())
  editor._action(10)
  assert all(editor.draft.points.values())
  assert not editor.draft.enabled
  assert read_preferences(params).raw is None
  editor.hide_event()
