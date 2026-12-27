import time
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.ui.sunnypilot.vasm_state import VASMState, _Adapter


class _SubMaster:
  def __init__(self, valid: bool, log_mono: int):
    self.message = SimpleNamespace(observation=SimpleNamespace(sequence=7))
    self.valid = {'spotMonitorState': valid}
    self.logMonoTime = {'spotMonitorState': log_mono}

  def __getitem__(self, key):
    assert key == 'spotMonitorState'
    return self.message


def test_adapter_exposes_the_wire_validity_and_time_the_reader_checks():
  # The reader rejects any event without these; missing them silently cleared every warning.
  event = _Adapter(_SubMaster(valid=True, log_mono=123_000_000))
  assert event.which() == 'spotMonitorState'
  assert event.valid is True
  assert event.logMonoTime == 123_000_000
  assert event.spotMonitorState.observation.sequence == 7


@pytest.mark.parametrize(("age", "valid", "tracking", "shown"), [(0.1, True, True, True), (0.7, True, True, False),
                                                                 (0.1, False, True, False), (0.1, True, False, False)])
def test_tracked_cars_are_shown_only_while_fresh(monkeypatch, age, valid, tracking, shown):
  state = VASMState()
  monkeypatch.setattr(state, "_refresh_settings", lambda params, now_ns: None)
  accepted = SimpleNamespace(session_id="a", display_left=SimpleNamespace(warning=False), display_right=SimpleNamespace(warning=False))
  for reader in (state._reader, state._front_reader, state._road_reader):
    monkeypatch.setattr(reader, "read", lambda event, **kwargs: accepted)
  monkeypatch.setattr(state, "_process_state", lambda sm: "running")
  observation = SimpleNamespace(sequence=1, runtimeState="")
  message = SimpleNamespace(observation=observation, wideObservation=observation, roadObservation=observation, tracking=tracking,
                            trackedCars=["car"])

  class SM(dict):
    seen, updated = {"spotMonitorState": True}, {"spotMonitorState": True}

  sm = SM(spotMonitorState=message)
  sm.valid, sm.logMonoTime = {"spotMonitorState": valid}, {"spotMonitorState": 1}
  sm.recv_time = {"spotMonitorState": time.monotonic() - age}
  state.update(None, sm, True)
  assert state.cars == (["car"] if shown else [])
