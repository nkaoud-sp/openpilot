from types import SimpleNamespace

from openpilot.selfdrive.ui.sunnypilot.vasm_state import CAR_BSM, VISION_ASM, _Adapter, indicator_source


def test_car_bsm_wins_so_a_white_icon_always_means_the_car_sensor():
  assert indicator_source(True, True) == CAR_BSM
  assert indicator_source(True, False) == CAR_BSM
  assert indicator_source(False, True) == VISION_ASM
  assert indicator_source(False, False) is None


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
