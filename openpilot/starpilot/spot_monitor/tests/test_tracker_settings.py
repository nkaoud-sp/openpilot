"""V-Tracker and V-ASM as two features: their settings, which of them runs, and what the screen shows of each."""
from types import SimpleNamespace
import time

import pytest

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.selfdrive.ui.sunnypilot import tracker_state, vasm_state
from openpilot.selfdrive.ui.sunnypilot.tracker_state import TrackerState
from openpilot.selfdrive.ui.sunnypilot.vasm_state import VASMState
from openpilot.starpilot.spot_monitor import display, tracker_settings as ts
from openpilot.starpilot.spot_monitor.preferences import KEY as VASM_KEY, Preferences, default_annotation, encode, read_preferences
from openpilot.starpilot.spot_monitor.runtime import LANE_CABIN, Observation, SpotMonitorPublisher, TrackedCar
from openpilot.starpilot.spot_monitor.tracker_inference import MODEL_SHA256
from openpilot.system.manager.process_config import v_tracker, vasm_monitor

ROAD = default_annotation()


@pytest.fixture
def params(tmp_path):
  return Params(str(tmp_path / "params"))


def parked():
  return True


def save_vasm(params, **changes):
  raw = encode(Preferences(**{"annotation": ROAD} | changes))
  with open(params.get_param_path(VASM_KEY), "wb") as f:
    f.write(raw)
  return raw


def on(params):
  return ts.enabled(params), read_preferences(params).preferences.enabled


def runs(params):
  return v_tracker(True, params, None), vasm_monitor(True, params, None)


def test_turning_one_on_turns_the_other_off(params):
  save_vasm(params, confidence=0.9, wide_annotation=ROAD, wide_enabled=True, cabin_enabled=True)
  ts.switch_vasm(params, True, parked)
  assert on(params) == runs(params) == (False, True)
  ts.switch_tracker(params, True, parked)
  assert on(params) == runs(params) == (True, False)
  saved = read_preferences(params).preferences  # V-ASM's own settings stay.
  assert saved.confidence == 0.9 and saved.wide_annotation is not None and saved.lane_flag("front") and saved.lane_flag("cabin")
  ts.switch_vasm(params, True, parked)
  assert on(params) == runs(params) == (False, True)
  ts.switch_vasm(params, False, parked)
  assert on(params) == runs(params) == (False, False)
  ts.switch_tracker(params, True, parked)
  ts.switch_tracker(params, False, parked)
  assert on(params) == runs(params) == (False, False)  # Turning one off does not bring the other back.


def test_the_tracker_needs_nothing_from_vasm(params):
  with open(params.get_param_path(VASM_KEY), "wb") as f:
    f.write(b"broken")
  ts.switch_tracker(params, True, parked)
  assert runs(params) == (True, False)
  assert not v_tracker(False, params, None)


def test_vasm_without_regions_leaves_the_tracker_on(params):
  save_vasm(params, annotation=None)
  ts.switch_tracker(params, True, parked)
  ts.switch_vasm(params, True, parked)
  assert on(params) == (True, False)


def test_nothing_changes_while_driving(params):
  save_vasm(params, enabled=True)
  ts.switch_tracker(params, True, lambda: False)
  assert on(params) == (False, True)
  ts.switch_vasm(params, False, lambda: False)
  assert on(params) == (False, True)


def test_should_both_be_on_only_the_tracker_runs(params):
  save_vasm(params, enabled=True)
  params.put_bool(ts.KEY, True, block=True)
  assert runs(params) == (True, False)


@pytest.mark.parametrize(("vasm", "old", "expected"), [(True, True, (True, False)), (True, False, (False, True)),
                                                       (False, True, (False, False)), (False, False, (False, False))])
def test_an_update_keeps_what_ran_and_what_was_hidden(params, vasm, old, expected):
  save_vasm(params, enabled=vasm)
  params.put_bool(ts.OLD_KEY, old, block=True)
  params.put_bool(display.HIDE_DEBUG_KEY, True, block=True)
  ts.migrate(params)
  assert on(params) == expected
  if expected[0]:
    assert ts.shown(params, ts.HIDE_CARS_KEY) and ts.shown(params, ts.HIDE_TRACKER_CONFIDENCE_KEY) and not ts.shown(params, ts.HIDE_STATUS_KEY)
  ts.switch_tracker(params, False, parked)
  ts.switch_vasm(params, True, parked)
  ts.migrate(params)  # Only ever once.
  assert on(params) == (False, True)


def test_a_first_start_has_both_off(params):
  ts.migrate(params)
  assert on(params) == (False, False)


class Screen:
  """Both features' screen states, reading one message through the real wire format."""

  def __init__(self, params, monkeypatch):
    self.params, self.vasm, self.tracker = params, VASMState(), TrackerState()
    self.now = time.monotonic_ns()
    for module in (vasm_state, tracker_state):
      monkeypatch.setattr(module, "clock_pair_ns", lambda: (self.now, self.now + 1_000_000))

  def send(self, _, event):
    with log.Event.from_bytes(event.to_bytes()) as received:
      self.event = received.as_builder()

  def show(self, fingerprint, cars=None, age=0.1, valid=True):
    eof = self.now - 50_000_000
    publisher = SpotMonitorPublisher(self)
    publisher.publish(Observation("a" * 32, 1, "valid", fingerprint, MODEL_SHA256, self.now, self.now + 1_000_000, eof + 1_000_000, 5, "", True, False,
                                  0.8, 0.0, 5, 5, eof + 1_000_000, eof + 1_000_000, eof, eof, "working", LANE_CABIN, cars))

    class SM(dict):
      pass
    processes = [SimpleNamespace(name=name, running=True, exitCode=0, shouldBeRunning=True) for name in ("vasm_monitor", "v_tracker")]
    sm = SM(spotMonitorState=self.event.spotMonitorState, managerState=SimpleNamespace(processes=processes))
    sm.seen = sm.updated = {"spotMonitorState": True}
    sm.valid, sm.logMonoTime = {"spotMonitorState": valid}, {"spotMonitorState": self.event.logMonoTime}
    sm.recv_time = {"spotMonitorState": time.monotonic() - age}
    self.vasm.update(self.params, sm, True)
    self.tracker.update(self.params, sm, True)


CAR = TrackedCar(1, True, -3.0, 2.0, True)


def test_the_tracker_shows_only_its_own(params, monkeypatch):
  save_vasm(params)
  ts.switch_tracker(params, True, parked)
  screen = Screen(params, monkeypatch)
  screen.show(ts.FINGERPRINT, (CAR,))
  assert screen.tracker.on and screen.tracker.left and not screen.tracker.right and [car.id for car in screen.tracker.cars] == [1]
  assert screen.tracker.sides["left"].confidence == pytest.approx(0.8)
  assert screen.tracker.status_lines == ["V-Tracker on | process running | messages last 0s ago", "working | seq 1"]
  assert not screen.vasm.on and not screen.vasm.left


def test_vasm_shows_only_its_own(params, monkeypatch):
  save_vasm(params, enabled=True)
  screen = Screen(params, monkeypatch)
  screen.show(read_preferences(params).fingerprint)
  assert screen.vasm.on and screen.vasm.left and len(screen.vasm.status_lines) == 4
  assert not screen.tracker.on and not screen.tracker.left and not screen.tracker.cars and not screen.tracker.status_lines


@pytest.mark.parametrize(("options", "cars"), [({}, 1), ({"age": 0.7}, 0), ({"valid": False}, 0)])
def test_tracked_cars_are_shown_only_while_fresh(params, monkeypatch, options, cars):
  ts.switch_tracker(params, True, parked)
  screen = Screen(params, monkeypatch)
  screen.show(ts.FINGERPRINT, (CAR,), **options)
  assert len(screen.tracker.cars) == cars


def test_messages_from_vasm_never_reach_the_tracker(params, monkeypatch):
  ts.switch_tracker(params, True, parked)
  screen = Screen(params, monkeypatch)
  screen.show("b" * 64, (CAR,))
  assert not screen.tracker.left and not screen.tracker.cars
