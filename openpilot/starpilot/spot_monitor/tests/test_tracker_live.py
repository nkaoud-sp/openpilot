"""The live car tracker: detector decoding, image preparation, and warnings through the real message and its reader."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from openpilot.cereal import messaging
from openpilot.starpilot.spot_monitor import dsp, inference, tracker_inference as ti, tracker_runtime
from openpilot.starpilot.spot_monitor.observation import ObservationReader
from openpilot.starpilot.spot_monitor.preferences import Preferences, SavedPreferences, default_annotation, encode
from openpilot.starpilot.spot_monitor.runtime import SpotMonitorPublisher
from openpilot.starpilot.spot_monitor.side_tracker import FOCAL, FRAME_SIZE, VIEWS, WINDOWS, expected
from openpilot.starpilot.spot_monitor.tests.test_runtime import Messages
from openpilot.starpilot.spot_monitor.tracker_runtime import TrackerRuntime

BOOT_OFFSET_NS = 5_000_000_000
STEP_NS = 150_000_000


def empty_outputs():
  return [np.full(shape, -9 if shape[-1] == 1 else 0, np.float32) for shape in ti.OUTPUT_SHAPES]


def put(outputs, window, level, row, column, score, reach):
  """One detection `reach` strides from its cell to the left, top, right and bottom."""
  outputs[2 * level][window, row, column, 0] = np.log(score / (1 - score))
  for edge, bin_ in enumerate(reach):
    outputs[2 * level + 1][window, row, column, edge * ti.BINS + bin_] = 30


def test_decoding_places_boxes_and_drops_duplicates_and_weak_ones():
  outputs = empty_outputs()
  put(outputs, 2, 1, 5, 7, 0.9, (1, 2, 3, 4))
  put(outputs, 2, 1, 5, 8, 0.6, (2, 2, 2, 4))  # The same box, from the next cell.
  put(outputs, 2, 0, 1, 0, 0.5, (3, 1, 2, 1))  # Reaches over the window's edge.
  put(outputs, 2, 3, 2, 2, 0.1, (1, 1, 1, 1))
  boxes = ti.decode(outputs, 2)
  np.testing.assert_allclose(boxes, [[96, 48, 160, 144, .9], [0, 0, 16, 16, .5]], atol=1e-4)
  assert ti.decode(outputs, 0).shape == (0, 5)


@pytest.fixture(scope="session")
def native(tmp_path_factory):
  compiler = shutil.which("c++") or shutil.which("clang++")
  if compiler is None:
    pytest.skip("no compiler")
  library = tmp_path_factory.mktemp("prep") / "libprep.so"
  source = Path(ti.__file__).with_name("vasm_prep.cc")
  subprocess.run([compiler, "-O2", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
  return library


@pytest.fixture
def prepared(native, monkeypatch):
  monkeypatch.setattr(inference, "NATIVE_PATH", native)
  inference._native_prepare.cache_clear()
  yield
  inference._native_prepare.cache_clear()


def test_a_window_becomes_a_small_bgr_picture(prepared):
  nv12 = np.full((768, 640), 128, np.uint8)
  nv12[:512, :320], nv12[:512, 320:] = 81, 145  # Red on the left, green on the right (video range).
  nv12[512:, :320:2], nv12[512:, 1:320:2] = 90, 240
  nv12[512:, 320::2], nv12[512:, 321::2] = 54, 34
  out = np.empty((256, 320, 3), np.uint8)
  ti.prepare_window(nv12, out)
  np.testing.assert_allclose(out[100, 20], (0, 0, 255), atol=3)
  np.testing.assert_allclose(out[100, 300], (0, 255, 0), atol=3)


def test_bundled_files_match_the_manifest():
  dsp.verify_runtime(manifest_name=ti.MANIFEST)
  manifest = json.loads((ti.ASSETS / ti.MANIFEST).read_text())
  source = Path(ti.__file__).with_name("tracker_runner.cc")
  assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["source_sha256"]
  assert manifest["snpe_version"] == json.loads((ti.ASSETS / "runtime.json").read_text())["snpe_version"]


def test_worker_protocol(tmp_path, monkeypatch):
  runner = f'''#!/usr/bin/env python3
import sys, time, struct
if sys.argv[1] == '--listener': time.sleep(60)
assert sys.argv[2:] == {list(ti.TrackerWorker.OUTPUTS)}
assert abs(struct.unpack('<3f', sys.stdin.buffer.read(3072)[:12])[2] + 123.675 / 58.395) < 1e-6
sys.stdout.buffer.write({ti.TrackerWorker.HANDSHAKE!r}); sys.stdout.buffer.flush()
while len(raw := sys.stdin.buffer.read({4 * 256 * 320 * 3})) == {4 * 256 * 320 * 3}:
  for i, size in enumerate({ti.OUTPUT_SIZES}): sys.stdout.buffer.write(struct.pack('<f', i + raw[0]) * size)
  sys.stdout.buffer.flush()
'''
  for name in ("dsp_runner", "tracker_runner"):
    (tmp_path / name).write_text(runner)
    (tmp_path / name).chmod(0o755)
  monkeypatch.setattr(ti.TrackerWorker, "_verify", staticmethod(lambda directory: None))
  worker = ti.TrackerWorker(b"model", directory=tmp_path)
  process = worker.process
  try:
    outputs = worker.infer(np.full(ti.BATCH_SHAPE, 7, np.uint8))
    assert [part.shape for part in outputs] == ti.OUTPUT_SHAPES
    assert [float(part.max()) for part in outputs] == [float(part.min()) for part in outputs] == list(range(7, 15))
    with pytest.raises(ValueError):
      worker.infer(np.zeros(ti.BATCH_SHAPE, np.float32))
  finally:
    worker.close()
  assert process.poll() is not None


class Camera:
  width, height, stride, uv_offset = 1928, 1208, 2048, 2048 * 1208
  DATA = bytes(2048 * 1812)

  def __init__(self):
    self.frame = None

  def is_connected(self):
    return True

  def recv(self, timeout):
    if self.frame is None:
      return None
    (self.timestamp_eof, self.frame_id), self.frame = self.frame, None
    return self

  data = DATA


class Detector:
  def __init__(self):
    self.boxes, self.error, self.closed, self.delay = {}, None, False, lambda: None

  def __call__(self, crops):
    assert set(crops) == set(ti.WINDOW_ORDER)
    for key, crop in crops.items():
      x0, y0, x1, y1 = WINDOWS[key]
      assert crop.shape == ((y1 - y0) * 3 // 2, x1 - x0)
    self.delay()
    if self.error:
      raise self.error
    return {key: self.boxes.get(key, np.zeros((0, 5))) for key in crops}

  def close(self):
    self.closed = True


class Drive:
  """The runtime with fake cameras and detector, read back the way the screen does."""

  def __init__(self, monkeypatch, enabled=True):
    self.clock = [100_000_000_000]
    self.messages = Messages(self.clock)
    self.messages.values["carState"].vEgo = 25.0
    self.cameras = {"cabin": Camera(), "wide": Camera()}
    self.detector, self.frame, self.sent = Detector(), 0, []
    preferences = Preferences(enabled=enabled, annotation=default_annotation())
    self.saved = SavedPreferences(encode(preferences), True, True, preferences)
    monkeypatch.setattr(tracker_runtime, "read_preferences", lambda params: self.saved)
    publisher = SpotMonitorPublisher(self)
    self.runtime = TrackerRuntime(None, self.messages, {name: lambda camera=camera: camera for name, camera in self.cameras.items()},
                                  publisher.publish, inference_factory=lambda: self.detector, mono_clock=lambda: self.clock[0],
                                  pair_clock=lambda: (self.clock[0], self.clock[0] + BOOT_OFFSET_NS))
    self.reader = ObservationReader()

  def send(self, name, event):
    self.sent.append(messaging.log_from_bytes(event.to_bytes()))

  def tick(self, frames=("cabin", "wide"), wide_late_ns=0):
    self.clock[0] += STEP_NS
    self.messages.refresh()
    self.frame += 2
    for name in frames:
      self.cameras[name].frame = (self.clock[0] + BOOT_OFFSET_NS - 20_000_000 - (wide_late_ns if name == "wide" else 0), self.frame)
    before = len(self.sent)
    self.runtime.tick()
    self.runtime.heartbeat()
    clocks = {"now_mono_ns": self.clock[0], "now_boot_ns": self.clock[0] + BOOT_OFFSET_NS, "settings_fingerprint": self.saved.fingerprint}
    for event in self.sent[before:]:
      self.reader.read(event, **clocks)
    return self.reader.current_at(**clocks)

  def show(self, camera, window, inner, outer, height):
    """A car between two bearings (degrees off the camera's axis) in one window."""
    x0, _, x1, _ = WINDOWS[camera, window]
    scale = (x1 - x0) / ti.INPUT_SIZE[0]
    sign = -1 if (x0 + x1) / 2 < FRAME_SIZE[0] / 2 else 1
    xs = sorted((FRAME_SIZE[0] / 2 + sign * np.radians(angle) * FOCAL - x0) / scale for angle in (inner, outer))
    self.detector.boxes[camera, window] = np.array([[xs[0], 60, xs[1], 60 + height * FOCAL / scale, 0.9]])


def beside(drive, window="right"):
  """A car alongside, just behind the cameras. The cabin picture is mirrored: its right window is the car's left."""
  side = "left" if window == "right" else "right"
  view = VIEWS[side][1]
  inner, outer, height = expected(np.array([-5.0, 0.0, 2.0]), view)
  drive.show("cabin", window, max(inner, view.inner), min(outer, view.outer), float(np.exp(height)))


@pytest.mark.parametrize(("window", "left"), [("right", True), ("left", False)])
def test_a_car_beside_us_warns_on_its_own_side_and_clears(monkeypatch, window, left):
  drive = Drive(monkeypatch)
  beside(drive, window)
  for _ in range(15):
    warning = drive.tick()
  assert (warning.display_left.warning, warning.display_right.warning) == (left, not left)
  state = drive.sent[-1].spotMonitorState.observation.runtimeState
  assert drive.sent[-1].spotMonitorState.tracking
  car, = drive.sent[-1].spotMonitorState.trackedCars
  assert car.left == left and car.warning and abs(car.ahead + 5) < 2 and abs(car.aside - 2) < 1.5
  assert 0.45 < car.confidence < 1  # The tracker's own, not the default.
  assert "tracker valid" in state and f"{'L' if left else 'R'} 1 next 0 further" in state
  drive.detector.boxes.clear()
  for _ in range(60):
    warning = drive.tick()
  assert not warning.display_left.warning and not warning.display_right.warning
  assert warning.display_left.status == "clear"


def test_a_car_beside_us_warns_while_both_stand_still(monkeypatch):
  drive = Drive(monkeypatch)
  drive.messages.values["carState"].vEgo = 0.0
  beside(drive)
  for _ in range(15):
    warning = drive.tick()
  assert warning.display_left.warning and not warning.display_right.warning


def test_nothing_runs_while_vasm_is_off(monkeypatch):
  drive = Drive(monkeypatch, enabled=False)
  beside(drive)
  for _ in range(15):
    warning = drive.tick()
  assert drive.runtime.inference is None and not warning.display_left.warning


def test_a_failed_model_clears_the_warning_and_is_loaded_again(monkeypatch):
  drive = Drive(monkeypatch)
  beside(drive)
  for _ in range(60):
    warning = drive.tick()
  assert warning.display_left.warning
  drive.detector.error = RuntimeError("DSP died")
  warning = drive.tick()
  assert not warning.display_left.warning and drive.detector.closed
  assert not drive.sent[-1].spotMonitorState.tracking and not len(drive.sent[-1].spotMonitorState.trackedCars)
  assert "DSP died" in drive.sent[-1].spotMonitorState.observation.runtimeState
  drive.detector.error = None
  for _ in range(20):
    warning = drive.tick()
  assert warning.display_left.warning


@pytest.mark.parametrize("trouble", ["one camera", "out of step", "too slow", "not driving"])
def test_trouble_clears_the_warning(monkeypatch, trouble):
  drive = Drive(monkeypatch)
  beside(drive)
  for _ in range(20):
    warning = drive.tick()
  assert warning.display_left.warning
  options = {}
  if trouble == "one camera":
    options = {"frames": ("cabin",)}
  elif trouble == "out of step":
    options = {"wide_late_ns": 50_000_000}
  elif trouble == "too slow":
    drive.detector.delay = lambda: drive.clock.__setitem__(0, drive.clock[0] + 600_000_000)
  else:
    drive.messages.values["carState"].canValid = False
  for _ in range(12):
    warning = drive.tick(**options)
  assert not warning.display_left.warning


def show_road(drive, left_edge, left_line=5.4, probability=0.9, late_ns=0):
  """The driving model's lines and edges, the same all the way ahead."""
  model = messaging.new_message("modelV2").modelV2
  model.timestampEof = drive.clock[0] + STEP_NS + BOOT_OFFSET_NS - 20_000_000 - late_ns
  model.laneLines = [{"y": [y] * 33} for y in (-left_line, -1.7, 1.8, 5.5)]
  model.laneLineProbs = [probability] * 4
  model.roadEdges = [{"y": [y] * 33} for y in (-left_edge, 9.0)]
  model.roadEdgeStds = [0.2, 0.2]
  drive.messages.values["modelV2"] = model


@pytest.mark.parametrize(("road", "warns"), [
  ({"left_edge": 8.0}, True),
  ({"left_edge": 2.4}, False),  # A wall right beside us: whatever is seen there is not a car in the next lane.
  ({"left_edge": 2.4, "late_ns": 2_000_000_000}, True),  # Too old to go by.
])
def test_the_road_edge_can_rule_out_a_car(monkeypatch, road, warns):
  drive = Drive(monkeypatch)
  beside(drive)
  for _ in range(30):
    show_road(drive, **road)
    warning = drive.tick()
  assert warning.display_left.warning == warns
  assert drive.runtime.status == "valid"
