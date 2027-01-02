from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import zipfile

import ffmpeg
import pytest
import zstandard

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.starpilot.spot_monitor import recording_export as export
from openpilot.starpilot.spot_monitor.recording import KEY, SEGMENT_ATTR, ParkedLimit
from openpilot.starpilot.spot_monitor.side_windows import WINDOWS, windows_for
from openpilot.system.loggerd.xattr_cache import setxattr
from openpilot.system.manager.process_config import managed_processes

FRAMES = 12


def run(tool, *args):
  return subprocess.run([os.path.join(ffmpeg.BIN_DIR, tool), "-v", "error", *args], check=True, capture_output=True)


def video(path: Path, size=(1928, 1208)):
  """Dark frames with the left window's top-left quarter lit. H.264 in MP4, as the bundled ffmpeg cannot write the device's HEVC."""
  w, h = size
  x0, y0, x1, y1 = WINDOWS["wide" if path.name == "ecamera.hevc" else "cabin", "left"]
  rows = bytearray(b"\x20" * (w * h))
  if size == (1928, 1208):
    for y in range(y0, (y0 + y1) // 2):
      rows[y * w + x0:y * w + (x0 + x1) // 2] = b"\xd0" * ((x1 - x0) // 2)
  raw = path.with_suffix(".yuv")
  raw.write_bytes((bytes(rows) + b"\x80" * (w * h // 2)) * FRAMES)
  run("ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "20", "-i", str(raw),
      "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-f", "mp4", str(path))
  raw.unlink()


def rlog(path: Path):
  data = b""
  for i in range(FRAMES):
    for kind in ("wideRoadEncodeIdx", "cabinEncodeIdx"):
      message = messaging.new_message(kind)
      index = getattr(message, kind)
      index.frameId, index.segmentId, index.timestampEof = 100 + i, i, i * 50_000_000
      data += message.to_bytes()
    for _ in range(5):
      message = messaging.new_message("carState")
      message.carState.vEgo, message.carState.leftBlindspot = 20.5, True
      data += message.to_bytes()
    message = messaging.new_message("modelV2")
    message.modelV2.timestampEof = i * 50_000_000
    for lines, places in ((message.modelV2.init("laneLines", 4), (-5.4, -1.8, 1.8, 5.4)), (message.modelV2.init("roadEdges", 2), (-6, 9))):
      for line, y in zip(lines, places, strict=True):
        line.y = [y + 0.1 * k for k in range(33)]
    message.modelV2.laneLineProbs, message.modelV2.roadEdgeStds = [0.5, 1, 1, 0.25], [0.1, 0.2]
    data += message.to_bytes()
  message = messaging.new_message("extrinsicsCalibration")
  message.extrinsicsCalibration.rpyCalib, message.extrinsicsCalibration.height = [0, 0.05, 0.01], [1.25]
  data += message.to_bytes()
  message = messaging.new_message("spotMonitorState")
  side = message.spotMonitorState.init("wideObservation").left
  side.status, side.confidence, side.warning = "warning", 0.9, True
  for text in ("tracker valid, 98 ms a look", "tracker valid, 99 ms a look", "tracker unavailable: model load (error 7)"):
    message.spotMonitorState.wideObservation.runtimeState = text
    data += message.to_bytes()
  for sign_max in (0.0, 85 / 3.6, 85 / 3.6):
    message = messaging.new_message("longitudinalPlanSP")
    message.longitudinalPlanSP.speedSignMax = sign_max
    data += message.to_bytes()
  message = messaging.new_message("speedSignTouch")
  message.speedSignTouch.limitKph, message.speedSignTouch.forget = 60, True
  data += message.to_bytes()
  message = messaging.new_message("gpsLocationSP")
  place = message.gpsLocationSP
  place.latitude, place.longitude, place.horizontalAccuracy, place.fused = 12.5, 34.5, 4.26, True
  data += message.to_bytes()
  message = messaging.new_message("speedSignState")
  message.speedSignState.limitKph, message.speedSignState.lookMilliseconds = 80, 31.4
  sign = message.speedSignState.init("sightings", 1)[0]
  sign.limitKph, sign.confidence, sign.x, sign.y, sign.size = 80, 0.95, 410.4, 77, 25
  path.write_bytes(zstandard.compress(data + message.to_bytes()))


@pytest.fixture
def segment(tmp_path):
  path = tmp_path / "realdata" / "00000001--abcdef0123--3"
  path.mkdir(parents=True)
  setxattr(str(path), SEGMENT_ATTR, b"1")
  for name in ("ecamera.hevc", "dcamera.hevc"):
    video(path / name)
  rlog(path / "rlog.zst")
  return path


def test_export_keeps_every_frame_window_and_signal(segment, tmp_path):
  out = tmp_path / "out"
  out.mkdir()
  assert export.recorded_segments(segment.parent) == {"00000001--abcdef0123": [segment]}
  (out / export.WORK).mkdir()
  progress = []
  export.export_all(segment.parent, out, Counter(), progress.append)
  assert progress == ["0 / 1", "1 / 1", ""]
  target = out / "00000001--abcdef0123--3-3.zip"
  assert export.recorded_segments(segment.parent) == {}  # Not exported twice.
  assert sorted(p.name for p in out.rglob("*")) == [export.WORK, target.name]
  assert not segment.exists()  # Safely in the zip.
  with zipfile.ZipFile(target) as archive:
    assert set(archive.namelist()) == {"recording.json", "3/log.json.gz"} | {f"3/{c}_{s}.mp4" for c, s in WINDOWS}
    archive.extractall(tmp_path)
  assert json.loads((tmp_path / "recording.json").read_text())["problems"] == []
  data = json.loads(gzip.decompress((tmp_path / "3/log.json.gz").read_bytes()))
  assert [f["frame"] for f in data["frames"]["cabin"]] == list(range(100, 100 + FRAMES))
  assert len(data["car"]) == FRAMES and data["car"][0]["v"] == 20.5 and data["car"][0]["bsm_l"] is True
  assert [x["eof"] for x in data["lanes"]] == [i * 50_000_000 for i in range(0, FRAMES, 4)]
  assert data["lanes"][0]["lines"][3] == [5.4, 5.8, 6.2, 6.6] and data["lanes"][0]["probs"] == [0.5, 1, 1, 0.25]
  assert data["lanes"][0]["edges"][0][0] == -6 and data["lanes"][0]["edge_stds"] == [0.1, 0.2]
  assert data["calibration"][0] == {"t": data["calibration"][0]["t"], "rpy": [0, 0.05, 0.01], "height": [1.25]}
  assert data["signs"] == [{"t": data["signs"][0]["t"], "limit": 80, "remembered": False, "ignored": 0, "ms": 31, "seen": [[80, 0.95, 410, 77, 25]]}]
  assert [change["kph"] for change in data["sign_max"]] == [85]
  assert [(touch["limit"], touch["ignored"], touch["forget"]) for touch in data["sign_touches"]] == [(60, False, True)]
  assert data["gps"] == [{"t": data["gps"][0]["t"], "accuracy": 4.3, "fused": True}]  # Never the place.
  assert [state["text"] for state in data["vasm_states"]] == ["tracker valid, 98 ms a look", "tracker unavailable: model load (error 7)"]
  assert data["vasm"][0]["wide"]["left"] == {"status": "warning", "confidence": 0.9, "warning": True, "frame": 0}
  for camera, side in WINDOWS:
    run("ffmpeg", "-i", str(tmp_path / f"3/{camera}_{side}.mp4"), "-f", "rawvideo", "-pix_fmt", "yuv420p", str(tmp_path / f"{camera}_{side}.yuv"))
    raw = (tmp_path / f"{camera}_{side}.yuv").read_bytes()
    assert len(raw) == FRAMES * 640 * 512 * 3 // 2
    inside, outside = raw[100 * 640 + 100], raw[400 * 640 + 500]
    assert abs(inside - (0xd0 if side == "left" else 0x20)) < 12 and abs(outside - 0x20) < 12


@pytest.mark.parametrize("reason", ["not ours", "problem", "bookmark", "bookmark after", "damaged zip"])
def test_originals_are_kept_when_there_is_a_reason(tmp_path, monkeypatch, reason):
  log, out = tmp_path / "log", tmp_path / "out"
  ours, later = log / "r--1", log / "r--3"
  for path in (ours, later):
    path.mkdir(parents=True)
    (path / "ecamera.hevc").write_bytes(b"video")
  if reason != "not ours":
    setxattr(str(ours), SEGMENT_ATTR, b"1")
  if reason.startswith("bookmark"):
    setxattr(str(later if "after" in reason else ours), "user.preserve", b"1")
  if reason == "damaged zip":
    monkeypatch.setattr(export.zipfile.ZipFile, "testzip", lambda self: "1/video")

  def fake(segment, output):
    output.mkdir(parents=True)
    (output / "video").write_bytes(b"copy")
    return ["log: broken"] if reason == "problem" else []

  monkeypatch.setattr(export, "export_segment", fake)
  (out / export.WORK).mkdir(parents=True)
  export.export_all(log, out, Counter())
  assert (ours / "ecamera.hevc").exists() and (later / "ecamera.hevc").exists()
  assert len(list(out.glob("*.zip"))) == (reason not in ("not ours", "damaged zip"))


def test_damaged_segment_still_exports_the_rest(segment, tmp_path):
  (segment / "dcamera.hevc").write_bytes(b"not a video")
  (segment / "rlog.zst").write_bytes((segment / "rlog.zst").read_bytes()[:50])
  problems = export.export_segment(segment, tmp_path / "out")
  assert len(problems) == 2 and "cabin" in problems[0] and "log" in problems[1]
  assert (tmp_path / "out" / "wide_left.mp4").stat().st_size > 0


def test_log_cut_by_a_power_loss_keeps_what_came_before(segment, tmp_path):
  data = zstandard.decompress((segment / "rlog.zst").read_bytes(), max_output_size=1 << 24)
  (segment / "rlog.zst").write_bytes(zstandard.compress(data[:len(data) // 2 + 4]))
  result, problem = export.read_log(segment / "rlog.zst")
  assert 0 < len(result["frames"]["wide"]) < FRAMES and "ends early" in problem


def test_missing_car_data_is_reported(tmp_path):
  event = messaging.new_message("wideRoadEncodeIdx")
  (tmp_path / "rlog.zst").write_bytes(zstandard.compress(event.to_bytes()))
  result, problem = export.read_log(tmp_path / "rlog.zst")
  assert len(result["frames"]["wide"]) == 1 and "no car data" in problem


def test_other_sensor_is_exported_and_unknown_sizes_are_refused(segment, tmp_path):
  video(segment / "ecamera.hevc", (1344, 760))
  video(segment / "dcamera.hevc", (640, 480))
  problems = export.export_segment(segment, tmp_path / "out")
  assert len(problems) == 1 and "640x480" in problems[0]
  assert export.frame_size(tmp_path / "out" / "wide_right.mp4") == (640, 512)
  assert json.loads(gzip.decompress((tmp_path / "out/log.json.gz").read_bytes()))["frame_size"] == {"wide": [1344, 760]}


def test_other_sensor_windows_stay_inside_and_keep_their_shape():
  for box in windows_for((1344, 760)).values():
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 1344 and 0 <= y0 < y1 <= 760
    assert not any(v % 2 for v in box) and abs((x1 - x0) / (y1 - y0) - 1.25) < 0.01


def test_only_finished_recorded_segments_in_number_order(tmp_path):
  for n in (10, 2, 11):
    (tmp_path / f"r--{n}").mkdir()
    setxattr(str(tmp_path / f"r--{n}"), SEGMENT_ATTR, b"1")
  (tmp_path / "r--11" / "rlog.lock").touch()
  (tmp_path / "r--3").mkdir()
  (tmp_path / "boot").mkdir()
  assert [p.name for p in export.recorded_segments(tmp_path)["r"]] == ["r--2", "r--10"]
  assert export.recorded_segments(tmp_path / "missing") == {}


def test_power_cut_leaves_a_lock_that_goes_stale(tmp_path):
  path = tmp_path / "r--0"
  path.mkdir()
  setxattr(str(path), SEGMENT_ATTR, b"1")
  (path / "rlog.lock").touch()
  assert export.recorded_segments(tmp_path) == {}
  os.utime(path / "rlog.lock", (0, 0))
  assert export.recorded_segments(tmp_path) == {"r": [path]}


@pytest.fixture
def long_drive(tmp_path, monkeypatch):
  """Twelve recorded minutes and an older drive, with a stand-in for the slow video work."""
  for name in [f"00000002--b--{n}" for n in range(12)] + ["00000001--a--0"]:
    (tmp_path / "log" / name).mkdir(parents=True)
    setxattr(str(tmp_path / "log" / name), SEGMENT_ATTR, b"1")
  (tmp_path / "out" / export.WORK).mkdir(parents=True)
  exported = []
  def quick(segment, output):
    exported.append(segment.name)
    output.mkdir()
    (output / "wide_left.mp4").write_text(segment.name)
    if quick.stop_at == segment.name:
      raise quick.error
    return []
  quick.stop_at, quick.error = "", KeyboardInterrupt()
  monkeypatch.setattr(export, "export_segment", quick)
  return tmp_path / "log", tmp_path / "out", exported, quick


def zips(out):
  return sorted(p.name for p in out.glob("*.zip"))


def test_long_drive_becomes_parts_and_resumes_after_the_car_starts(long_drive):
  log, out, exported, quick = long_drive
  quick.stop_at = "00000002--b--7"
  with pytest.raises(KeyboardInterrupt):
    export.export_all(log, out, Counter())
  assert zips(out) == ["00000002--b--0-4.zip"]  # The first five minutes are ready already.
  exported.clear()
  quick.stop_at = ""
  export.export_all(log, out, Counter())
  assert exported == [f"00000002--b--{n}" for n in range(7, 12)] + ["00000001--a--0"]  # Not 0-6 again, and newest first.
  assert zips(out) == ["00000001--a--0-0.zip", "00000002--b--0-4.zip", "00000002--b--10-11.zip", "00000002--b--5-9.zip"]
  with zipfile.ZipFile(out / "00000002--b--5-9.zip") as archive:
    assert archive.namelist() == ["recording.json"] + [f"{n}/wide_left.mp4" for n in range(5, 10)]
    assert archive.read("7/wide_left.mp4") == b"00000002--b--7"
  assert not list((out / export.WORK).iterdir())


def test_one_bad_recording_does_not_stop_the_rest_or_retry_forever(long_drive):
  log, out, exported, quick = long_drive
  quick.stop_at, quick.error = "00000002--b--6", RuntimeError("bad")
  failures = Counter()
  for _ in range(6):
    export.export_all(log, out, failures)
  assert exported.count("00000002--b--6") == export.MAX_FAILURES
  assert zips(out) == ["00000001--a--0-0.zip", "00000002--b--0-4.zip", "00000002--b--10-11.zip"]


def test_prune_keeps_the_newest(tmp_path):
  for i in range(3):
    (tmp_path / f"{i}.zip").write_bytes(b"x" * 100)
    os.utime(tmp_path / f"{i}.zip", (i, i))
  export.prune(tmp_path, 200)
  assert sorted(p.name for p in tmp_path.iterdir()) == ["1.zip", "2.zip"]
  export.prune(tmp_path, 1)
  assert [p.name for p in tmp_path.iterdir()] == ["2.zip"]


def test_parked_limit_counts_only_parked_time():
  limit = ParkedLimit(60)
  assert not limit.expired(True, False, 0)
  assert not limit.expired(True, False, 59)
  assert not limit.expired(True, True, 1000)  # Driving restarts the count.
  assert not limit.expired(True, False, 1001)
  assert limit.expired(True, False, 1061)
  assert not limit.expired(False, False, 5000)


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("recording", [False, True])
def test_record_switch_runs_recorder_without_the_car(started, recording):
  params = Params()
  params.put_bool(KEY, recording, block=True)
  class CP:
    notCar = False
  for name in ("camerad", "encoderd", "loggerd"):
    assert bool(managed_processes[name].should_run(started, params, CP)) == (started or recording)
  assert managed_processes["vasm_export"].should_run(started, params, CP) == (not started and not recording)
  for name in ("controlsd", "card", "modeld"):
    assert started or not managed_processes[name].should_run(started, params, CP)
