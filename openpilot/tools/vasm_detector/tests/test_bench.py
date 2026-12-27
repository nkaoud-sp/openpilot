"""The desk test of the live tracker: picking a recording and playing it, with the detector faked."""
import gzip
import json
import os
import subprocess
import sys
import zipfile

import ffmpeg
import numpy as np
import pytest

from openpilot.common.params import Params
from openpilot.starpilot.spot_monitor.side_windows import WINDOWS
from openpilot.tools.vasm_detector import bench

FRAMES = 12


def recorded_log(cars=True):
  frames = [{"frame": i, "video": i, "eof": 10 ** 9 + i * 50_000_000} for i in range(FRAMES)]
  car = {"t": 10 ** 9, "v": 20.0, "bsm_l": True, "bsm_r": False}
  lanes = {"eof": 10 ** 9, "lines": [[y] * 4 for y in (-5.4, -1.7, 1.8, 5.5)], "probs": [0.9] * 4, "edges": [[-8.0] * 4, [9.0] * 4], "edge_stds": [0.2, 0.2]}
  return gzip.compress(json.dumps({"frames": {"wide": frames}, "car": [car] if cars else [], "lanes": [lanes]}).encode())


def test_a_recording_plays_at_the_trackers_speed(tmp_path):
  (tmp_path / "log.json.gz").write_bytes(recorded_log())
  raw = tmp_path / "raw.yuv"
  raw.write_bytes(b"".join(bytes([20 + 10 * i]) * (640 * 512) + bytes([128]) * (640 * 256) for i in range(FRAMES)))
  for camera, side in WINDOWS:
    subprocess.run([os.path.join(ffmpeg.BIN_DIR, "ffmpeg"), "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "640x512",
                    "-r", "20", "-i", str(raw), "-c:v", "libx264", str(tmp_path / f"{camera}_{side}.mp4")], check=True)
  seen = []

  def detector(crops):
    assert {key: crop.shape for key, crop in crops.items()} == {key: ((y1 - y0) * 3 // 2, x1 - x0) for key, (x0, y0, x1, y1) in WINDOWS.items()}
    seen.append(int(crops["wide", "left"][100, 100]))
    return {key: np.zeros((0, 5)) for key in crops}

  results = bench.replay(tmp_path, detector, pace=False)
  assert [r["video"] for r in results] == list(range(0, FRAMES, 3))
  np.testing.assert_allclose(seen, range(20, 140, 30), atol=3)  # Every third picture, each with its own log entry.
  assert "4 looks" in bench.summary(results) and "left: 0.0 (the car's own sensor: 0.6)" in bench.summary(results)


def test_only_minutes_with_speed_are_picked(tmp_path):
  with zipfile.ZipFile(tmp_path / "drive.zip", "w") as archive:
    archive.writestr("3/log.json.gz", recorded_log(cars=False))
    archive.writestr("10/log.json.gz", recorded_log())
  assert bench.pick(tmp_path, None, None) == (tmp_path / "drive.zip", "10")
  assert bench.pick(tmp_path, "drive.zip", "10")[1] == "10"
  with pytest.raises(SystemExit):
    bench.pick(tmp_path, "drive.zip", "3")


def test_the_command_runs_with_the_real_settings(tmp_path, monkeypatch, capsys):
  class Detector:
    def close(self):
      pass

  with zipfile.ZipFile(tmp_path / "drive.zip", "w") as archive:
    for name in ("log.json.gz", *(f"{camera}_{side}.mp4" for camera, side in WINDOWS)):
      archive.writestr(f"10/{name}", recorded_log())
  look = {"look_ms": 60.0, "parts": {"dsp": 50.0, "tracker": 2.0}, "warnings": {"left": True, "right": False}, "bsm": {"left": True, "right": False}}
  monkeypatch.setattr(bench, "exports_root", lambda: tmp_path)
  monkeypatch.setattr(bench, "TrackerInference", Detector)
  monkeypatch.setattr(bench, "replay", lambda folder, inference: [look] * 10)
  monkeypatch.setattr(bench, "set_core_affinity", lambda cores: None)
  monkeypatch.setattr(os, "nice", lambda by: 0)
  monkeypatch.setattr(sys, "argv", ["bench"])
  Params().put_bool("IsOffroad", False, block=True)
  with pytest.raises(SystemExit):
    bench.main()
  Params().put_bool("IsOffroad", True, block=True)
  bench.main()
  out = capsys.readouterr().out
  assert "Busy: 40%" in out and "dsp 50 ms, tracker 2 ms" in out and (tmp_path / bench.RESULT).is_file()
