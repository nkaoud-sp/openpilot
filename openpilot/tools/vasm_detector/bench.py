"""Try the live tracker on the device without a car: one recorded minute through the real DSP, at the live speed.

python -m openpilot.tools.vasm_detector.bench [RECORDING.zip] [MINUTE]

Without a zip it takes the newest one made by "Record for V-ASM". The result file next to the recordings holds the boxes and
timings of every look, no pictures, to compare with the original network.
"""

import argparse
import bisect
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

import ffmpeg
import numpy as np

from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.starpilot.spot_monitor.recording import exports_root
from openpilot.starpilot.spot_monitor.runtime import busy_percent
from openpilot.starpilot.spot_monitor.side_lanes import UNKNOWN, RoadReader
from openpilot.starpilot.spot_monitor.side_tracker import CAMERA_SIDES, VIEWS, SideTracker, from_box
from openpilot.starpilot.spot_monitor.side_windows import WINDOWS
from openpilot.starpilot.spot_monitor.tracker_inference import MODEL_SHA256, TrackerInference
from openpilot.starpilot.spot_monitor.tracker_runtime import INTERVAL_NS
from openpilot.starpilot.vision_cpu import LITTLE_CORES

EVERY = INTERVAL_NS // 50_000_000  # Of the cameras' 20 Hz.
LANES_TTL_NS = 500_000_000
RESULT = "tracker_bench.json.gz"


def pick(root: Path, name: str | None, minute: str | None) -> tuple[Path, str]:
  """A zip and one of its minutes that has the car's speed."""
  zips = [Path(name) if Path(name).is_file() else root / name] if name else sorted(root.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
  for path in zips:
    with zipfile.ZipFile(path) as archive:
      minutes = sorted((n.split("/")[0] for n in archive.namelist() if n.endswith("/log.json.gz")), key=int)
      for candidate in [minute] if minute else minutes:
        if candidate in minutes and json.loads(gzip.decompress(archive.read(f"{candidate}/log.json.gz")))["car"]:
          return path, candidate
  raise SystemExit(f"No recorded minute with the car's speed found in {name or root}")


class Window:
  """A recorded side window, back at the size it has in a camera frame."""

  def __init__(self, video: Path, key: tuple[str, str]):
    x0, y0, x1, y1 = WINDOWS[key]
    self.shape = ((y1 - y0) * 3 // 2, x1 - x0)
    # Lowest priority, so that decoding, which a drive does not need, hardly slows the looks.
    self.process = subprocess.Popen(["nice", "-n", "19", os.path.join(ffmpeg.BIN_DIR, "ffmpeg"), "-v", "error", "-nostdin", "-threads", "1", "-i", str(video),
                                     "-vf", f"scale={x1 - x0}:{y1 - y0}", "-fps_mode", "passthrough",
                                     "-pix_fmt", "nv12", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)

  def read(self) -> np.ndarray | None:
    assert self.process.stdout is not None
    size = self.shape[0] * self.shape[1]
    raw = self.process.stdout.read(size * EVERY)[:size]
    return np.frombuffer(raw, np.uint8).reshape(self.shape) if len(raw) == size else None

  def close(self) -> None:
    self.process.kill()
    self.process.communicate()


def replay(folder: Path, inference, *, pace: bool = True, looks: int | None = None) -> list[dict]:
  log = json.loads(gzip.decompress((folder / "log.json.gz").read_bytes()))
  car_times, lane_times = [c["t"] for c in log["car"]], [lane["eof"] for lane in log["lanes"]]
  trackers, readers = ({side: kind(arg) for side, arg in args} for kind, args in ((SideTracker, VIEWS.items()), (RoadReader, zip(VIEWS, VIEWS, strict=True))))
  roads, last_lane = dict.fromkeys(VIEWS, UNKNOWN), -1
  windows = {key: Window(folder / f"{key[0]}_{key[1]}.mp4", key) for key in WINDOWS}
  results: list[dict] = []
  due = time.monotonic()
  try:
    for frame in log["frames"]["wide"][::EVERY][:looks]:
      crops = {key: window.read() for key, window in windows.items()}
      if any(crop is None for crop in crops.values()):
        break
      if pace:
        time.sleep(max(0.0, due - time.monotonic()))
        due = max(due, time.monotonic() - 0.05) + INTERVAL_NS / 1e9
      eof = frame["eof"]
      car = log["car"][max(bisect.bisect_right(car_times, eof) - 1, 0)]
      start = time.monotonic_ns()
      boxes = inference(crops)
      detected = time.monotonic_ns()
      parts = dict(getattr(inference, "milliseconds", {}))
      lane = bisect.bisect_right(lane_times, eof) - 1
      if lane < 0 or eof - lane_times[lane] > LANES_TTL_NS:
        roads = dict.fromkeys(VIEWS, UNKNOWN)
      elif lane != last_lane:
        found = log["lanes"][lane]
        dt = min((lane_times[lane] - lane_times[last_lane]) / 1e9, 0.5) if last_lane >= 0 else 0.0
        roads = {side: reader.update(dt, car["v"], found["lines"], found["probs"], found["edges"], found["edge_stds"]) for side, reader in readers.items()}
        last_lane = lane
      warnings = {}
      for side, cameras in CAMERA_SIDES.items():
        seen = {camera: [from_box(box, camera, side) for box in boxes[camera, window]] for camera, window in cameras.items()}
        tracks = trackers[side].step(eof / 1e9, seen, car["v"], roads[side])
        warnings[side] = any(track.blind_spot and track.heading(car["v"]) == "along" for track in tracks)
      end = time.monotonic_ns()
      results.append({"video": frame["video"], "look_ms": (end - start) / 1e6, "parts": {**parts, "tracker": (end - detected) / 1e6}, "warnings": warnings,
                      "bsm": {"left": car["bsm_l"], "right": car["bsm_r"]},
                      "boxes": {f"{c}_{s}": np.round(boxes[c, s], 3).tolist() for c, s in WINDOWS}})
  finally:
    for window in windows.values():
      window.close()
  if not results:
    raise SystemExit("The recording has no readable pictures")
  return results


def summary(results: list[dict]) -> str:
  times = np.array([r["look_ms"] for r in results])
  half, late, worst = (float(np.percentile(times, q)) for q in (50, 95, 100))
  busy = busy_percent(int(late * 1e6), INTERVAL_NS)
  lines = [f"{len(results)} looks. A look takes {half:.0f} ms usually, {late:.0f} ms at the slow end (95%), {worst:.0f} ms at worst.",
           f"Busy: {busy_percent(int(half * 1e6), INTERVAL_NS)}% usually, {busy}% at the slow end. It has to stay under 100%.",
           "Of that: " + ", ".join(f"{part} {np.median([r['parts'][part] for r in results]):.0f} ms" for part in results[0]["parts"]) + "."]
  for side in VIEWS:
    warned, sensed = (sum(r[kind][side] for r in results) * INTERVAL_NS / 1e9 for kind in ("warnings", "bsm"))
    lines.append(f"Seconds of warning, {side}: {warned:.1f} (the car's own sensor: {sensed:.1f})")
  return "\n".join(lines)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("recording", nargs="?")
  parser.add_argument("minute", nargs="?")
  args = parser.parse_args()
  if not Params().get_bool("IsOffroad"):
    raise SystemExit("Only while parked, with openpilot started and showing its home screen")
  path, minute = pick(exports_root(), args.recording, args.minute)
  print(f"{path.name}, minute {minute}. Loading the detector on the DSP...", flush=True)
  os.nice(max(0, 10 - os.getpriority(os.PRIO_PROCESS, 0)))  # As the live tracker runs.
  set_core_affinity(list(LITTLE_CORES))
  started = time.monotonic()
  inference = TrackerInference()
  load_seconds = time.monotonic() - started
  try:
    print(f"Loaded in {load_seconds:.1f} s. Playing the recording, about a minute...", flush=True)
    with tempfile.TemporaryDirectory(dir=exports_root()) as folder, zipfile.ZipFile(path) as archive:
      for name in ["log.json.gz", *(f"{c}_{s}.mp4" for c, s in WINDOWS)]:
        (Path(folder) / name).write_bytes(archive.read(f"{minute}/{name}"))
      results = replay(Path(folder), inference)
  finally:
    inference.close()
  target = exports_root() / RESULT
  target.write_bytes(gzip.compress(json.dumps({"recording": path.name, "minute": minute, "model": MODEL_SHA256, "load_seconds": load_seconds,
                                               "looks": results}).encode()))
  print(f"\n{summary(results)}\n\nDetails: {target}")


if __name__ == "__main__":
  main()
