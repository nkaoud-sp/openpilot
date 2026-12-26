"""Turn V-ASM recordings into one small zip per recording, while parked.

A raw recording is about 225 MB a minute. The export keeps the four side windows the tracker needs, the car's motion, and
what V-ASM and the car's own blind-spot sensors said. It leaves out location, sound, VIN and the rest of the cabin; the
cabin windows can still show part of the people in the front seats. Originals stay in the log folder.
"""

from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

import capnp
import ffmpeg
import zstandard

from openpilot.cereal import log
from openpilot.common.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.spot_monitor.recording import exports_root, is_recorded
from openpilot.starpilot.spot_monitor.side_windows import WINDOWS, windows_for
from openpilot.system.loggerd.xattr_cache import getxattr, setxattr

EXPORTED_ATTR = "user.vasm_exported"
VIDEOS = {"wide": "ecamera.hevc", "cabin": "dcamera.hevc"}
INDEXES = {"wideRoadEncodeIdx": "wide", "cabinEncodeIdx": "cabin", "narrowRoadEncodeIdx": "narrow"}
OUTPUT_SIZE = (640, 512)  # Twice the detector's input, so labels can be made from it.
CAR_STATE_EVERY = 5  # 100 Hz to the cameras' 20 Hz.
MAX_EXPORTS_BYTES = 10 * 1024 ** 3
IDLE_SECONDS = 10


def recorded_segments(root: Path) -> dict[str, list[Path]]:
  """Finished recorded segments that still need exporting, by route, in order."""
  routes: dict[str, list[Path]] = defaultdict(list)
  for path in root.iterdir() if root.is_dir() else ():
    route, _, number = path.name.rpartition("--")
    try:
      if not route or not number.isdigit() or not is_recorded(path) or getxattr(str(path), EXPORTED_ATTR) is not None:
        continue
      if any(name.endswith(".lock") for name in os.listdir(path)):
        continue
    except OSError:  # The deleter got there first.
      continue
    routes[route].append(path)
  return {route: sorted(paths, key=lambda p: int(p.name.rpartition("--")[2])) for route, paths in sorted(routes.items())}


def frame_size(video: Path) -> tuple[int, int]:
  out = subprocess.run([os.path.join(ffmpeg.BIN_DIR, "ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height", "-of", "csv=p=0", str(video)], check=True, capture_output=True, text=True).stdout
  width, height = out.strip().splitlines()[0].split(",")[:2]
  return int(width), int(height)


def export_video(video: Path, camera: str, output: Path) -> tuple[int, int]:
  """Write this camera's side windows as MP4s with one output frame per input frame. Return the input frame size."""
  size = frame_size(video)
  command = [os.path.join(ffmpeg.BIN_DIR, "ffmpeg"), "-v", "error", "-nostdin", "-y", "-r", "20", "-i", str(video)]
  for (window_camera, side), (x0, y0, x1, y1) in windows_for(size).items():
    if window_camera == camera:
      command += ["-map", "0:v", "-vf", f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0},scale={OUTPUT_SIZE[0]}:{OUTPUT_SIZE[1]},format=yuv420p",
                  "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-g", "100",
                  str(output / f"{camera}_{side}.mp4")]
  subprocess.run(command, check=True, capture_output=True, text=True)
  return size


def _side(side) -> dict:
  return {"status": str(side.status), "confidence": round(float(side.confidence), 4), "warning": bool(side.warning),
          "frame": int(side.sourceFrameId)}


def read_log(path: Path) -> tuple[dict, str | None]:
  """The few signals the tracker needs, and what is wrong with the log, if anything. `video` is the frame's place in the MP4."""
  with open(path, "rb") as f:
    data = zstandard.ZstdDecompressor().stream_reader(f).read()
  result: dict = {"frames": {name: [] for name in INDEXES.values()}, "car": [], "vasm": [], "calibration": []}
  seen = 0
  try:
    for event in log.Event.read_multiple_bytes(data):
      kind = event.which()
      if kind in INDEXES:
        index = getattr(event, kind)
        result["frames"][INDEXES[kind]].append({"frame": index.frameId, "video": index.segmentId, "eof": index.timestampEof})
      elif kind == "carState":
        if seen % CAR_STATE_EVERY == 0:
          car = event.carState
          result["car"].append({"t": event.logMonoTime, "v": round(car.vEgo, 3), "steer": round(car.steeringAngleDeg, 2),
                                "yaw": round(car.yawRate, 4), "blink_l": car.leftBlinker, "blink_r": car.rightBlinker,
                                "bsm_l": car.leftBlindspot, "bsm_r": car.rightBlindspot, "gear": str(car.gearShifter)})
        seen += 1
      elif kind == "spotMonitorState":
        state = event.spotMonitorState
        result["vasm"].append({"t": event.logMonoTime} | {
          name: {"left": _side(getattr(state, field).left), "right": _side(getattr(state, field).right)}
          for name, field in (("cabin", "observation"), ("wide", "wideObservation"), ("narrow", "roadObservation"))})
      elif kind == "liveCalibration":
        result["calibration"].append({"t": event.logMonoTime, "rpy": [round(v, 5) for v in event.liveCalibration.rpyCalib]})
  except capnp.KjException as error:  # Cut short by a power loss: everything before the cut is still good.
    return result, f"log ends early: {error}"
  return result, None if any(result["frames"].values()) else "log has no video frames"


def export_segment(segment: Path, output: Path) -> list[str]:
  """Export one segment and return what could not be exported; one bad file must not lose the rest."""
  output.mkdir(parents=True, exist_ok=True)
  problems = []
  sizes = {}
  for camera, name in VIDEOS.items():
    try:
      if not (segment / name).is_file():
        raise ValueError(f"{name} is missing")
      sizes[camera] = export_video(segment / name, camera, output)
    except subprocess.CalledProcessError as error:
      problems.append(f"{segment.name}: {camera}: {(error.stderr or '').strip()[-300:]}")
    except (OSError, ValueError, IndexError) as error:
      problems.append(f"{segment.name}: {camera}: {error}")
  try:
    data, problem = read_log(segment / "rlog.zst")
    with gzip.open(output / "log.json.gz", "wt") as f:
      json.dump(data | {"frame_size": sizes}, f, separators=(",", ":"))
  except (OSError, zstandard.ZstdError) as error:
    problem = str(error)
  if problem:
    problems.append(f"{segment.name}: log: {problem}")
  return problems


def export_route(route: str, segments: list[Path], root: Path) -> Path:
  work = root / f".{route}"
  shutil.rmtree(work, ignore_errors=True)
  problems = []
  for segment in segments:
    problems += export_segment(segment, work / segment.name.rpartition("--")[2])
  (work / "recording.json").write_text(json.dumps({"version": 1, "route": route, "segments": [s.name for s in segments],
                                                    "windows": [f"{c}_{s}" for c, s in WINDOWS], "problems": problems}, indent=2))
  target = root / f"{route}.zip"
  if target.exists():  # Part of this route was exported before, for example up to a power loss.
    target = root / f"{route}--from{segments[0].name.rpartition('--')[2]}.zip"
  partial = target.with_suffix(".partial")
  with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
    for file in sorted(p for p in work.rglob("*") if p.is_file()):
      archive.write(file, file.relative_to(work))
  partial.replace(target)
  for segment in segments:
    setxattr(str(segment), EXPORTED_ATTR, b"1")
  shutil.rmtree(work, ignore_errors=True)
  for problem in problems:
    cloudlog.warning(f"V-ASM export: {problem}")
  return target


def prune(root: Path, limit: int = MAX_EXPORTS_BYTES) -> None:
  """Drop the oldest exports over the limit, always keeping the newest."""
  exports = sorted(root.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
  total = 0
  for i, path in enumerate(exports):
    total += path.stat().st_size
    if i and total > limit:
      path.unlink()


def main() -> None:
  os.nice(19)
  root = exports_root()
  root.mkdir(parents=True, exist_ok=True)
  for leftover in root.glob("*.partial"):
    leftover.unlink()
  while True:
    for route, segments in recorded_segments(Path(Paths.log_root())).items():
      try:
        cloudlog.info(f"V-ASM export: {export_route(route, segments, root)}")
      except OSError:  # Disk full, or a segment deleted meanwhile; the next pass starts over.
        cloudlog.exception(f"V-ASM export failed for {route}")
      prune(root)
    time.sleep(IDLE_SECONDS)


if __name__ == "__main__":
  main()
