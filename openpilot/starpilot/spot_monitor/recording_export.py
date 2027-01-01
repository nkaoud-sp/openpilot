"""Turn V-ASM recordings into small zips, one per five minutes, while parked.

A raw recording is about 225 MB a minute. The export keeps the four side windows the tracker needs, the car's motion, and
what V-ASM and the car's own blind-spot sensors said. It leaves out location, sound, VIN and the rest of the cabin; the
cabin windows can still show part of the people in the front seats. Once a minute is safely in its zip, its original
is deleted, unless something could not be copied or the driver bookmarked it.
"""

from collections import Counter, defaultdict
from collections.abc import Callable
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import zipfile

import capnp
import ffmpeg
import zstandard

from openpilot.cereal import log
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.spot_monitor.recording import PROGRESS_KEY, exports_root, is_recorded
from openpilot.starpilot.speed_bump_export import export_events
from openpilot.starpilot.spot_monitor.side_lanes import POINTS
from openpilot.starpilot.spot_monitor.side_windows import WINDOWS, windows_for
from openpilot.system.loggerd.deleter import PRESERVE_ATTR_NAME
from openpilot.system.loggerd.xattr_cache import getxattr, setxattr

EXPORTED_ATTR = "user.vasm_exported_lanes"  # Renamed when lanes were added, so that older recordings are copied again.
VIDEOS = {"wide": "ecamera.hevc", "cabin": "dcamera.hevc"}
INDEXES = {"wideRoadEncodeIdx": "wide", "cabinEncodeIdx": "cabin", "narrowRoadEncodeIdx": "narrow"}
OUTPUT_SIZE = (640, 512)  # Twice the detector's input, so labels can be made from it.
CAR_STATE_EVERY = 5  # 100 Hz to the cameras' 20 Hz.
GPS_EVERY = 20  # Once a second.
LANES_EVERY = 4  # 20 Hz to 5 Hz.
MAX_EXPORTS_BYTES = 10 * 1024 ** 3
IDLE_SECONDS = 10
PART_SEGMENTS = 5  # Minutes per zip.
WORK = ".work"
MAX_FAILURES = 3
STALE_LOCK_SECONDS = 120


def recorded_segments(root: Path) -> dict[str, list[Path]]:
  """Finished recorded segments that still need exporting, by route, in order, newest drive first."""
  routes: dict[str, list[Path]] = defaultdict(list)
  for path in root.iterdir() if root.is_dir() else ():
    route, _, number = path.name.rpartition("--")
    try:
      if not route or not number.isdigit() or not is_recorded(path) or getxattr(str(path), EXPORTED_ATTR) is not None:
        continue
      # A power cut leaves a lock behind for good. What was written before it is still worth having.
      locks = any(name.endswith(".lock") for name in os.listdir(path))
      last_write = max((p.stat().st_mtime for p in path.iterdir()), default=0)
      if locks and time.time() - last_write < STALE_LOCK_SECONDS:  # noqa: TID251 -- file times are wall clock
        continue
    except OSError:  # The deleter got there first.
      continue
    routes[route].append(path)
  newest_first = sorted(routes.items(), reverse=True)  # Route names start with a counter.
  return {route: sorted(paths, key=lambda p: int(p.name.rpartition("--")[2])) for route, paths in newest_first}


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


def _points(line) -> list[float]:
  return [round(line.y[i], 2) for i in POINTS if i < len(line.y)]


def read_log(path: Path) -> tuple[dict, str | None]:
  """The few signals the tracker needs, and what is wrong with the log, if anything. `video` is the frame's place in the MP4."""
  with open(path, "rb") as f:
    data = zstandard.ZstdDecompressor().stream_reader(f).read()
  result: dict = {"frames": {name: [] for name in INDEXES.values()}, "car": [], "vasm": [], "calibration": [], "lanes": [], "signs": [],
                  "gps": [], "vasm_states": [], "sign_max": []}
  last_state, last_max = "", 0.0
  seen = models = places = 0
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
                                "bsm_l": car.leftBlindspot, "bsm_r": car.rightBlindspot, "gear": str(car.gearShifter),
                                "set": round(car.vCruise)})
        seen += 1
      elif kind == "spotMonitorState":
        state = event.spotMonitorState
        result["vasm"].append({"t": event.logMonoTime} | {
          name: {"left": _side(getattr(state, field).left), "right": _side(getattr(state, field).right)}
          for name, field in (("cabin", "observation"), ("wide", "wideObservation"), ("narrow", "roadObservation"))} | (
          {"cars": [{"id": car.id, "left": car.left, "ahead": round(car.ahead, 1), "aside": round(car.aside, 1), "warning": car.warning,
                     "confidence": round(car.confidence, 2), "kind": str(car.kind)}
                    for car in state.trackedCars]} if state.tracking else {}))
        lanes = (state.observation, state.wideObservation, state.roadObservation)
        text = " / ".join(lane.runtimeState for lane in lanes if lane.runtimeState)  # Says why nothing is detected.
        if (without_numbers := re.sub(r"\d+", "", text)) != last_state:
          last_state = without_numbers
          result["vasm_states"].append({"t": event.logMonoTime, "text": text})
      elif kind == "speedSignState":
        state = event.speedSignState
        result["signs"].append({"t": event.logMonoTime, "limit": state.limitKph, "remembered": state.remembered, "ms": round(state.lookMilliseconds),
                                "seen": [[seen.limitKph, round(seen.confidence, 2), round(seen.x), round(seen.y), round(seen.size)]
                                         for seen in state.sightings]})
      elif kind == "longitudinalPlanSP":
        if (sign_max := event.longitudinalPlanSP.speedSignMax) != last_max:  # Where a sign put the max speed.
          last_max = sign_max
          result["sign_max"].append({"t": event.logMonoTime, "kph": round(sign_max * 3.6)})
      elif kind == "gpsLocationSP":
        if places % GPS_EVERY == 0:  # Only how good it was: recordings are shared, and never say where we were.
          place = event.gpsLocationSP
          result["gps"].append({"t": event.logMonoTime, "accuracy": round(place.horizontalAccuracy, 1), "fused": place.fused})
        places += 1
      elif kind == "extrinsicsCalibration":
        calibration = event.extrinsicsCalibration
        result["calibration"].append({"t": event.logMonoTime, "rpy": [round(v, 5) for v in calibration.rpyCalib],
                                      "height": [round(v, 3) for v in calibration.height]})
      elif kind == "modelV2":
        if models % LANES_EVERY == 0:
          model = event.modelV2
          # Left to right: the far line of the lane to our left, our own two, the far line to our right. Meters, right is positive.
          result["lanes"].append({"eof": model.timestampEof, "lines": [_points(line) for line in model.laneLines],
                                  "probs": [round(p, 3) for p in model.laneLineProbs], "edges": [_points(edge) for edge in model.roadEdges],
                                  "edge_stds": [round(s, 2) for s in model.roadEdgeStds]})
        models += 1
  except capnp.KjException as error:  # Cut short by a power loss: everything before the cut is still good.
    return result, f"log ends early: {error}"
  if not any(result["frames"].values()):
    return result, "log has no video frames"
  return result, None if result["car"] else "no car data, so no speed: was the car recognized?"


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
    event_log = segment / "speed_bump_events.jsonl"
    if event_log.is_file():
      shutil.copy2(event_log, output / event_log.name)
  except (OSError, zstandard.ZstdError) as error:
    problem = str(error)
  if problem:
    problems.append(f"{segment.name}: log: {problem}")
  return problems


def parts(segments: list[Path]) -> list[list[Path]]:
  """Fixed groups of minutes, so a long drive becomes several zips and the first is ready early."""
  groups: dict[int, list[Path]] = defaultdict(list)
  for segment in segments:
    groups[int(segment.name.rpartition("--")[2]) // PART_SEGMENTS].append(segment)
  return [groups[k] for k in sorted(groups)]


def _on_disk(path: Path) -> None:
  """A power cut from here on cannot lose it."""
  fd = os.open(path, os.O_RDONLY)
  try:
    os.fsync(fd)
  finally:
    os.close(fd)


def bookmarked(segment: Path) -> bool:
  """A bookmark also covers the two minutes before it, as in deleter.py."""
  route, _, number = segment.name.rpartition("--")
  near = [segment.with_name(f"{route}--{int(number) + i}") for i in range(3)]
  return any(path.is_dir() and getxattr(str(path), PRESERVE_ATTR_NAME) is not None for path in near)


def delete_original(segment: Path) -> None:
  """Only what our own Record switch made, and only after its zip was checked."""
  try:
    if is_recorded(segment) and not bookmarked(segment):
      shutil.rmtree(segment)
  except OSError:  # The zip is what counts; the deleter gets the rest when space runs low.
    cloudlog.exception(f"V-ASM export: could not delete {segment.name}")


def export_part(segments: list[Path], root: Path, on_segment: Callable[[], None] = lambda: None) -> Path:
  """Export these segments into one zip. Finished segments are kept, so starting the car only costs the one in progress."""
  work = root / WORK
  for segment in segments:
    if not (work / segment.name).is_dir():
      unfinished = work / "unfinished"
      shutil.rmtree(unfinished, ignore_errors=True)
      problems = export_segment(segment, unfinished)
      (unfinished / "problems.json").write_text(json.dumps(problems))
      unfinished.rename(work / segment.name)
      for problem in problems:
        cloudlog.warning(f"V-ASM export: {problem}")
    on_segment()

  route = segments[0].name.rpartition("--")[0]
  first, last = (s.name.rpartition("--")[2] for s in (segments[0], segments[-1]))
  target = root / f"{route}--{first}-{last}.zip"
  by_segment = {s: json.loads((work / s.name / "problems.json").read_text()) for s in segments}
  problems = [x for found in by_segment.values() for x in found]
  partial = target.with_suffix(".partial")
  with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as archive:
    archive.writestr("recording.json", json.dumps({"version": 1, "route": route, "segments": [s.name for s in segments],
                                                   "windows": [f"{c}_{s}" for c, s in WINDOWS], "problems": problems}, indent=2))
    for segment in segments:
      for file in sorted((work / segment.name).iterdir()):
        if file.name != "problems.json":
          archive.write(file, f"{segment.name.rpartition('--')[2]}/{file.name}")
  _on_disk(partial)
  with zipfile.ZipFile(partial) as archive:
    if (damaged := archive.testzip()) is not None:
      raise OSError(f"{damaged} is damaged in {partial.name}")
  partial.replace(target)
  _on_disk(root)
  for segment in segments:
    if segment.is_dir():
      setxattr(str(segment), EXPORTED_ATTR, b"1")
      if not by_segment[segment]:
        delete_original(segment)
    shutil.rmtree(work / segment.name, ignore_errors=True)
  return target


def prune(root: Path, limit: int = MAX_EXPORTS_BYTES) -> None:
  """Drop the oldest exports over the limit, always keeping the newest."""
  exports = sorted(root.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
  total = 0
  for i, path in enumerate(exports):
    total += path.stat().st_size
    if i and total > limit:
      path.unlink()


def export_all(log_root: Path, root: Path, failures: Counter, on_progress: Callable[[str], None] = lambda text: None) -> None:
  """Export everything that is waiting, newest drive first."""
  waiting = [part for segments in recorded_segments(log_root).values() for part in parts(segments) if failures[part[0].name] < MAX_FAILURES]
  total, done = sum(map(len, waiting)), 0

  def advance():
    nonlocal done
    done += 1
    on_progress(f"{done} / {total}")

  if waiting:
    on_progress(f"0 / {total}")
  for part in waiting:
    before = done
    try:
      cloudlog.info(f"V-ASM export: {export_part(part, root, advance)}")
    except Exception:  # Disk full, or a segment deleted meanwhile. One bad recording must not stop the others.
      cloudlog.exception(f"V-ASM export failed for {part[0].name}")
      failures[part[0].name] += 1
      done = before + len(part)
    prune(root)
  if waiting:
    on_progress("")


def main() -> None:
  os.nice(19)
  root = exports_root()
  (root / WORK).mkdir(parents=True, exist_ok=True)
  for leftover in root.glob("*.partial"):
    leftover.unlink()
  for leftover in root.glob(".0*"):  # Half-made whole-drive exports, from before exports came in parts.
    shutil.rmtree(leftover, ignore_errors=True)
  params = Params()
  failures: Counter = Counter()
  bump_snapshot = None
  try:
    params.remove(PROGRESS_KEY)
    while True:
      try:
        bump_snapshot = export_events(root, params.get("CurrentRoute"), bump_snapshot)
      except OSError:
        cloudlog.exception("Speed bump ZIP export failed")
      export_all(Path(Paths.log_root()), root, failures, lambda text: params.put(PROGRESS_KEY, text))
      time.sleep(IDLE_SECONDS)
  finally:
    params.remove(PROGRESS_KEY)


if __name__ == "__main__":
  main()
