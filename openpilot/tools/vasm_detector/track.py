"""Run the detector and side tracker over a "Record for V-ASM" zip: python -m ...track RECORDING.zip [MORE.zip ...] detector.onnx OUT.mp4

Prints every car that was in a blind spot or passed from one camera to the other, and draws them over the video next to a
view from above. The driver is cropped out, but the video still shows other people's cars.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

import cv2
import ffmpeg
import numpy as np

from openpilot.starpilot.spot_monitor.side_tracker import CAMERA_SIDES, LENGTH, NEXT_LANE, VIEWS, WIDTH, SideTracker, from_box
from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE
from openpilot.tools.vasm_detector.detector import Detector

SHOWN = {"wide": slice(0, 640), "cabin": slice(210, 640)}  # Columns without the driver, for a left-hand-drive car's left side.
PANEL, MAP_WIDTH = (480, 384), 300


def read_video(path: Path):
  video = cv2.VideoCapture(str(path))
  while True:
    ok, frame = video.read()
    if not ok:
      return
    yield frame


def detect(path: Path, model: str) -> list[np.ndarray]:
  detector = Detector(model, (0,), threads=1)
  result = []
  for frame in read_video(path):
    boxes, scores = detector(cv2.resize(frame, INPUT_SIZE, interpolation=cv2.INTER_AREA), 0.2)
    result.append(np.column_stack((boxes, scores)))
  return result


def ego_speeds(log: dict, count: int) -> np.ndarray:
  """Our speed at each wide frame. The log's clock and the camera's differ by a constant; the segment starts line them up."""
  car = log["car"]
  if not car:
    return np.zeros(count)
  t = np.array([c["t"] for c in car], float)
  return np.interp(np.linspace(t[0], t[-1], count), t, [c["v"] for c in car])


def draw_map(tracks: dict, now: float, ego: float) -> np.ndarray:
  image = np.full((PANEL[1] * 2, MAP_WIDTH, 3), 30, np.uint8)
  scale = 14  # Pixels per metre.
  center = MAP_WIDTH // 2, PANEL[1]

  def box(x0, x1, s, color, thickness):
    top, bottom = center[1] - (s + LENGTH / 2) * scale, center[1] - (s - LENGTH / 2) * scale
    cv2.rectangle(image, (int(center[0] + x0 * scale), int(top)), (int(center[0] + x1 * scale), int(bottom)), color, thickness)

  box(-WIDTH / 2, WIDTH / 2, -1.2, (200, 200, 200), -1)  # Us: the cameras are a little ahead of our middle.
  for side, found in tracks.items():
    sign = -1 if side == "left" else 1
    for track in found:
      x = sorted((sign * track.state[2], sign * (track.state[2] + WIDTH)))
      color = (60, 60, 255) if track.blind_spot else (90, 200, 90)
      box(*x, track.state[0], color, -1 if track.last_seen == now else 2)
  cv2.putText(image, f"{now:6.1f} s  {ego * 3.6:.0f} km/h", (8, 24), 0, 0.6, (255, 255, 255), 1)
  cv2.putText(image, "outline = predicted", (8, image.shape[0] - 12), 0, 0.5, (180, 180, 180), 1)
  return image


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("recording", type=Path, nargs="+", help="zips of one drive")
  parser.add_argument("model")
  parser.add_argument("output", type=Path)
  args = parser.parse_args()
  with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    for recording in args.recording:
      with zipfile.ZipFile(recording) as archive:
        archive.extractall(root)
    run(root, args.model, args.output)


def run(root: Path, model: str, output: Path) -> None:
  segments = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: int(p.name))
  names = [(camera, window) for sides in CAMERA_SIDES.values() for camera, window in sides.items()]
  trackers = {side: SideTracker(views) for side, views in VIEWS.items()}
  history: dict = {}
  size = PANEL[0] * 2 + MAP_WIDTH, PANEL[1] * 2
  encoder = subprocess.Popen([os.path.join(ffmpeg.BIN_DIR, "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                              f"{size[0]}x{size[1]}", "-r", "20", "-i", "pipe:0", "-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                              "-crf", "26", str(output)], stdin=subprocess.PIPE)
  for segment in segments:
    paths = {name: segment / f"{name[0]}_{name[1]}.mp4" for name in names}
    if not all(p.is_file() for p in paths.values()):
      print(f"segment {segment.name}: a video is missing, skipped")
      continue
    with ThreadPoolExecutor(4) as pool:
      boxes = dict(zip(names, pool.map(lambda name, paths=paths: detect(paths[name], model), names), strict=True))
    count = min(map(len, boxes.values()))
    speeds = ego_speeds(json.loads(gzip.decompress((segment / "log.json.gz").read_bytes())), count)
    videos = {name: read_video(path) for name, path in paths.items()}
    for i in range(count):
      now = int(segment.name) * 60 + i / 20
      tracks, panels = {}, {}
      for side, cameras in CAMERA_SIDES.items():
        tracks[side] = trackers[side].step(now, {c: [from_box(b, c, side) for b in boxes[c, w][i]] for c, w in cameras.items()}, speeds[i])
        for track in tracks[side]:
          history.setdefault((side, track.id), []).append((now, *track.state, track.blind_spot, set(track.cameras), track.heading(speeds[i])))
        for camera, window in cameras.items():
          frame = next(videos[camera, window])
          for b in boxes[camera, window][i]:
            if b[4] >= 0.4:
              cv2.rectangle(frame, (int(b[0] * 2), int(b[1] * 2)), (int(b[2] * 2), int(b[3] * 2)), (0, 255, 255), 2)
          frame = cv2.resize(frame[:, SHOWN[camera] if side == "left" else slice(None)], PANEL)
          cv2.putText(frame, f"{side}, {'front' if camera == 'wide' else 'driver'} camera", (8, 24), 0, 0.6, (255, 255, 255), 2)
          panels[camera, side] = frame
      left, right = (np.vstack((panels["wide", s], panels["cabin", s])) for s in ("left", "right"))
      encoder.stdin.write(np.hstack((left, draw_map(tracks, now, speeds[i]), right)).tobytes())
  encoder.stdin.close()
  if encoder.wait():
    raise RuntimeError("could not write the video")

  for (side, number), rows in history.items():
    crossed = len(rows[-1][5]) == 2 and min(r[1] for r in rows) < 0 < max(r[1] for r in rows)
    blind = [r[0] for r in rows if r[4]]
    if not crossed and not blind:
      continue
    beside = min(rows, key=lambda r: abs(r[1]))
    lane = "next lane" if beside[3] < NEXT_LANE else "further out"
    print(f"{side:5} #{number:<3} beside at {beside[0]:6.1f} s, {beside[2] * 3.6:+4.0f} km/h relative, {beside[3]:4.1f} m away ({lane}), "
          + f"{beside[6]}, {'both cameras' if crossed else 'one camera'}, in blind spot {len(blind) / 20:.1f} s")


if __name__ == "__main__":
  main()
