"""The car tracker's detector on the DSP: camera frames in, vehicle boxes for the four side windows out.

The network and its preparation come from openpilot/tools/vasm_detector (export_dsp.py says what was changed for SNPE).
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from openpilot.starpilot.spot_monitor.dsp import ASSETS, DSPWorker, verify_runtime
from openpilot.starpilot.spot_monitor.inference import _area_table, _native_prepare
from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE, WINDOWS, windows_for
from openpilot.starpilot.vision_cpu import LITTLE_CORES

WINDOW_ORDER = tuple(WINDOWS)  # The batch: (camera, camera side) in this order.
STRIDES = (8, 16, 32, 64)
BINS = 8  # Each box edge is a distribution over 0..7 strides.
MEAN = np.array((103.53, 116.28, 123.675), np.float32)  # BGR, as in training.
STD = np.array((57.375, 57.12, 58.395), np.float32)
MIN_SCORE, OVERLAP = 0.2, 0.6
MANIFEST = "tracker.json"
MODEL_PATH = ASSETS / "tracker.dlc"
MODEL_SHA256 = json.loads((ASSETS / MANIFEST).read_text())["files"]["tracker.dlc"]

CELLS = [(INPUT_SIZE[1] // s, INPUT_SIZE[0] // s) for s in STRIDES]
BATCH_SHAPE = (len(WINDOW_ORDER), INPUT_SIZE[1], INPUT_SIZE[0], 3)
OUTPUT_SHAPES = [(len(WINDOW_ORDER), h, w, channels) for h, w in CELLS for channels in (1, 4 * BINS)]
OUTPUT_SIZES = [int(np.prod(shape)) for shape in OUTPUT_SHAPES]
GRID = np.concatenate([np.stack(np.broadcast_arrays(np.arange(w)[None] * s, np.arange(h)[:, None] * s, s), -1).reshape(-1, 3)
                       for s, (h, w) in zip(STRIDES, CELLS, strict=True)]).astype(np.float32)


class TrackerWorker(DSPWorker):
  RUNNER = "tracker_runner"
  OUTPUTS = tuple(f"{kind}_{stride}" for stride in STRIDES for kind in ("score", "edges"))
  HANDSHAKE = f"{int(np.prod(BATCH_SHAPE))} {' '.join(map(str, OUTPUT_SIZES))} u8\n".encode()
  TABLE = ((np.arange(256, dtype=np.float32)[:, None] - MEAN) / STD).reshape(1, 256, 3)
  START_SECONDS = 20.0

  @staticmethod
  def _verify(directory: Path) -> None:
    verify_runtime(directory)
    verify_runtime(directory, MANIFEST)

  def infer(self, batch: np.ndarray) -> list[np.ndarray]:
    """Each output (windows, rows, columns, channels) for a uint8 BGR batch."""
    if batch.shape != BATCH_SHAPE or batch.dtype != np.uint8:
      raise ValueError("Invalid tracker NHWC input")
    deadline = time.monotonic() + 0.5
    self._write(memoryview(np.ascontiguousarray(batch)).cast("B"), deadline)
    values = np.frombuffer(self._read(sum(OUTPUT_SIZES) * 4, deadline), dtype="<f4")
    if not np.isfinite(values).all():
      raise ValueError("Nonfinite tracker output")
    parts = np.split(values, np.cumsum(OUTPUT_SIZES)[:-1])
    return [part.reshape(shape) for part, shape in zip(parts, OUTPUT_SHAPES, strict=True)]


@lru_cache(maxsize=8)
def _shrink_tables(width: int, height: int):
  """vasm_prepare's tables (see vasm_prep.cc) for a whole width x height window shrunk to the detector's input."""
  columns = _area_table(width, INPUT_SIZE[0])
  terms = max(map(len, columns))
  xsrc, xw = np.zeros((terms, INPUT_SIZE[0]), np.int32), np.zeros((terms, INPUT_SIZE[0]), np.float32)
  for d, entries in enumerate(columns):
    for t, (source, weight) in enumerate(entries):
      xsrc[t, d], xw[t, d] = source, weight
  rows = [(source, d, weight) for d, entries in enumerate(_area_table(height, INPUT_SIZE[1])) for source, weight in entries]
  ysrc, ydst = (np.array([row[i] for row in rows], np.int32) for i in (0, 1))
  return xsrc, xw, terms, ysrc, ydst, np.array([row[2] for row in rows], np.float32), np.full((height, width), 255, np.uint8)


def prepare_window(nv12: np.ndarray, out: np.ndarray) -> None:
  """A window's packed NV12 crop (Y rows over UV rows), shrunk into `out` as BGR."""
  height, width = nv12.shape[0] * 2 // 3, nv12.shape[1]
  native = _native_prepare()
  if native is None:
    raise RuntimeError("the native image preparation is unavailable")
  xsrc, xw, terms, ysrc, ydst, yw, mask = _shrink_tables(width, height)
  rgb = np.empty((INPUT_SIZE[1], INPUT_SIZE[0], 3), np.uint8)
  if native(nv12.ctypes.data, width, height, 0, 0, height, width, mask.ctypes.data, xsrc.ctypes.data, xw.ctypes.data, terms,
            INPUT_SIZE[0], ysrc.ctypes.data, ydst.ctypes.data, yw.ctypes.data, len(ysrc), INPUT_SIZE[1], rgb.ctypes.data,
            rgb.strides[0], 0, 0):
    raise RuntimeError("image preparation failed")
  out[:] = rgb[..., ::-1]


def crop_window(y: np.ndarray, uv: np.ndarray, camera: str, side: str) -> np.ndarray:
  """A copy of one side window from a frame's planes, so the camera buffer can be released before the DSP runs."""
  x0, y0, x1, y1 = windows_for((y.shape[1], y.shape[0]))[camera, side]
  return np.vstack((y[y0:y1, x0:x1], uv[y0 // 2:y1 // 2, x0:x1]))


def decode(outputs: list[np.ndarray], window: int) -> np.ndarray:
  """Vehicles in one window: x0, y0, x1, y1, score rows in INPUT_SIZE pixels, best first."""
  scores = np.concatenate([part[window].reshape(-1) for part in outputs[::2]])
  keep = np.flatnonzero(scores > np.log(MIN_SCORE / (1 - MIN_SCORE)))  # Before the sigmoid.
  if not len(keep):
    return np.zeros((0, 5))
  edges = np.concatenate([part[window].reshape(-1, 4 * BINS) for part in outputs[1::2]])[keep].reshape(-1, 4, BINS)
  edges = np.exp(edges - edges.max(-1, keepdims=True))
  cells = GRID[keep]
  reach = (edges / edges.sum(-1, keepdims=True)) @ np.arange(BINS, dtype=np.float32) * cells[:, 2:]
  boxes = np.concatenate((cells[:, :2] - reach[:, :2], cells[:, :2] + reach[:, 2:]), 1)
  boxes = np.clip(boxes, 0, (*INPUT_SIZE, *INPUT_SIZE))
  scores = 1 / (1 + np.exp(-scores[keep]))
  order, result = np.argsort(-scores, kind="stable"), []
  area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
  while len(order):
    best, rest = order[0], order[1:]
    result.append(best)
    shared = np.clip(np.minimum(boxes[best, 2:], boxes[rest, 2:]) - np.maximum(boxes[best, :2], boxes[rest, :2]), 0, None).prod(1)
    order = rest[shared <= OVERLAP * (area[best] + area[rest] - shared)]
  return np.column_stack((boxes[result], scores[result]))


class TrackerInference:
  def __init__(self, worker_factory=TrackerWorker, model_path: Path = MODEL_PATH):
    raw = model_path.read_bytes()  # The worker checks the file against the manifest.
    self.worker = worker_factory(raw)
    self.batch = np.empty(BATCH_SHAPE, np.uint8)
    self.threads = ThreadPoolExecutor(len(LITTLE_CORES))  # The preparation runs outside Python's lock. Threads keep our cores and niceness.
    self.milliseconds: dict[str, float] = {}  # Of the last call, by part.

  def __call__(self, crops: dict[tuple[str, str], np.ndarray]) -> dict[tuple[str, str], np.ndarray]:
    times = [time.monotonic()]
    # The larger pictures first, so that the cores finish at about the same time.
    order = sorted(range(len(WINDOW_ORDER)), key=lambda i: -crops[WINDOW_ORDER[i]].size)
    list(self.threads.map(lambda i: prepare_window(crops[WINDOW_ORDER[i]], self.batch[i]), order))
    times.append(time.monotonic())
    outputs = self.worker.infer(self.batch)
    times.append(time.monotonic())
    boxes = {key: decode(outputs, i) for i, key in enumerate(WINDOW_ORDER)}
    times.append(time.monotonic())
    self.milliseconds = {part: 1000 * (b - a) for part, a, b in zip(("pictures", "dsp", "boxes"), times, times[1:], strict=False)}
    return boxes

  def close(self) -> None:
    self.threads.shutdown()
    self.worker.close()
