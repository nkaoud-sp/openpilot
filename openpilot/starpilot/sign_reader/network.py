"""Finds and reads speed limit signs in the front wide camera, on the processor alone (small_net.cc).

Only a strip straight ahead is searched: there signs are large enough to read, and not yet at the edge of the picture.
Trained on drawn signs in Western and Arabic numerals (openpilot/tools/sign_reader).
"""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from openpilot.starpilot.spot_monitor.inference import _area_table, _native_prepare

LIBRARY = Path(__file__).with_name("libsmall_net.so")  # small_net.cc for the device; the README says how to build it.
WEIGHTS = Path(__file__).with_name("signs.bin")

LIMITS = (20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140)  # km/h
FRAME_SIZE, SCALED_FRAME_SIZE = (1928, 1208), (1344, 760)  # The two sensors; the second has 3/4 of the pixels per degree.
STRIP = (484, 434, 1444, 650)  # x0, y0, x1, y1 at FRAME_SIZE.
STRIP_SIZE = (640, 144)
STRIP_FOCAL = 567.0 * STRIP_SIZE[0] / (STRIP[2] - STRIP[0])  # Pixels in the strip, the same for both sensors.
CELL = 8  # Pixels between the places the finder scores.
SIZE_UNIT = 24.0  # Sign height at which the finder's second output is 0.
READ_SIZE, READ_SIGN = 40, 29.0  # The reader's picture, and how tall a sign is in it.
FOUND = 0.12  # Low: the reader turns down what is no sign.
MOST_SIGNS = 6  # Read per look, best first.
NO_SIGN = 0.95  # The reader's first answer is "no speed limit sign"; when this sure, it is not asked again.
DARK, DARK_POWER = 70.0, 0.5  # Below this mean brightness the picture is lifted, as in training.


@dataclass(frozen=True)
class Sighting:
  limit: int  # km/h
  sure: float  # Of the number, 0 to 1.
  x: float  # In the strip.
  y: float
  size: float


def straight_ahead(pitch: float, yaw: float) -> tuple[float, float]:
  """Where in the strip things far ahead at the height of the camera are, for its calibrated angles in rad."""
  scale = STRIP_SIZE[0] / (STRIP[2] - STRIP[0])
  return ((FRAME_SIZE[0] / 2 - STRIP[0]) * scale + STRIP_FOCAL * float(np.tan(yaw)),
          (FRAME_SIZE[1] / 2 - STRIP[1]) * scale - STRIP_FOCAL * float(np.tan(pitch)))


def strip_for(width: int, height: int) -> tuple[int, int, int, int]:
  if (width, height) == FRAME_SIZE:
    return STRIP
  if (width, height) == SCALED_FRAME_SIZE:
    x0, y0, x1, y1 = STRIP
    moved = [(v - c / 2) * 0.75 + n / 2 for v, c, n in zip((x0, y0, x1, y1), FRAME_SIZE * 2, SCALED_FRAME_SIZE * 2, strict=True)]
    return tuple(2 * round(v / 2) for v in moved)
  raise ValueError(f"unknown camera size {width}x{height}")


def crop_strip(y: np.ndarray, uv: np.ndarray) -> np.ndarray:
  """A copy of the strip, Y rows over UV rows, so that the camera's buffer can be given back."""
  x0, y0, x1, y1 = strip_for(y.shape[1], y.shape[0])
  return np.vstack((y[y0:y1, x0:x1], uv[y0 // 2:y1 // 2, x0:x1]))


@lru_cache(maxsize=2)
def _tables(width: int, height: int):
  """vasm_prepare's tables (spot_monitor/vasm_prep.cc) for shrinking the strip."""
  columns = _area_table(width, STRIP_SIZE[0])
  terms = max(map(len, columns))
  xsrc, xw = np.zeros((terms, STRIP_SIZE[0]), np.int32), np.zeros((terms, STRIP_SIZE[0]), np.float32)
  for d, entries in enumerate(columns):
    for t, (source, weight) in enumerate(entries):
      xsrc[t, d], xw[t, d] = source, weight
  rows = [(source, d, weight) for d, entries in enumerate(_area_table(height, STRIP_SIZE[1])) for source, weight in entries]
  ysrc, ydst = (np.array([row[i] for row in rows], np.int32) for i in (0, 1))
  return xsrc, xw, terms, ysrc, ydst, np.array([row[2] for row in rows], np.float32), np.full((height, width), 255, np.uint8)


def prepare_strip(nv12: np.ndarray) -> np.ndarray:
  """The strip as a BGR picture of STRIP_SIZE."""
  height, width = nv12.shape[0] * 2 // 3, nv12.shape[1]
  native = _native_prepare()
  if native is None:
    raise RuntimeError("the native image preparation is unavailable")
  xsrc, xw, terms, ysrc, ydst, yw, mask = _tables(width, height)
  rgb = np.empty((STRIP_SIZE[1], STRIP_SIZE[0], 3), np.uint8)
  if native(nv12.ctypes.data, width, height, 0, 0, height, width, mask.ctypes.data, xsrc.ctypes.data, xw.ctypes.data, terms,
            STRIP_SIZE[0], ysrc.ctypes.data, ydst.ctypes.data, yw.ctypes.data, len(ysrc), STRIP_SIZE[1], rgb.ctypes.data,
            rgb.strides[0], 0, 0):
    raise RuntimeError("image preparation failed")
  return rgb[..., ::-1]


def lift(picture: np.ndarray) -> np.ndarray:
  """At night, brighten the picture the way the training pictures were."""
  if picture.mean() >= DARK:
    return picture
  return (255 * (np.arange(256) / 255) ** DARK_POWER).astype(np.uint8)[picture]


def cut(picture: np.ndarray, x: float, y: float, half: float) -> np.ndarray:
  """READ_SIZE square of the picture around x, y; smooth when enlarging, averaged when shrinking. Edges are repeated."""
  finer = max(1, int(np.ceil(2 * half / READ_SIZE)))
  steps = (np.arange(READ_SIZE * finer) + 0.5) / (READ_SIZE * finer) * 2 * half - half - 0.5
  parts = []
  for middle, size in ((y, picture.shape[0]), (x, picture.shape[1])):
    at = np.clip(middle + steps, 0, size - 1)
    low = np.minimum(at.astype(int), size - 2)
    parts.append((low, at - low))
  (rows, down), (columns, right) = parts
  down, right = down[:, None, None], right[None, :, None]
  near = picture.astype(np.float32)
  top = near[rows][:, columns] * (1 - right) + near[rows][:, columns + 1] * right
  bottom = near[rows + 1][:, columns] * (1 - right) + near[rows + 1][:, columns + 1] * right
  out = top * (1 - down) + bottom * down
  return out.reshape(READ_SIZE, finer, READ_SIZE, finer, 3).mean((1, 3)).round().astype(np.uint8)


class SmallNet:
  def __init__(self, layers: np.ndarray, weights: np.ndarray, library: Path = LIBRARY):
    lib = ctypes.CDLL(str(library))
    if lib.small_net_abi() != 1:
      raise RuntimeError("another version of small_net")
    pointer, number = ctypes.c_void_p, ctypes.c_int
    self._run = lib.small_net_run
    self._run.argtypes = [pointer, number, pointer, ctypes.c_int64, pointer, number, number, pointer, number]
    self.layers, self.weights = np.ascontiguousarray(layers, np.int32), np.ascontiguousarray(weights, np.float32)
    self.out = np.empty(8192, np.float32)

  def __call__(self, picture: np.ndarray) -> np.ndarray:
    picture = np.ascontiguousarray(picture, np.uint8)
    count = self._run(self.layers.ctypes.data, len(self.layers), self.weights.ctypes.data, len(self.weights), picture.ctypes.data,
                      picture.shape[0], picture.shape[1], self.out.ctypes.data, len(self.out))
    if count < 0:
      raise RuntimeError(f"small_net failed ({count})")
    return self.out[:count].copy()


def load_weights(path: Path = WEIGHTS) -> list[tuple[np.ndarray, np.ndarray]]:
  """(layers, weights) of each network: int32 layer count and weight count, then both."""
  raw, at, networks = path.read_bytes(), 0, []
  while at < len(raw):
    layers, weights = np.frombuffer(raw, "<i4", 2, at)
    networks.append((np.frombuffer(raw, "<i4", layers * 6, at + 8).reshape(-1, 6), np.frombuffer(raw, "<f4", weights, at + 8 + layers * 24)))
    at += 8 + int(layers) * 24 + int(weights) * 4
  return networks


class SignNetworks:
  def __init__(self, library: Path = LIBRARY, weights: Path = WEIGHTS):
    self.finder, self.reader = (SmallNet(*network, library) for network in load_weights(weights))

  def find(self, picture: np.ndarray) -> list[tuple[float, float, float, float]]:
    """(score, x, y, height) of likely signs, best first."""
    score, size = np.moveaxis(self.finder(picture).reshape(STRIP_SIZE[1] // CELL, STRIP_SIZE[0] // CELL, 2), -1, 0)
    found = []
    rows, columns = np.nonzero(score > np.log(FOUND / (1 - FOUND)))  # Before the sigmoid.
    for i in np.argsort(-score[rows, columns]):
      r, c = rows[i], columns[i]
      height = SIZE_UNIT * float(np.exp(np.clip(size[r, c], -1.5, 1.5)))
      # Between the cells around it, weighted by their score.
      near = np.s_[max(r - 1, 0):min(r + 2, score.shape[0]), max(c - 1, 0):min(c + 2, score.shape[1])]
      weight = 1 / (1 + np.exp(-score[near]))
      y, x = (float((grid * weight).sum() / weight.sum()) * CELL + CELL / 2 for grid in np.mgrid[near])
      if all(np.hypot(x - a, y - b) > 0.6 * max(height, h) for _, a, b, h in found):
        found.append((float(1 / (1 + np.exp(-score[r, c]))), x, y, height))
      if len(found) == MOST_SIGNS:
        break
    return found

  def __call__(self, picture: np.ndarray) -> list[Sighting]:
    sightings = []
    for _, x, y, height in self.find(picture):
      chances = []
      for zoom in (1.0, 0.85, 1.2):  # The finder's height is rough.
        values = self.reader(cut(picture, x, y, height * zoom * READ_SIZE / READ_SIGN / 2))
        values = np.exp(values - values.max())
        chances.append(values / values.sum())
        if chances[0][0] > NO_SIGN:
          break
      values = max(chances, key=lambda chance: chance[1:].max())[1:]
      sightings.append(Sighting(LIMITS[int(values.argmax())], float(values.max()), x, y, height))
    return sightings
