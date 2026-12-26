"""NanoDet-Plus ONNX inference for one side window, returning vehicle boxes."""

import cv2
import numpy as np
import onnxruntime

from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE

MEAN = np.array((103.53, 116.28, 123.675), np.float32)  # BGR, NanoDet's own training normalization.
STD = np.array((57.375, 57.12, 58.395), np.float32)
STRIDES = (8, 16, 32, 64)
BINS = 8  # Box edges are distributions over 0..7 strides.
COCO_VEHICLES = (2, 5, 7)  # car, bus, truck


def decode(output: np.ndarray, classes: tuple[int, ...], size: tuple[int, int], threshold: float, overlap: float = 0.6):
  """(boxes xyxy, scores), best first, from raw (cells, classes + 32) output. Listed classes merge into one vehicle class."""
  w, h = size
  cells = []
  for stride in STRIDES:
    ys, xs = np.mgrid[:-(-h // stride), :-(-w // stride)]
    cells.append(np.stack((xs * stride, ys * stride, np.full_like(xs, stride)), -1).reshape(-1, 3))
  grid = np.concatenate(cells).astype(np.float32)
  if len(grid) != len(output):
    raise ValueError(f"Expected {len(grid)} cells for {w}x{h}, got {len(output)}")
  scores = output[:, list(classes)].max(1)
  keep = scores > threshold
  bins = output[keep, -4 * BINS:].reshape(-1, 4, BINS)
  bins = np.exp(bins - bins.max(-1, keepdims=True))
  reach = (bins / bins.sum(-1, keepdims=True)) @ np.arange(BINS, dtype=np.float32) * grid[keep, 2:]
  boxes = np.clip(np.concatenate((grid[keep, :2] - reach[:, :2], grid[keep, :2] + reach[:, 2:]), 1), 0, (w, h, w, h))
  scores = scores[keep]
  if not len(scores):
    return np.zeros((0, 4), np.float32), scores
  xywh = np.concatenate((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]), 1)
  order = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), threshold, overlap), int).ravel()
  return boxes[order], scores[order]


class Detector:
  """`classes` are the output columns that count as vehicles: COCO_VEHICLES for the stock model, (0,) for ours."""
  def __init__(self, path: str, classes: tuple[int, ...], threads: int = 0):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    self.session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    self.input, self.classes = self.session.get_inputs()[0], classes
    self.size = (self.input.shape[3], self.input.shape[2])

  def __call__(self, image: np.ndarray, threshold: float = 0.05):
    """Boxes in the pixels of an INPUT_SIZE BGR window. A model with another input size sees a resized copy."""
    if image.shape[:2] != INPUT_SIZE[::-1]:
      raise ValueError(f"Expected a {INPUT_SIZE[0]}x{INPUT_SIZE[1]} window")
    resized = image if self.size == INPUT_SIZE else cv2.resize(image, self.size)
    tensor = ((resized.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
    boxes, scores = decode(self.session.run(None, {self.input.name: tensor})[0][0], self.classes, self.size, threshold)
    return boxes * np.tile(np.divide(INPUT_SIZE, self.size), 2), scores
