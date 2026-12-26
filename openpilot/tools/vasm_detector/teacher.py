"""Large offline detector (YOLOX ONNX, COCO classes) that names and separates the objects inside human-drawn masks."""

import cv2
import numpy as np
import onnxruntime

PERSON = 0
VEHICLES = (2, 5, 7)  # car, bus, truck
TWO_WHEELERS = (1, 3)  # bicycle, motorcycle


class Teacher:
  def __init__(self, path: str, size: int = 640):
    self.session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    self.name, self.size = self.session.get_inputs()[0].name, size
    grids, strides = [], []
    for stride in (8, 16, 32):
      n = size // stride
      ys, xs = np.mgrid[:n, :n]
      grids.append(np.stack((xs, ys), -1).reshape(-1, 2))
      strides.append(np.full((n * n, 1), stride))
    self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

  def __call__(self, image: np.ndarray, threshold: float = 0.25) -> list[tuple[int, float, np.ndarray]]:
    """(class, score, xyxy box) for a BGR image, after class-wise NMS."""
    h, w = image.shape[:2]
    scale = min(self.size / w, self.size / h)
    canvas = np.full((self.size, self.size, 3), 114, np.uint8)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)))
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    out = self.session.run(None, {self.name: canvas.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    centre, wh = (out[:, :2] + self.grid) * self.stride, np.exp(out[:, 2:4]) * self.stride
    boxes = np.concatenate((centre - wh / 2, centre + wh / 2), 1) / scale
    scores = out[:, 4:5] * out[:, 5:]
    found = []
    for cls in (PERSON, *TWO_WHEELERS, *VEHICLES):
      keep = np.flatnonzero(scores[:, cls] > threshold)
      if len(keep):
        b, s = boxes[keep], scores[keep, cls]
        xywh = np.concatenate((b[:, :2], b[:, 2:] - b[:, :2]), 1)
        for i in np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), threshold, 0.6)).ravel():
          found.append((cls, float(s[i]), np.clip(b[i], 0, (w, h, w, h))))
    return found
