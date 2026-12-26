"""Build a car-detection dataset for the side windows from a comma10k checkout.

comma10k masks put vehicles, people and animals in one "movable" class and do not separate touching objects.
The human mask stays the authority on where something is; the teacher only says what it is and splits it:
  - a teacher vehicle box counts only when the mask agrees with it;
  - mask blobs the teacher calls people or two-wheelers become background;
  - a large, wide blob nobody can name is a vehicle: these are close cars and trailers cut off by the window;
  - other blobs nobody can name are marked "ignore": excluded from training and scoring, and counted in the summary.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE, WINDOWS, crop
from openpilot.tools.vasm_detector.teacher import PERSON, TWO_WHEELERS, VEHICLES, Teacher

OTHER_AGREES = 0.3  # The same for people and two-wheelers, which fill less of their box.
MOVABLE, MY_CAR = (102, 255, 0), (255, 0, 204)  # BGR
MIN_SIDE = 8  # Smallest box side worth learning, in detector-input pixels.
UNNAMED_VEHICLE = (48, 40)  # Smallest width and height at which an unnamed blob is taken for a close vehicle.
MASK_AGREES = 0.5  # Share of a teacher box the mask must fill; curved, cut-off cars do not fill their box.


def iou(a, b) -> float:
  w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
  inter = max(0, w) * max(0, h)
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def tight(mask, box) -> list[int] | None:
  """The box around the masked pixels inside `box`."""
  x0, y0, x1, y1 = (int(round(v)) for v in box)
  ys, xs = np.nonzero(mask[y0:y1, x0:x1])
  return [int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + x0 + 1, int(ys.max()) + y0 + 1] if len(xs) else None


def filled(mask, box) -> float:
  """Share of `box` the mask covers."""
  x0, y0, x1, y1 = (int(round(v)) for v in box)
  return float(mask[y0:y1, x0:x1].mean()) if x1 > x0 and y1 > y0 else 0.0


def label(image, mask, teacher) -> tuple[list, list]:
  """(vehicle boxes, ignore boxes) in detector-input pixels, for one input-sized mask and its full-size crop."""
  sx, sy = image.shape[1] / mask.shape[1], image.shape[0] / mask.shape[0]
  found = [(c, s, b / (sx, sy, sx, sy)) for c, s, b in teacher(image)]
  boxes, remaining = [], mask.copy()
  for _, _, box in sorted((f for f in found if f[0] in VEHICLES), key=lambda f: -f[1]):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    if filled(mask, box) < MASK_AGREES:
      continue
    box = tight(mask, box)
    if any(iou(box, other) > 0.6 for other in boxes):  # Same vehicle named both car and truck.
      continue
    boxes.append(box)
    remaining[y0:y1, x0:x1] = 0
  ignore = []
  # Our own driver and passengers are "person" to the teacher but not in the mask; they must not hide a car behind them.
  others = [b for c, _, b in found if (c == PERSON or c in TWO_WHEELERS) and filled(mask, b) >= OTHER_AGREES]
  count, components, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(remaining, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
  for i in range(1, count):
    x, y, w, h, area = (int(v) for v in stats[i])
    covered = np.zeros_like(mask)
    for b in others:
      x0, y0, x1, y1 = (int(round(v)) for v in b)
      covered[y0:y1, x0:x1] = 1
    if covered[components == i].mean() >= 0.5 or area < 30:
      continue
    if w >= UNNAMED_VEHICLE[0] and h >= UNNAMED_VEHICLE[1] and w >= h * 0.8:
      boxes.append([x, y, x + w, y + h])
    else:
      ignore.append([x, y, x + w, y + h])
  def big(b):
    return b[2] - b[0] >= MIN_SIDE and b[3] - b[1] >= MIN_SIDE
  return [b for b in boxes if big(b)], ignore + [b for b in boxes if not big(b)]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("comma10k", type=Path)
  parser.add_argument("teacher", help="YOLOX ONNX file")
  parser.add_argument("output", type=Path)
  args = parser.parse_args()
  (args.output / "images").mkdir(parents=True, exist_ok=True)
  teacher, records, totals = Teacher(args.teacher), [], Counter()
  sources = [("cabin", p, args.comma10k / "imgsd" / p.name) for p in sorted((args.comma10k / "masksd").glob("*.png"))]
  sources += [("wide", p, args.comma10k / "imgs2" / p.name) for p in sorted((args.comma10k / "masks2").glob("*_e_*.png"))]
  for camera, mask_path, image_path in sources:
    colours = cv2.imread(str(mask_path))
    if (colours == MY_CAR).all(2).mean() < 0.01:  # Unlabelled placeholder: every real mask shows our own car.
      totals["unlabelled"] += 1
      continue
    image = cv2.imread(str(image_path))
    if image is None:
      raise FileNotFoundError(image_path)
    movable = (colours == MOVABLE).all(2).astype(np.uint8)
    for side in (s for c, s in WINDOWS if c == camera):
      view = crop(image, camera, side)
      mask = (cv2.resize(crop(movable, camera, side).astype(np.float32), INPUT_SIZE, interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)
      boxes, ignore = label(view, mask, teacher) if mask.any() else ([], [])
      name = f"{camera}_{side}_{image_path.stem}.png"
      cv2.imwrite(str(args.output / "images" / name), cv2.resize(view, INPUT_SIZE, interpolation=cv2.INTER_AREA))
      records.append({"file": name, "camera": camera, "side": side, "source": image_path.name, "boxes": boxes, "ignore": ignore})
      totals.update({f"{camera} crops": 1, f"{camera} crops with vehicles": bool(boxes), f"{camera} vehicles": len(boxes),
                     f"{camera} ignored": len(ignore)})
  (args.output / "labels.json").write_text(json.dumps(records))
  print(json.dumps(totals, indent=2))


if __name__ == "__main__":
  main()
