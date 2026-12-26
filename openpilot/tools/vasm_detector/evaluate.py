"""Score a detector on held-out side windows.

Two views of the same result: box AP at IoU 0.5, and what a blind-spot warning needs, "is a vehicle in this window?",
as the share of occupied windows caught when the threshold allows a false alarm in 5% of the empty ones.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from openpilot.tools.vasm_detector.detector import COCO_VEHICLES, Detector

NEAR_HEIGHT = 40  # Input pixels (of 256): roughly a vehicle in an adjacent lane, not distant traffic.
FALSE_ALARM = 0.05


def overlaps(box, others, over_own_area: bool = False) -> np.ndarray:
  others = np.asarray(others, float).reshape(-1, 4)
  wh = np.clip(np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2]), 0, None)
  inter, area = wh.prod(1), np.prod(np.subtract(box[2:], box[:2]))
  return inter / (area if over_own_area else area + (others[:, 2:] - others[:, :2]).prod(1) - inter)


def match(boxes, truth, ignore) -> list[bool | None]:
  """True, False or None (landed on an ignored object) for each box, best first. Each vehicle can be found once."""
  used, result = set(), []
  for box in boxes:
    iou = overlaps(box, truth)
    best = max((i for i in range(len(iou)) if i not in used), key=lambda i: iou[i], default=None)
    if best is not None and iou[best] >= 0.5:
      used.add(best)
      result.append(True)
    else:
      result.append(None if len(ignore) and overlaps(box, ignore, over_own_area=True).max() >= 0.5 else False)
  return result


def average_precision(scores, hits, total: int) -> float:
  if not total or not len(scores):
    return 0.0
  hits = np.asarray(hits)[np.argsort(-np.asarray(scores), kind="stable")]
  recall, precision = np.cumsum(hits) / total, np.cumsum(hits) / np.arange(1, len(hits) + 1)
  precision = np.maximum.accumulate(precision[::-1])[::-1]
  return float(np.sum(np.diff(recall, prepend=0) * precision))


def score(records: list[dict], predictions: list[tuple[np.ndarray, np.ndarray]]) -> dict:
  scores, hits, total, occupied, empty = [], [], 0, [], []
  for r, (boxes, conf) in zip(records, predictions, strict=True):
    found = match(boxes, r["boxes"], r["ignore"])
    scores += [float(c) for c, f in zip(conf, found, strict=True) if f is not None]
    hits += [f for f in found if f is not None]
    total += len(r["boxes"])
    # Only boxes of near size can raise the alarm; windows holding just distant or unnamed vehicles are not scored.
    near = [float(c) for b, c in zip(boxes, conf, strict=True) if b[3] - b[1] >= NEAR_HEIGHT]
    if any(b[3] - b[1] >= NEAR_HEIGHT for b in r["boxes"]):
      occupied.append(max(near, default=0.0))
    elif not r["boxes"] and not r["ignore"]:
      empty.append(max(near, default=0.0))
  threshold = float(np.quantile(empty, 1 - FALSE_ALARM, method="higher")) if empty else 0.0
  return {"windows": len(records), "vehicles": total, "ap50": average_precision(scores, hits, total),
          "occupied": len(occupied), "empty": len(empty), "threshold": threshold,
          "caught": float(np.mean(np.asarray(occupied) > threshold)) if occupied else 0.0}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("data", type=Path)
  parser.add_argument("model")
  parser.add_argument("--stock", action="store_true", help="the model is the published 80-class COCO one")
  parser.add_argument("--labels", default="split.json")
  parser.add_argument("--split", default="test")
  args = parser.parse_args()
  detector = Detector(args.model, COCO_VEHICLES if args.stock else (0,))
  records = [r for r in json.loads((args.data / args.labels).read_text()) if args.split == "all" or r["split"] == args.split]
  predictions = [detector(cv2.imread(str(args.data / "images" / r["file"]))) for r in records]
  for camera in ("cabin", "wide"):
    rows = [(r, p) for r, p in zip(records, predictions, strict=True) if r["camera"] == camera]
    print(camera, json.dumps({k: round(v, 3) for k, v in score([r for r, _ in rows], [p for _, p in rows]).items()}))


if __name__ == "__main__":
  main()
