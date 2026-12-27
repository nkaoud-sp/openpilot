"""Fine-tune NanoDet-Plus-m on the prepared side windows. Runs on a CPU; writes OUTPUT and its test split.

The test part is never used to pick anything: the last averaged weights are saved, whatever they score.
Wide images are held out by device. Cabin images carry no device id, so they are held out in blocks of neighbouring
image numbers; the same car can still appear in both parts, which flatters the cabin score.
"""

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import onnx
from onnx2torch import convert
import torch
import torch.nn.functional as F

from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE
from openpilot.tools.vasm_detector.detector import BINS, MEAN, STD, STRIDES
from openpilot.tools.vasm_detector.model import adapt, with_weights

CABIN_BLOCK = 25
TEST_EVERY = 4


def assign_split(records: list[dict]) -> None:
  devices = sorted({r["source"].split("_")[2] for r in records if r["camera"] == "wide"})
  counts = {d: sum(r["camera"] == "wide" and r["source"].split("_")[2] == d for r in records) for d in devices}
  target, held, taken = sum(counts.values()) / TEST_EVERY, set(), 0
  for d in np.random.default_rng(0).permutation(devices):
    if taken + counts[d] <= target * 1.05:
      held.add(d)
      taken += counts[d]
  for r in records:
    if r["camera"] == "wide":
      test = r["source"].split("_")[2] in held
    else:
      test = int(Path(r["source"]).stem) // CABIN_BLOCK % TEST_EVERY == TEST_EVERY - 1
    r["split"] = "test" if test else "train"


def augment(image, boxes, ignore, rng):
  """Mirror, zoom, shift and recolour. Boxes mostly pushed out of view become ignored."""
  w, h = INPUT_SIZE
  zoom, flip = rng.uniform(0.75, 1.4), rng.random() < 0.5
  zx, zy = zoom * rng.uniform(0.9, 1.1), zoom * rng.uniform(0.9, 1.1)
  tx, ty = (rng.uniform(min(0, s - s * z), max(0, s - s * z)) for s, z in ((w, zx), (h, zy)))
  matrix = np.array(((-zx, 0, w - tx), (0, zy, ty)) if flip else ((zx, 0, tx), (0, zy, ty)), np.float32)
  image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(16, 16, 16)).astype(np.float32)
  if rng.random() < 0.3:  # The cabin camera's pink cast depends on the light, so colour must not matter.
    image = image.mean(2, keepdims=True).repeat(3, 2)
  image = image * rng.uniform(0.75, 1.25, 3).astype(np.float32) * rng.uniform(0.5, 1.4) + rng.uniform(-15, 15)
  if rng.random() < 0.2:
    k = int(rng.integers(2, 7))
    image = cv2.blur(image, (k, 1))
  def move(b):
    b = np.asarray(b, np.float32).reshape(-1, 4)
    x = b[:, (0, 2)] * matrix[0, 0] + matrix[0, 2]
    y = b[:, (1, 3)] * matrix[1, 1] + matrix[1, 2]
    return np.stack((x.min(1), y[:, 0], x.max(1), y[:, 1]), 1)
  full, extra = move(boxes), move(ignore)
  cut = np.clip(full, 0, (w, h, w, h))
  def area(b):
    return np.clip(b[:, 2:] - b[:, :2], 0, None).prod(1)
  visible = area(cut) >= 0.4 * area(full)
  good = visible & (cut[:, 2:] - cut[:, :2] >= 6).all(1)
  return np.clip(image, 0, 255), cut[good], np.concatenate((cut[~good & (area(cut) > 0)], np.clip(extra, 0, (w, h, w, h))))


def grid() -> torch.Tensor:
  cells = []
  for s in STRIDES:
    y, x = torch.meshgrid(torch.arange(INPUT_SIZE[1] // s), torch.arange(INPUT_SIZE[0] // s), indexing="ij")
    cells.append(torch.stack((x * s, y * s, torch.full_like(x, s)), -1).reshape(-1, 3))
  return torch.cat(cells).float()


def pair_iou(a, b, generalized: bool = False):
  lt, rb = torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])
  inter = (rb - lt).clamp(0).prod(-1)
  union = (a[..., 2:] - a[..., :2]).clamp(0).prod(-1) + (b[..., 2:] - b[..., :2]).clamp(0).prod(-1) - inter
  iou = inter / union.clamp(1e-6)
  if not generalized:
    return iou
  hull = (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).clamp(0).prod(-1).clamp(1e-6)
  return iou - (hull - union) / hull


@torch.no_grad()
def assign(prob, boxes, truth, cells):
  """Vehicle index per cell, or -1: NanoDet-Plus's dynamic soft-label assignment for a single class."""
  owner = torch.full((len(cells),), -1, dtype=torch.long)
  if not len(truth):
    return owner
  centre = cells[:, None, :2]
  inside = ((centre > truth[None, :, :2]) & (centre < truth[None, :, 2:])).all(-1)
  candidates = inside.any(1).nonzero().squeeze(1)
  if not len(candidates):
    return owner
  iou = pair_iou(boxes[candidates, None], truth[None])
  p = prob[candidates, None].expand_as(iou)
  cost = F.binary_cross_entropy(p, iou, reduction="none") * (iou - p).abs().square() - 3 * torch.log(iou + 1e-7)
  distance = (cells[candidates, None, :2] - (truth[None, :, :2] + truth[None, :, 2:]) / 2).norm(dim=-1) / cells[candidates, None, 2]
  cost = cost + torch.pow(10.0, distance.clamp(max=10) - 3) + 1e6 * ~inside[candidates]
  chosen = torch.zeros_like(cost, dtype=torch.bool)
  for j, k in enumerate(iou.topk(min(13, len(iou)), 0).values.sum(0).int().clamp(1).tolist()):
    chosen[cost[:, j].topk(k, largest=False).indices, j] = True
  chosen &= inside[candidates]
  best = cost.masked_fill(~chosen, math.inf).min(1)
  taken = chosen.any(1)
  owner[candidates[taken]] = best.indices[taken]
  return owner


def loss(output, truths, ignores, cells):
  prob, bins = output[..., 0].clamp(1e-6, 1 - 1e-6), output[..., 1:].unflatten(-1, (4, BINS))
  reach = (bins.softmax(-1) @ torch.arange(BINS, dtype=torch.float32)) * cells[None, :, 2:]
  boxes = torch.cat((cells[None, :, :2] - reach[..., :2], cells[None, :, :2] + reach[..., 2:]), -1)
  target, weight = torch.zeros_like(prob), torch.ones_like(prob)
  picks, wanted = [], []
  for i, (truth, ignore) in enumerate(zip(truths, ignores, strict=True)):
    owner = assign(prob[i], boxes[i], truth, cells)
    positive = (owner >= 0).nonzero().squeeze(1)
    if len(ignore):
      weight[i, ((cells[:, None, :2] >= ignore[None, :, :2]) & (cells[:, None, :2] <= ignore[None, :, 2:])).all(-1).any(1)] = 0
    if len(positive):
      weight[i, positive] = 1
      target[i, positive] = pair_iou(boxes[i, positive], truth[owner[positive]]).detach()
      picks.append(torch.stack((torch.full_like(positive, i), positive), 1))
      wanted.append(truth[owner[positive]])
  count = max(1, sum(len(p) for p in picks))
  quality = (F.binary_cross_entropy(prob, target, reduction="none") * (target - prob).abs().square() * weight).sum() / count
  if not picks:
    return quality
  at, goal = torch.cat(picks), torch.cat(wanted)
  b, c = at[:, 0], at[:, 1]
  w = prob[b, c].detach().clamp(0.05)
  overlap = ((1 - pair_iou(boxes[b, c], goal, generalized=True)) * w).sum() / w.sum()
  edge = (torch.cat((cells[c, :2] - goal[:, :2], goal[:, 2:] - cells[c, :2]), 1) / cells[c, 2:]).clamp(0, BINS - 1.1)
  low = edge.long()
  logs = bins[b, c].log_softmax(-1)
  spread = -(logs.gather(-1, low[..., None])[..., 0] * (low + 1 - edge) + logs.gather(-1, low[..., None] + 1)[..., 0] * (edge - low))
  return quality + 2 * overlap + 0.25 * (spread.mean(1) * w).sum() / w.sum()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("data", type=Path)
  parser.add_argument("pretrained", help="nanodet-plus-m_320.onnx, or an earlier OUTPUT to go on from")
  parser.add_argument("output", type=Path)
  parser.add_argument("--extra", type=Path, nargs="*", default=[], help="more labelled folders like data, used only for training")
  parser.add_argument("--epochs", type=int, default=30)
  parser.add_argument("--batch", type=int, default=16)
  parser.add_argument("--rate", type=float, default=4e-4)
  parser.add_argument("--steps", type=int, help="stop early, for a timing or smoke run")
  args = parser.parse_args()
  records = json.loads((args.data / "labels.json").read_text())
  assign_split(records)
  (args.data / "split.json").write_text(json.dumps(records))
  train = [(args.data, r) for r in records if r["split"] == "train"]
  train += [(folder, r) for folder in args.extra for r in json.loads((folder / "labels.json").read_text())]
  images = [cv2.imread(str(folder / "images" / r["file"])) for folder, r in train]
  train = [r for _, r in train]
  # Close vehicles are the minority that matters, and so are empty windows that an earlier detector got wrong ("hard").
  odds = np.array([2.0 if r.get("hard") or any(b[3] - b[1] >= 40 for b in r["boxes"]) else 1.0 for r in train])
  torch.manual_seed(0)
  rng, graph, cells = np.random.default_rng(0), onnx.load(args.pretrained), grid()
  if graph.graph.output[0].type.tensor_type.shape.dim[-1].dim_value != 1 + 4 * BINS:
    graph = adapt(graph)
  net = convert(graph)
  weights = {k: p for k, p in net.named_parameters() if p.requires_grad}
  average = {k: p.detach().clone() for k, p in weights.items()}
  optimizer = torch.optim.AdamW(weights.values(), lr=args.rate, weight_decay=0.02)
  per_epoch = len(train) // args.batch
  total = args.steps or args.epochs * per_epoch
  schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / 100) * (0.02 + 0.98 * (1 + math.cos(math.pi * s / total)) / 2))
  print(f"{len(train)} training windows, {total} steps, {sum(p.numel() for p in weights.values())} weights", flush=True)
  start, running = time.monotonic(), 0.0
  for step in range(total):
    rows = [augment(images[i], train[i]["boxes"], train[i]["ignore"], rng) for i in rng.choice(len(train), args.batch, p=odds / odds.sum())]
    batch = torch.from_numpy(np.stack([((r[0] - MEAN) / STD).transpose(2, 0, 1) for r in rows]).astype(np.float32))
    value = loss(net(batch), [torch.from_numpy(r[1]).float() for r in rows], [torch.from_numpy(r[2]).float() for r in rows], cells)
    if not torch.isfinite(value):
      raise RuntimeError(f"Loss became {value.item()} at step {step}")
    optimizer.zero_grad()
    value.backward()
    torch.nn.utils.clip_grad_norm_(weights.values(), 10.0)
    optimizer.step()
    schedule.step()
    with torch.no_grad():
      keep = min(0.998, (step + 1) / (step + 10))
      for k, p in weights.items():
        average[k].lerp_(p, 1 - keep)
    running += value.item()
    if (step + 1) % 50 == 0:
      print(f"step {step + 1}/{total} loss {running / 50:.3f} {time.monotonic() - start:.0f}s", flush=True)
      running = 0.0
  onnx.save(with_weights(graph, {k: v.numpy() for k, v in average.items()}), args.output)


if __name__ == "__main__":
  main()
