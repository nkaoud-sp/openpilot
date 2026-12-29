"""Trains the two speed sign networks on drawn signs (draw.py) and writes signs.bin.

  python -m openpilot.tools.sign_reader.train ROADS.npy LOOKALIKES.npy finder finder.pt
  python -m openpilot.tools.sign_reader.train ROADS.npy LOOKALIKES.npy reader reader.pt
  python -m openpilot.tools.sign_reader.train --export finder.pt reader.pt signs.bin

ROADS: uint8 BGR pictures of the road, count x 360 x 640 x 3, the upper part of V-ASM recordings' wide camera windows.
LOOKALIKES: count x 144 x 160 x 3, around things without a speed sign that an earlier network took for one. Look at every one of them:
  a real sign in here, most likely a dark or blurred one, teaches the networks to turn such signs down.
Neither is in the repository: recordings show people and places.
"""

import argparse
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from openpilot.starpilot.sign_reader.network import CELL, LIMITS, READ_SIZE, SIZE_UNIT
from openpilot.tools.sign_reader.draw import draw_sign, finish, paste_sign

WIDTH, HEIGHT = 160, 144  # Of a finder's training picture.
OTHERS = ("symbol", "words", "words", "arrow", "blank", "blue", "red")  # Round signs that are no speed limit.
STEPS, BATCH = 4500, {"finder": 32, "reader": 64}


def full(n_in: int, n_out: int, stride: int = 1) -> nn.Sequential:
  return nn.Sequential(nn.Conv2d(n_in, n_out, 3, stride, 1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(True))


def light(n_in: int, n_out: int, stride: int = 1) -> nn.Sequential:
  return nn.Sequential(nn.Conv2d(n_in, n_in, 3, stride, 1, groups=n_in, bias=False), nn.BatchNorm2d(n_in), nn.ReLU(True),
                       nn.Conv2d(n_in, n_out, 1, bias=False), nn.BatchNorm2d(n_out), nn.ReLU(True))


def finder() -> nn.Sequential:
  """Per CELL: a score, and the logarithm of the sign's height over SIZE_UNIT."""
  return nn.Sequential(full(3, 12, 2), light(12, 24), light(24, 40, 2), light(40, 40), light(40, 48, 2), light(48, 48), light(48, 48), nn.Conv2d(48, 2, 1))


def reader() -> nn.Sequential:
  """Nothing, or one of LIMITS."""
  return nn.Sequential(full(3, 24), full(24, 32, 2), full(32, 48), light(48, 96, 2), light(96, 96), light(96, 128, 2), light(128, 128),
                       nn.Flatten(), nn.Dropout(0.2), nn.Linear(128 * (READ_SIZE // 8) ** 2, len(LIMITS) + 1))


class Pictures(Dataset):
  def __init__(self, kind: str, count: int, roads: Path, lookalikes: Path):
    self.reading, self.count = kind == "reader", count
    self.roads, self.lookalikes = np.load(roads, mmap_mode="r"), np.load(lookalikes)

  def __len__(self) -> int:
    return self.count

  def _background(self, rng: random.Random, width: int, height: int) -> tuple[np.ndarray, bool]:
    """A road picture, and whether it has a lookalike in the middle."""
    lookalike = rng.random() < 0.35
    if lookalike:
      picture = self.lookalikes[rng.randrange(len(self.lookalikes))]
      if self.reading:
        half = int(rng.uniform(16, 40))
        x, y = 80 - half + rng.randint(-8, 8), 72 - half + rng.randint(-8, 8)
        picture = picture[y:y + 2 * half, x:x + 2 * half]
    else:
      road = self.roads[rng.randrange(len(self.roads))]
      zoom = rng.uniform(0.3, 1.2) if self.reading else rng.uniform(0.7, 1.3)
      w, h = int(width / zoom), min(int(height / zoom), 300)
      x, y = rng.randint(0, road.shape[1] - w - 1), rng.randint(0, road.shape[0] - h - 1)
      picture = road[y:y + h, x:x + w]
    if rng.random() < 0.5:
      picture = picture[:, ::-1]
    return cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32), lookalike

  def __getitem__(self, _index: int):
    rng = random.Random(random.getrandbits(60))
    picture, target = (self._to_read if self.reading else self._to_search)(rng)
    picture = finish(rng, np.random.default_rng(rng.getrandbits(32)), picture)
    return torch.from_numpy(picture.transpose(2, 0, 1).copy()).float() / 255, target

  def _to_read(self, rng: random.Random):
    picture, lookalike = self._background(rng, READ_SIZE, READ_SIZE)
    middle, chance = READ_SIZE / 2, rng.random()
    if lookalike or chance >= 0.95:
      return picture, 0
    if chance >= 0.7:
      return paste_sign(rng, picture, draw_sign(rng, rng.choice(OTHERS)), rng.uniform(0.55, 0.9) * READ_SIZE, middle, middle), 0
    number = rng.randint(1, len(LIMITS))
    sign, height = draw_sign(rng, "number", LIMITS[number - 1]), rng.uniform(0.55, 0.9) * READ_SIZE
    x, y = (middle + rng.uniform(-0.1, 0.1) * READ_SIZE for _ in range(2))
    picture = paste_sign(rng, picture, sign, height, x, y)
    if rng.random() < 0.45:  # Farther away.
      zoom = rng.uniform(0.4, 1.0)
      small = cv2.resize(picture, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
      picture = cv2.resize(small, (READ_SIZE, READ_SIZE), interpolation=cv2.INTER_LINEAR)
    return picture, number

  def _to_search(self, rng: random.Random):
    picture, lookalike = self._background(rng, WIDTH, HEIGHT)
    score, size, counted = target = np.zeros((3, HEIGHT // CELL, WIDTH // CELL), np.float32)
    rows, columns = np.mgrid[:HEIGHT // CELL, :WIDTH // CELL] * CELL + CELL // 2
    for _ in range(rng.choice([0, 0, 1] if lookalike else [0, 1, 1, 2])):
      height, x, y = float(np.exp(rng.uniform(np.log(13), np.log(48)))), rng.uniform(8, WIDTH - 8), rng.uniform(8, HEIGHT - 8)
      if lookalike and abs(x - WIDTH / 2) < 40 and abs(y - HEIGHT / 2) < 40:
        continue
      picture = paste_sign(rng, picture, draw_sign(rng, "number", rng.choice(LIMITS)), height, x, y)
      away = np.hypot(columns - x, rows - y)
      np.maximum(score, np.exp(-away ** 2 / (2 * 5.0 ** 2)), out=score)
      score[np.unravel_index(away.argmin(), away.shape)] = 1
      near = away < max(height * 0.35, 7)
      size[near], counted[near] = np.log(height / SIZE_UNIT), 1
    if rng.random() < 0.3:
      x, y = rng.uniform(10, WIDTH - 10), rng.uniform(10, HEIGHT - 10)
      picture = paste_sign(rng, picture, draw_sign(rng, rng.choice(OTHERS)), rng.uniform(15, 40), x, y)
      clear = np.hypot(columns - x, rows - y) > 20
      score *= clear
      counted *= clear
    return picture, torch.from_numpy(target)


def search_loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  p, wanted, counted = out[:, 0].sigmoid().clamp(1e-5, 1 - 1e-5), target[:, 0], target[:, 2]
  signs = wanted > 0.8
  score = -torch.where(signs, 2 * (1 - p) ** 2 * p.log(), (1 - wanted) ** 4 * p ** 2 * (1 - p).log()).sum() / max(signs.sum(), 1)
  return score + ((out[:, 1] - target[:, 1]).abs() * counted).sum() / max(counted.sum(), 1)


def train(kind: str, roads: Path, lookalikes: Path, out: Path, steps: int, start: Path | None = None) -> None:
  model = reader() if kind == "reader" else finder()
  if kind == "finder":
    model[-1].bias.data[0] = -4  # Signs are rare.
  if start is not None:
    model.load_state_dict(torch.load(start, weights_only=True))
  optimizer = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-3)
  schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-3, total_steps=steps + 1)
  mean = 0.0
  for step, (pictures, target) in enumerate(DataLoader(Pictures(kind, steps * BATCH[kind], roads, lookalikes), BATCH[kind], num_workers=2), 1):
    found = model(pictures)
    loss = nn.functional.cross_entropy(found, target, label_smoothing=0.02) if kind == "reader" else search_loss(found, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    schedule.step()
    mean = 0.98 * mean + 0.02 * loss.item()
    if step % 250 == 0:
      print(f"{kind} step {step}: loss {mean / (1 - 0.98 ** step):.3f}", flush=True)
  torch.save(model.state_dict(), out)


def to_small_net(model: nn.Sequential) -> tuple[np.ndarray, np.ndarray]:
  """Layers and weights for small_net.cc, with each batch norm folded into the convolution before it."""
  parts = [part for block in model.eval() for part in (block if isinstance(block, nn.Sequential) else [block])]
  layers, weights, channels = [], [], 3
  for part, after in zip(parts, [*parts[1:], None], strict=True):
    if isinstance(part, nn.Conv2d):
      taps, bias = part.weight.detach(), torch.zeros(part.out_channels) if part.bias is None else part.bias.detach()
      if isinstance(after, nn.BatchNorm2d):  # Always followed by a ReLU here.
        scale = after.weight.detach() / (after.running_var + after.eps).sqrt()
        taps, bias = taps * scale[:, None, None, None], after.bias.detach() - after.running_mean * scale
      depthwise = part.groups > 1
      layers.append((int(depthwise), part.in_channels, part.out_channels, part.kernel_size[0], part.stride[0], int(isinstance(after, nn.BatchNorm2d))))
      taps, channels = taps[:, 0].permute(1, 2, 0) if depthwise else taps.permute(2, 3, 1, 0), part.out_channels
    elif isinstance(part, nn.Linear):
      side = round((part.in_features / channels) ** 0.5)
      layers.append((2, part.in_features, part.out_features, 1, 1, 0))
      taps, bias = part.weight.detach().reshape(part.out_features, channels, side, side).permute(2, 3, 1, 0), part.bias.detach()
    else:
      continue
    weights += [bias.numpy().ravel(), taps.contiguous().numpy().ravel()]
  return np.array(layers, "<i4"), np.concatenate(weights).astype("<f4")


def export(finder_path: Path, reader_path: Path, out: Path) -> None:
  raw = b""
  for model, path in ((finder(), finder_path), (reader(), reader_path)):
    model.load_state_dict(torch.load(path, weights_only=True))
    layers, weights = to_small_net(model)
    raw += np.array([len(layers), len(weights)], "<i4").tobytes() + layers.tobytes() + weights.tobytes()
  out.write_bytes(raw)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--export", nargs=3, type=Path, metavar=("FINDER", "READER", "OUT"))
  parser.add_argument("--steps", type=int, default=STEPS)
  parser.add_argument("--start", type=Path, help="go on from this network")
  parser.add_argument("roads", nargs="?", type=Path)
  parser.add_argument("lookalikes", nargs="?", type=Path)
  parser.add_argument("kind", nargs="?", choices=("finder", "reader"))
  parser.add_argument("out", nargs="?", type=Path)
  args = parser.parse_args()
  if args.export:
    export(*args.export)
  elif args.out is None:
    parser.error("the pictures, the network's kind and an output file are needed")
  else:
    train(args.kind, args.roads, args.lookalikes, args.out, args.steps, args.start)


if __name__ == "__main__":
  main()
