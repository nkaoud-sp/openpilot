import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("onnx2torch")
pytest.importorskip("onnxruntime")

from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE
from openpilot.tools.vasm_detector.detector import BINS, decode
from openpilot.tools.vasm_detector.train import assign, assign_split, augment, grid, loss


def perfect(box):
  """Network output that says exactly `box` from the stride-16 cells inside it."""
  cells = grid()
  output = torch.full((1, len(cells), 1 + 4 * BINS), -20.0)
  output[..., 0] = 0.001
  edges = torch.cat((cells[:, :2] - torch.tensor(box[:2]), torch.tensor(box[2:]) - cells[:, :2]), 1) / cells[:, 2:]
  for i in ((cells[:, 2] == 16) & (edges >= 0).all(1) & (edges <= 7).all(1)).nonzero().squeeze(1).tolist():
    output[0, i, 0] = 0.95
    for e in range(4):
      low = min(int(edges[i, e]), BINS - 2)
      part = float(edges[i, e]) - low
      output[0, i, 1 + e * BINS + low] = float(np.log(max(1 - part, 1e-8)))
      output[0, i, 2 + e * BINS + low] = float(np.log(max(part, 1e-8)))
  return output


def test_loss_and_inference_read_boxes_the_same_way():
  boxes, _ = decode(perfect([100., 60., 180., 140.])[0].numpy(), (0,), INPUT_SIZE, .5)
  np.testing.assert_allclose(boxes, [[100, 60, 180, 140]], atol=.1)


def test_loss_prefers_the_right_box_and_skips_ignored_areas():
  output, none = perfect([100., 60., 180., 140.]), torch.zeros((0, 4))
  right = loss(output, [torch.tensor([[100., 60., 180., 140.]])], [none], grid())
  shifted = loss(output, [torch.tensor([[130., 60., 210., 140.]])], [none], grid())
  assert right < shifted
  assert loss(output, [none], [torch.tensor([[100., 60., 180., 140.]])], grid()) < 0.01 < loss(output, [none], [none], grid())


def test_assign_uses_only_cells_inside_the_vehicle():
  cells, truth = grid(), torch.tensor([[100., 60., 180., 140.]])
  boxes = torch.cat((cells[:, :2] - 40, cells[:, :2] + 40), 1)
  chosen = cells[assign(torch.full((len(cells),), .1), boxes, truth, cells) == 0]
  assert len(chosen) and ((chosen[:, :2] > truth[0, :2]) & (chosen[:, :2] < truth[0, 2:])).all()


def test_augment_moves_boxes_with_the_picture():
  rng = np.random.default_rng(1)
  image = np.zeros((INPUT_SIZE[1], INPUT_SIZE[0], 3), np.uint8)
  image[100:150, 120:200] = 255
  for _ in range(50):
    out, boxes, _ = augment(image, [[120, 100, 200, 150]], [], rng)
    ys, xs = np.nonzero(out[..., 0] > (out[..., 0].min() + out[..., 0].max()) / 2)
    np.testing.assert_allclose(boxes, [[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], atol=5)


def test_split_never_shares_a_wide_device():
  records = [{"camera": "wide", "source": f"{i:05d}_e_dev{i % 9}_x.png"} for i in range(90)]
  records += [{"camera": "cabin", "source": f"{i:05d}.png"} for i in range(200)]
  assign_split(records)
  parts = {p: {r["source"].split("_")[2] for r in records if r["camera"] == "wide" and r["split"] == p} for p in ("train", "test")}
  assert parts["train"] and parts["test"] and not parts["train"] & parts["test"]
  assert sum(r["camera"] == "cabin" and r["split"] == "test" for r in records) == 50
