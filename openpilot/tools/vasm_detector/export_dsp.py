"""Prepare a trained detector for SNPE: python -m ...export_dsp detector.onnx OUT.onnx

The DSP version looks at all four side windows in one batch and stops at the head's last convolutions. Sigmoid, box
decoding and overlap removal stay on the CPU, on few values. Scores and box edges become separate outputs, because each
8-bit output has one scale for all its channels.
"""

import argparse
import copy

import numpy as np
import onnx
from onnx import numpy_helper

from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE, WINDOWS

STRIDES = (8, 16, 32, 64)
OUTPUTS = [f"{kind}_{stride}" for stride in STRIDES for kind in ("score", "edges")]


def for_dsp(model: onnx.ModelProto, batch: int = len(WINDOWS)) -> onnx.ModelProto:
  model = copy.deepcopy(model)
  graph = model.graph
  values = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
  heads = [n for n in graph.node if n.op_type == "Conv" and values[n.input[1]].shape[0] == 33]
  if len(heads) != len(STRIDES):
    raise ValueError(f"Expected {len(STRIDES)} one-class heads, got {len(heads)}")
  outputs, w, h = [], *INPUT_SIZE
  for head, stride in zip(heads, STRIDES, strict=True):
    for kind, channels in (("score", slice(0, 1)), ("edges", slice(1, 33))):
      part = copy.deepcopy(head)
      part.name = part.output[0] = f"{kind}_{stride}"
      for i, what in ((1, "weight"), (2, "bias")):
        part.input[i] = f"{part.name}_{what}"
        graph.initializer.append(numpy_helper.from_array(values[head.input[i]][channels], part.input[i]))
      graph.node.append(part)
      size = [batch, channels.stop - channels.start, h // stride, w // stride]
      outputs.append(onnx.helper.make_tensor_value_info(part.name, onnx.TensorProto.FLOAT, size))
  del graph.output[:]
  graph.output.extend(outputs)

  needed, kept = {o.name for o in outputs}, []
  for node in reversed(graph.node):
    if needed & set(node.output):
      needed |= set(node.input)
      kept.append(node)
  del graph.node[:]
  graph.node.extend(reversed(kept))
  tensors = []
  for tensor in graph.initializer:
    if tensor.name in needed:
      shape = numpy_helper.to_array(tensor)
      if any(n.op_type == "Reshape" and n.input[1] == tensor.name for n in kept) and shape[0] == -1:
        tensor = numpy_helper.from_array(np.array([batch, *shape[1:]], np.int64), tensor.name)
      tensors.append(copy.deepcopy(tensor))
  del graph.initializer[:], graph.value_info[:]
  graph.initializer.extend(tensors)
  graph.input[0].type.tensor_type.shape.dim[0].dim_value = batch
  onnx.checker.check_model(model)
  return onnx.shape_inference.infer_shapes(model, strict_mode=True)


def join(outputs: list[np.ndarray]) -> np.ndarray:
  """(windows, cells, 33), as the original model gives, from the DSP model's outputs in OUTPUTS order (channels first)."""
  rows = []
  for score, edges in zip(outputs[::2], outputs[1::2], strict=True):
    both = np.concatenate((1 / (1 + np.exp(-score)), edges), 1)
    rows.append(both.reshape(*both.shape[:2], -1).transpose(0, 2, 1))
  return np.concatenate(rows, 1)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("model")
  parser.add_argument("output")
  args = parser.parse_args()
  onnx.save(for_dsp(onnx.load(args.model)), args.output)


if __name__ == "__main__":
  main()
