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


def shifted_resize(node: onnx.NodeProto, graph: onnx.GraphProto) -> list[onnx.NodeProto]:
  """The same 2x bilinear enlargement for SNPE, which samples at i / 2 where the network was trained with i / 2 - 1/4.

  Between two samples the picture is a straight line, so averaging each with the one before it is exactly that shift.
  The first row and column are repeated to have one before them; the DSP has no averaging that ignores padding.
  """
  settings = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
  if settings["mode"] != b"linear" or settings["coordinate_transformation_mode"] != b"pytorch_half_pixel":
    raise ValueError(f"Unexpected resize {node.name}")
  first = copy.deepcopy(node)
  first.output[0] = f"{node.output[0]}_unshifted"
  for attribute in first.attribute:
    if attribute.name == "coordinate_transformation_mode":
      attribute.s = b"asymmetric"
  nodes, name = [first], first.output[0]
  for axis in (2, 3):
    edge, joined = f"{node.output[0]}_edge{axis}", f"{node.output[0]}_joined{axis}"
    cut = {"starts": 0, "ends": 1, "axes": axis}
    graph.initializer.extend(numpy_helper.from_array(np.array([v], np.int64), f"{edge}_{k}") for k, v in cut.items())
    nodes += [onnx.helper.make_node("Slice", [name, *(f"{edge}_{k}" for k in cut)], [edge], edge),
              onnx.helper.make_node("Concat", [edge, name], [joined], joined, axis=axis)]
    name = joined
  return [*nodes, onnx.helper.make_node("AveragePool", [name], list(node.output), f"{node.name}_shift", kernel_shape=[2, 2], strides=[1, 1])]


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
  for node in reversed(kept):
    graph.node.extend(shifted_resize(node, graph) if node.op_type == "Resize" else [node])
  kept = list(graph.node)
  shapes = {n.output[0]: values[n.input[1]].tolist() for n in kept if n.op_type == "Reshape"}
  producer = {n.output[0]: n for n in kept}
  for node in kept:  # Channel shuffle: SNPE has a layer for it, but knows it only in its usual 5-D form.
    if node.op_type == "Reshape" and producer[node.input[0]].op_type == "Transpose":
      swap = producer[node.input[0]]
      first = swap.input[0]
      height_width = shapes[node.output[0]][2:]
      if len(shapes[first]) != 4 or list(swap.attribute[0].ints) != [0, 2, 1, 3]:
        raise ValueError(f"Unexpected shuffle at {node.name}")
      shapes[first] = [*shapes[first][:3], *height_width]
      swap.attribute[0].CopyFrom(onnx.helper.make_attribute("perm", [0, 2, 1, 3, 4]))
  for node in kept:
    if node.op_type == "Reshape":
      node.input[1] = f"{node.output[0]}_shape"
      graph.initializer.append(numpy_helper.from_array(np.array([batch, *shapes[node.output[0]][1:]], np.int64), node.input[1]))
  needed = {name for node in kept for name in node.input}
  tensors = [copy.deepcopy(t) for t in graph.initializer if t.name in needed]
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
