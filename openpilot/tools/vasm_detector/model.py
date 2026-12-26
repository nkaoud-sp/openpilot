"""Turn the published NanoDet-Plus-m ONNX file into a one-class, side-window detector that can be trained and saved again.

The graph is edited rather than re-exported, so what is trained is exactly what is deployed:
  - input 320x256 instead of 320x320, any batch size;
  - ShuffleNet's channel shuffles use 4-D tensors, because SNPE 1.61 targets have no general 5-D support;
  - the 80 COCO class outputs become one, starting from the "car" output.
"""

import copy

import numpy as np
import onnx
from onnx import numpy_helper

from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE

COCO_CLASSES, COCO_CAR = 80, 2
SOURCE_SIZE = 320


def adapt(model: onnx.ModelProto) -> onnx.ModelProto:
  model = copy.deepcopy(model)
  graph = model.graph
  values = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
  for i, node in enumerate(graph.node):
    node.name = f"n{i}"
  def height(h: int) -> int:
    scaled = h * INPUT_SIZE[1]
    if scaled % SOURCE_SIZE:
      raise ValueError(f"Feature height {h} does not scale to the new input")
    return scaled // SOURCE_SIZE

  shapes, channels = {}, {}
  for node in graph.node:  # Shuffle: reshape to (1, 2, c, h, w), swap the middle two, reshape back.
    if node.op_type == "Reshape" and len(values[node.input[1]]) == 5:
      _, groups, c, h, w = values[node.input[1]].tolist()
      shapes[node.name] = [-1, groups, c, height(h) * w]
      channels[node.output[0]] = groups * c
  for node in graph.node:
    if node.op_type == "Transpose" and node.input[0] in channels:
      node.attribute[0].CopyFrom(onnx.helper.make_attribute("perm", [0, 2, 1, 3]))
      channels[node.output[0]] = channels[node.input[0]]
  for node in graph.node:
    if node.op_type == "Reshape" and node.name not in shapes:
      old = values[node.input[1]].tolist()
      if node.input[0] in channels:
        shapes[node.name] = [-1, channels[node.input[0]], height(old[2]), old[3]]
      elif old[:2] == [1, COCO_CLASSES + 32]:  # Head output: replaced below, once the strides are known.
        shapes[node.name] = None
      else:
        raise ValueError(f"Unexpected reshape {old}")
  heads = [n for n, s in shapes.items() if s is None]
  for name, stride in zip(heads, (8, 16, 32, 64), strict=True):
    shapes[name] = [-1, 33, (INPUT_SIZE[0] // stride) * (INPUT_SIZE[1] // stride)]
  for node in graph.node:
    if node.op_type == "Reshape":
      constant = f"{node.name}_shape"
      graph.initializer.append(numpy_helper.from_array(np.array(shapes[node.name], np.int64), constant))
      node.input[1] = constant
    elif node.op_type == "Split":
      for attribute in node.attribute:
        if attribute.name == "split":
          attribute.CopyFrom(onnx.helper.make_attribute("split", [1, 32]))

  for tensor in graph.initializer:
    if "gfl_cls" in tensor.name:
      weights = numpy_helper.to_array(tensor)
      tensor.CopyFrom(numpy_helper.from_array(np.concatenate((weights[COCO_CAR:COCO_CAR + 1], weights[COCO_CLASSES:])), tensor.name))
  used = {name for node in graph.node for name in node.input}
  kept = [t for t in graph.initializer if t.name in used]
  del graph.initializer[:], graph.value_info[:]
  graph.initializer.extend(kept)
  data = next(i for i in graph.input if i.name not in values)
  del graph.input[:], graph.output[1:]
  graph.input.append(onnx.helper.make_tensor_value_info(data.name, onnx.TensorProto.FLOAT, ["batch", 3, INPUT_SIZE[1], INPUT_SIZE[0]]))
  graph.output[0].CopyFrom(onnx.helper.make_tensor_value_info(graph.output[0].name, onnx.TensorProto.FLOAT, ["batch", None, 33]))
  onnx.checker.check_model(model)
  return model


def with_weights(model: onnx.ModelProto, weights: dict[str, np.ndarray]) -> onnx.ModelProto:
  """`model` carrying trained convolution weights, keyed "<node name>.weight" and "<node name>.bias"."""
  model = copy.deepcopy(model)
  tensors = {t.name: t for t in model.graph.initializer}
  written = set()
  for node in model.graph.node:
    if node.op_type == "Conv":
      for tensor, kind in zip(node.input[1:], ("weight", "bias"), strict=False):
        key = f"{node.name}.{kind}"
        if tensor in written or tuple(tensors[tensor].dims) != weights[key].shape:
          raise ValueError(f"Cannot store {key}")
        tensors[tensor].CopyFrom(numpy_helper.from_array(weights[key].astype(np.float32), tensor))
        written.add(tensor)
  if len(written) != len(weights):
    raise ValueError("Some trained weights have no place in the model")
  return model
