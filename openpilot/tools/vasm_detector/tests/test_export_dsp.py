import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

from openpilot.starpilot.spot_monitor.side_windows import INPUT_SIZE
from openpilot.tools.vasm_detector.export_dsp import OUTPUTS, STRIDES, for_dsp, join


def small_detector():
  """Four heads ending like the trained detector: 33 channels, sigmoid on the first, flattened and stacked."""
  rng = np.random.default_rng(0)
  (w, h), nodes, tensors = INPUT_SIZE, [], []
  for s in STRIDES:
    shape = [-1, 33, (w // s) * (h // s)]
    tensors += [numpy_helper.from_array(rng.normal(size=(33, 3, 1, 1)).astype(np.float32), f"w{s}"),
                numpy_helper.from_array(rng.normal(size=33).astype(np.float32), f"b{s}"),
                numpy_helper.from_array(np.array(shape, np.int64), f"shape{s}")]
    nodes += [helper.make_node("AveragePool", ["data"], [f"pool{s}"], kernel_shape=[s, s], strides=[s, s]),
              helper.make_node("Conv", [f"pool{s}", f"w{s}", f"b{s}"], [f"head{s}"]),
              helper.make_node("Split", [f"head{s}"], [f"c{s}", f"e{s}"], axis=1, split=[1, 32]),
              helper.make_node("Sigmoid", [f"c{s}"], [f"p{s}"]),
              helper.make_node("Concat", [f"p{s}", f"e{s}"], [f"both{s}"], axis=1),
              helper.make_node("Reshape", [f"both{s}", f"shape{s}"], [f"flat{s}"])]
  nodes += [helper.make_node("Concat", [f"flat{s}" for s in STRIDES], ["all"], axis=2),
            helper.make_node("Transpose", ["all"], ["output"], perm=[0, 2, 1])]
  graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("data", TensorProto.FLOAT, ["batch", 3, h, w])],
                            [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", None, 33])], tensors)
  return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=7)


def run(model, data):
  session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
  return session.run(None, {"data": data})


def test_dsp_model_with_cpu_ending_gives_the_same_output():
  model = small_detector()
  data = np.random.default_rng(1).normal(size=(4, 3, *INPUT_SIZE[::-1])).astype(np.float32)
  ready = for_dsp(model)
  assert [o.name for o in ready.graph.output] == OUTPUTS
  assert not {"Sigmoid", "Split", "Transpose"} & {n.op_type for n in ready.graph.node}
  assert all(d.dim_value > 0 for t in (*ready.graph.input, *ready.graph.output) for d in t.type.tensor_type.shape.dim)
  np.testing.assert_allclose(join(run(ready, data)), run(model, data)[0], atol=1e-5)
