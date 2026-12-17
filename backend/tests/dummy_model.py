"""Builds a tiny fake YOLOv8-style ONNX model so the API can be tested without real weights.

The graph ignores its pixel input (it multiplies a pixel mean by zero) and always returns
three candidate boxes in letterboxed 640x640 space (2 classes, output shape (1, 6, 100),
the other 97 anchors are empty):

    anchor 0: class 1 "dog", score 0.90, covers (400,200)-(800,500) on a 1280x720 image
    anchor 1: same box nudged by 1-2 px, score 0.80  -> must be removed by NMS
    anchor 2: score 0.05                              -> must be removed by the conf threshold
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_dummy_model(path: Path, size: int = 640) -> None:
    # Real YOLOv8 heads have thousands of anchors (more than channels); pad with empty ones so
    # the layout auto-detection sees the same shape pattern: (1, 4 + nc, N) with N > 4 + nc.
    anchors = 100
    cands = np.zeros((1, 6, anchors), dtype=np.float32)
    # rows: cx, cy, w, h, score_class0, score_class1
    cands[0, :, 0] = [300, 315, 200, 150, 0.05, 0.90]
    cands[0, :, 1] = [302, 316, 200, 150, 0.05, 0.80]
    cands[0, :, 2] = [100, 100, 40, 40, 0.03, 0.05]

    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, anchors])
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=0),
        helper.make_node("Mul", ["mean", "zero"], ["zeroed"]),
        helper.make_node("Add", ["zeroed", "cands"], ["output0"]),
    ]
    inits = [
        numpy_helper.from_array(np.zeros((), dtype=np.float32), "zero"),
        numpy_helper.from_array(cands, "cands"),
    ]
    graph = helper.make_graph(nodes, "dummy_detector", [x], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8

    meta = model.metadata_props.add()
    meta.key = "names"
    meta.value = "{0: 'cat', 1: 'dog'}"  # same format Ultralytics writes

    onnx.checker.check_model(model)
    onnx.save(model, str(path))
