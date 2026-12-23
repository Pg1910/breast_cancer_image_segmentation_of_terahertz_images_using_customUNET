"""Turn the trained networks into ONNX files, so that a web page can run them without a server."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from breastseg.predict import SIZE, load_model


class WholeStep(nn.Module):
    """From a 256 x 256 picture to probabilities, the same as `train.predict` does it."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, picture: torch.Tensor) -> torch.Tensor:  # 1 x 3 x 256 x 256, values from -1 to 1
        p = torch.sigmoid(self.model(picture)) + torch.sigmoid(self.model(picture.flip(3))).flip(3)
        return p / 2


def to_onnx(kind: str) -> bytes:
    """The weights are stored as 16-bit numbers, which halves the download. The page calculates with 32 bits."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    f = io.BytesIO()
    step = WholeStep(load_model(kind).cpu()).eval()
    torch.onnx.export(step, (torch.zeros(1, 3, SIZE, SIZE),), f, input_names=["picture"], output_names=["probability"], opset_version=18)
    model = onnx.load_from_string(f.getvalue())
    small, casts = [], []
    for w in model.graph.initializer:
        a = numpy_helper.to_array(w)
        if w.data_type == TensorProto.FLOAT and a.size > 64:
            small.append(numpy_helper.from_array(a.astype(np.float16), w.name + "_16"))
            casts.append(helper.make_node("Cast", [w.name + "_16"], [w.name], to=TensorProto.FLOAT))
        else:
            small.append(w)
    del model.graph.initializer[:]
    model.graph.initializer.extend(small)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def write(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for kind in ("ultrasound", "terahertz"):
        (folder / f"{kind}.onnx").write_bytes(to_onnx(kind))
