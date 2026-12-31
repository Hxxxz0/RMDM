"""Export the complete single-view static radio map predictor for CPU and WebAssembly."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .features import build_inputs
from .infer import load, reconstruct


def bilinear(values, grid):
    """Batch one, align_corners=True. Match PyTorch's order near the 0.5 ray threshold."""
    x, y = ((grid + 1) * 127.5).unbind(-1)
    i, j = x.floor(), y.floor()
    flat = torch.nn.functional.pad(values, (1, 1, 1, 1)).flatten()
    index = ((j + 1) * 258 + i + 1).int()
    # CPU grid_sample accumulates one fused multiply-add per corner. ONNX
    # Mul followed by Add would round twice, so emulate each FMA in double.
    weights = (
        (i + 1 - x) * (j + 1 - y),
        (x - i) * (j + 1 - y),
        (i + 1 - x) * (y - j),
        (x - i) * (y - j),
    )
    value = flat[index] * weights[0]
    for offset, weight in zip((1, 258, 259), weights[1:]):
        value = (value.double() + flat[index + offset].double() * weight.double()).float()
    return value


class StaticMap(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.network = model.physics

    def forward(self, buildings, tx):
        scene = torch.cat((buildings, torch.zeros_like(buildings)), dim=1)
        x = build_inputs(
            "srm", scene, tx, sampler=bilinear if torch.onnx.is_in_onnx_export() else None
        )
        return self.network(x)[0].float().clamp(0, 1)


def examples():
    for x, y in [(18, 167), (255, 0), (0, 255), (119, 131)]:
        buildings = torch.zeros(1, 1, 256, 256)
        if x != 255:
            buildings[:, :, 23:96, 42:91] = 1
            buildings[:, :, 137:256, 181:208] = 1
            buildings[:, :, 98:115, :64] = 1
        tx = torch.zeros_like(buildings)
        tx[0, 0, y, x] = 1
        yield buildings, tx


@torch.no_grad()
def main(argv=None):
    import onnx
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--network-only", action="store_true", help="use precomputed SRM planes")
    args = p.parse_args(argv)
    model, cfg = load(args.checkpoint, torch.device("cpu"))
    if cfg["task"] != "srm" or cfg["objective"] != "none":
        p.error("Expected a static regression checkpoint")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    target = args.out.with_suffix(".tmp.onnx")

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.network = model.physics

        def forward(self, planes):
            return self.network(planes)[0].float().clamp(0, 1)

    module, example, names = StaticMap(model), next(examples()), ["buildings", "tx"]
    if args.network_only:
        module, example, names = Network(), (torch.zeros(1, 30, 256, 256),), ["planes"]
    torch.onnx.export(
        module.eval(),
        example,
        str(target),
        opset_version=18,
        input_names=names,
        output_names=["gain"],
        dynamo=False,
    )
    onnx.checker.check_model(str(target))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    errors = []
    for buildings, tx in examples():
        cells = torch.cat([buildings, torch.zeros_like(buildings)], 1)
        inputs = {"buildings": buildings.numpy(), "tx": tx.numpy()}
        if args.network_only:
            inputs = {"planes": build_inputs("srm", cells, tx).numpy()}
        pred = session.run(["gain"], inputs)[0]
        ref = reconstruct(model, "srm", cells, tx, keys=[0], views=1)[0].numpy()
        np.testing.assert_allclose(pred, ref, atol=1e-4, rtol=0, equal_nan=False)
        errors.append(float(np.max(abs(pred - ref))))
    target.replace(args.out)
    print(
        json.dumps(
            {
                "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
                "size": cfg["size"],
                "max_abs": errors,
                "views": 1,
            }
        )
    )


if __name__ == "__main__":
    main()
