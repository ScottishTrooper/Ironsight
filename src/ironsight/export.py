"""Export to ONNX (optionally INT8-quantized) for CPU / browser inference.

    python -m ironsight.export --ckpt runs/exp/best.pt --out runs/exp/ironsight.onnx --int8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import KeypointNet


def export(model: torch.nn.Module, path: str | Path, input_size: int = 384, int8: bool = False) -> Path:
    model = model.eval().cpu()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(model, x, str(path), input_names=["image"], output_names=["heatmaps"],
                      opset_version=17, dynamo=False)
    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        q = path.with_name(path.stem + "_int8.onnx")
        quantize_dynamic(str(path), str(q), weight_type=QuantType.QInt8)
        return q
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args(argv)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = KeypointNet(ck["config"]["backbone"], pretrained=False)
    m.load_state_dict(ck["model"])
    print(export(m, a.out, ck["config"]["input_size"], a.int8))


if __name__ == "__main__":
    main()
