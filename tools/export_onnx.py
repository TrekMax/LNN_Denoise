#!/usr/bin/env python3
"""Export the best Linger QAT checkpoint and golden sample to ONNX."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from denoise_lnn.data import RNNoiseFrameDataset  # noqa: E402
from denoise_lnn.quantization import load_qat_model, onnx_io_scales, quantize_floor_add  # noqa: E402
from denoise_lnn.training import plain_tensor, sha256  # noqa: E402


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/qat/best.pt")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data", default="data/training.f32")
    parser.add_argument("--output", default="artifacts/onnx/denoise_arcs.onnx")
    parser.add_argument("--sample-index", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to restore and export the Linger model")
    checkpoint_path = resolve(args.checkpoint)
    config_path = resolve(args.config)
    data_path = resolve(args.data)
    output_path = resolve(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = RNNoiseFrameDataset(data_path)
    features, raw_gains, vad = dataset[args.sample_index]
    device = torch.device("cuda")
    model = load_qat_model(checkpoint_path, config_path, device)
    dummy = features.unsqueeze(0).to(device)
    with torch.no_grad():
        logits = plain_tensor(model(dummy))
        gains = torch.sigmoid(logits)
        import linger

        linger.onnx.export(
            model,
            dummy,
            str(output_path),
            export_params=True,
            opset_version=12,
            do_constant_folding=True,
            dynamo=False,
            input_names=["features"],
            output_names=["logits"],
        )
    onnx.checker.check_model(onnx.load(output_path))
    input_scale, output_scale = onnx_io_scales(output_path)
    sample_dir = output_path.parent / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    raw_features = features.numpy().reshape(1, -1)
    thinker_input = quantize_floor_add(raw_features, input_scale)
    thinker_input.tofile(sample_dir / "features_int8.bin")
    np.save(sample_dir / "features_float.npy", raw_features)
    np.save(sample_dir / "target_gains.npy", raw_gains.numpy().reshape(1, -1))
    np.save(sample_dir / "pytorch_logits.npy", logits.detach().cpu().numpy())
    np.save(sample_dir / "pytorch_gains.npy", gains.detach().cpu().numpy())
    metadata = {
        "onnx": str(output_path),
        "onnx_sha256": sha256(output_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "input_name": "features",
        "input_shape": [1, 42],
        "input_resource_dtype": "int8",
        "input_scale": input_scale,
        "output_name": "logits",
        "output_shape": [1, 22],
        "output_resource_dtype": "int8",
        "output_scale": output_scale,
        "runtime_postprocess": "sigmoid(logits_int8 / output_scale)",
        "sample_index": args.sample_index,
        "sample_vad": float(vad.item()),
    }
    with (output_path.parent / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
