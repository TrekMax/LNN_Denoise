#!/usr/bin/env python3
"""Compare one dataset frame between Linger PyTorch and x86 Thinker."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from denoise_lnn.data import RNNoiseFrameDataset  # noqa: E402
from denoise_lnn.quantization import load_qat_model, quantize_floor_add  # noqa: E402
from denoise_lnn.training import plain_tensor  # noqa: E402


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def run_resource(resource: Path, lib_path: Path, inputs: list[np.ndarray], verbose: bool) -> np.ndarray:
    from tvalidator.thinker_runner import ThinkerRunner

    runner = None
    stream = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    try:
        with stream:
            runner = ThinkerRunner(str(lib_path), platform="arcs", dynamic_shape=False)
            if runner.lib is None or not runner.load_model(thinker_res_path=str(resource)):
                raise RuntimeError(f"failed to load Thinker resource: {resource}")
            runner.run(inputs)
            return runner.get_output()[0].copy()
    finally:
        if runner is not None and runner.lib is not None:
            if runner.exec_hdl is not None:
                runner.lib.tReleaseExecutor(runner.exec_hdl)
            if runner.model_hdl is not None:
                runner.lib.tModelFini(runner.model_hdl)
            runner.finalize()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource", default="artifacts/thinker/denoise_arcs.bin")
    parser.add_argument("--metadata", default="artifacts/onnx/metadata.json")
    parser.add_argument("--checkpoint", default="artifacts/qat/best.pt")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data", default="data/training.f32")
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinker-root", default=os.environ.get("THINKER_ROOT"))
    parser.add_argument("--max-logit-mae", type=float, default=0.05)
    parser.add_argument("--min-logit-cosine", type=float, default=0.99)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if not args.thinker_root:
        parser.error("--thinker-root or THINKER_ROOT is required")
    thinker_root = Path(args.thinker_root).expanduser().resolve()
    sys.path.insert(0, str(thinker_root / "tools"))
    resource = resolve(args.resource)
    metadata_path = resolve(args.metadata)
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    dataset = RNNoiseFrameDataset(resolve(args.data))
    if args.sample_index is not None:
        sample_indices = [args.sample_index]
    else:
        if args.samples <= 0:
            parser.error("--samples must be positive")
        generator = torch.Generator().manual_seed(args.seed)
        shuffled = torch.randperm(len(dataset), generator=generator).tolist()
        validation_count = max(1, round(len(dataset) * args.validation_ratio))
        sample_indices = shuffled[: min(args.samples, validation_count)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_qat_model(resolve(args.checkpoint), resolve(args.config), device)
    logit_absolute_sum = 0.0
    gain_absolute_sum = 0.0
    element_count = 0
    cosine_sum = 0.0
    logit_max_abs = 0.0
    per_sample = []
    output_dtype = None
    output_shape = None
    for sample_index in sample_indices:
        features, _, _ = dataset[sample_index]
        raw_input = features.numpy().reshape(1, -1)
        input_int8 = quantize_floor_add(raw_input, float(metadata["input_scale"]))
        thinker_raw = run_resource(
            resource,
            thinker_root / "executor/bin/libthinker.so",
            [input_int8],
            args.verbose,
        )
        if thinker_raw.dtype != np.int8 or thinker_raw.shape != (1, 22):
            raise RuntimeError(
                f"unexpected Thinker output: shape={thinker_raw.shape}, dtype={thinker_raw.dtype}"
            )
        thinker_logits = thinker_raw.astype(np.float32) / float(metadata["output_scale"])
        thinker_gains = 1.0 / (1.0 + np.exp(-thinker_logits))
        with torch.no_grad():
            pytorch_logits = plain_tensor(
                model(features.unsqueeze(0).to(device))
            ).cpu().numpy()
        pytorch_gains = 1.0 / (1.0 + np.exp(-pytorch_logits))
        absolute = np.abs(thinker_logits - pytorch_logits)
        cosine = float(
            np.dot(thinker_logits.ravel(), pytorch_logits.ravel())
            / max(np.linalg.norm(thinker_logits) * np.linalg.norm(pytorch_logits), 1e-12)
        )
        cosine = min(1.0, max(-1.0, cosine))
        logit_absolute_sum += float(absolute.sum())
        gain_absolute_sum += float(np.abs(thinker_gains - pytorch_gains).sum())
        element_count += absolute.size
        cosine_sum += cosine
        logit_max_abs = max(logit_max_abs, float(absolute.max()))
        output_dtype = str(thinker_raw.dtype)
        output_shape = list(thinker_raw.shape)
        per_sample.append(
            {
                "index": sample_index,
                "logit_mae": float(absolute.mean()),
                "logit_max_abs": float(absolute.max()),
                "logit_cosine": cosine,
            }
        )
    logit_mae = logit_absolute_sum / element_count
    logit_cosine = cosine_sum / len(sample_indices)
    gain_mae = gain_absolute_sum / element_count
    accepted = logit_mae <= args.max_logit_mae and logit_cosine >= args.min_logit_cosine
    report = {
        "accepted": accepted,
        "sample_indices": sample_indices,
        "sample_count": len(sample_indices),
        "input_scale": metadata["input_scale"],
        "output_scale": metadata["output_scale"],
        "thinker_output_dtype": output_dtype,
        "thinker_output_shape": output_shape,
        "logit_mae": logit_mae,
        "logit_max_abs": logit_max_abs,
        "logit_cosine": logit_cosine,
        "gain_mae": gain_mae,
        "per_sample": per_sample,
        "thresholds": {
            "max_logit_mae": args.max_logit_mae,
            "min_logit_cosine": args.min_logit_cosine,
        },
    }
    report_path = PROJECT_DIR / "artifacts/thinker/validation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
