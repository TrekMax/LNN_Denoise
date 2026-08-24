#!/usr/bin/env python3
"""Evaluate target accuracy and float/QAT consistency on the validation split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from denoise_lnn.data import RNNoiseFrameDataset, make_loaders  # noqa: E402
from denoise_lnn.model import DenoiseMLP  # noqa: E402
from denoise_lnn.quantization import load_qat_model  # noqa: E402
from denoise_lnn.training import MetricAccumulator, perceptual_gain_loss, plain_tensor  # noqa: E402


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def load_float_model(path: Path, device: torch.device) -> DenoiseMLP:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = DenoiseMLP().to(device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/training.f32")
    parser.add_argument("--float-checkpoint", default="artifacts/float/best.pt")
    parser.add_argument("--qat-checkpoint", default="artifacts/qat/best.pt")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--max-qat-loss-ratio", type=float, default=1.10)
    parser.add_argument("--max-float-qat-gain-mae", type=float, default=0.03)
    parser.add_argument("--min-float-qat-gain-cosine", type=float, default=0.99)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = RNNoiseFrameDataset(resolve(args.data))
    _, validation_loader, split = make_loaders(
        dataset, args.batch_size, args.validation_ratio, args.seed
    )
    float_model = load_float_model(resolve(args.float_checkpoint), device)
    qat_model = load_qat_model(resolve(args.qat_checkpoint), resolve(args.config), device)
    float_metrics = MetricAccumulator()
    qat_metrics = MetricAccumulator()
    parity_absolute = 0.0
    parity_cosine = 0.0
    parity_elements = 0
    parity_frames = 0
    with torch.no_grad():
        for features, raw_gains, vad in validation_loader:
            features = features.to(device)
            raw_gains = raw_gains.to(device)
            vad = vad.to(device)
            float_logits = float_model(features)
            qat_logits = plain_tensor(qat_model(features))
            float_loss, float_gains, target = perceptual_gain_loss(
                float_logits, raw_gains, vad, args.gamma
            )
            qat_loss, qat_gains, _ = perceptual_gain_loss(qat_logits, raw_gains, vad, args.gamma)
            float_metrics.update(float_loss, float_gains, target)
            qat_metrics.update(qat_loss, qat_gains, target)
            difference = (float_gains - qat_gains).abs()
            cosine = torch.nn.functional.cosine_similarity(float_gains, qat_gains, dim=-1)
            parity_absolute += float(difference.sum().cpu())
            parity_elements += difference.numel()
            parity_cosine += float(cosine.sum().cpu())
            parity_frames += int(features.shape[0])
    float_result = float_metrics.result()
    qat_result = qat_metrics.result()
    loss_ratio = float(qat_result["loss"]) / max(float(float_result["loss"]), 1e-12)
    gain_mae = parity_absolute / parity_elements
    gain_cosine = parity_cosine / parity_frames
    accepted = (
        loss_ratio <= args.max_qat_loss_ratio
        and gain_mae <= args.max_float_qat_gain_mae
        and gain_cosine >= args.min_float_qat_gain_cosine
    )
    report = {
        "accepted": accepted,
        "split": split,
        "float": float_result,
        "qat": qat_result,
        "float_qat": {
            "validation_loss_ratio": loss_ratio,
            "gain_mae": gain_mae,
            "gain_cosine": gain_cosine,
        },
        "thresholds": {
            "max_qat_loss_ratio": args.max_qat_loss_ratio,
            "max_float_qat_gain_mae": args.max_float_qat_gain_mae,
            "min_float_qat_gain_cosine": args.min_float_qat_gain_cosine,
        },
    }
    report_path = PROJECT_DIR / "artifacts/evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
