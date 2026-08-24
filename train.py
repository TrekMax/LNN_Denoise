#!/usr/bin/env python3
"""Run float training and/or Linger quantization-aware training."""

from __future__ import annotations

import argparse
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from denoise_lnn.data import RNNoiseFrameDataset, make_loaders
from denoise_lnn.model import DenoiseMLP, parameter_count
from denoise_lnn.training import atomic_json, cpu_state_dict, run_epoch, seed_everything, sha256


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("float", "qat", "all"), default="all")
    parser.add_argument("--data", default="data/training.f32")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--float-checkpoint", default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--qat-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--qat-learning-rate", type=float, default=5e-5)
    parser.add_argument("--qat-distill-weight", type=float, default=10.0)
    parser.add_argument("--qat-distill-cosine-weight", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--weight-clip", type=float, default=0.125)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    return parser.parse_args()


def resolve(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_DIR / candidate).resolve()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(name)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    stage: str,
    epoch: int,
    metrics: dict,
    arguments: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": cpu_state_dict(model),
            "stage": stage,
            "epoch": epoch,
            "metrics": metrics,
            "architecture": {"input_dim": 42, "hidden_dim": 256, "output_dim": 22, "bias": False},
            "arguments": vars(arguments),
        },
        path,
    )


def train_stage(
    model: torch.nn.Module,
    stage: str,
    epochs: int,
    learning_rate: float,
    train_loader,
    validation_loader,
    device: torch.device,
    output_dir: Path,
    args: argparse.Namespace,
    teacher_model: torch.nn.Module | None = None,
    distill_weight: float = 0.0,
    distill_cosine_weight: float = 0.0,
) -> tuple[Path, list[dict]]:
    if epochs <= 0:
        raise ValueError(f"{stage} epochs must be positive")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.8, 0.98),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: 1.0 / (1.0 + 5e-5 * step)
    )
    stage_dir = output_dir / stage
    best_path = stage_dir / "best.pt"
    last_path = stage_dir / "last.pt"
    history: list[dict] = []
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            args.gamma,
            args.weight_clip,
            teacher_model,
            distill_weight,
            distill_cosine_weight,
        )
        scheduler.step()
        validation_metrics = run_epoch(
            model, validation_loader, device, None, args.gamma, None
        )
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        save_checkpoint(last_path, model, stage, epoch, validation_metrics, args)
        if validation_metrics["loss"] < best_loss:
            best_loss = float(validation_metrics["loss"])
            save_checkpoint(best_path, model, stage, epoch, validation_metrics, args)
        atomic_json(stage_dir / "history.json", history)
        print(
            f"[{stage}] epoch {epoch:03d}/{epochs:03d} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"val_loss={validation_metrics['loss']:.6f} "
            f"val_mae={validation_metrics['gain_mae']:.6f} "
            f"val_cos={validation_metrics['gain_cosine']:.6f}"
        )
    return best_path, history


def load_float_model(checkpoint_path: Path, device: torch.device) -> DenoiseMLP:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model = DenoiseMLP().to(device)
    model.load_state_dict(state, strict=True)
    return model


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    data_path = resolve(args.data)
    output_dir = resolve(args.output)
    config_path = resolve(args.config)
    dataset = RNNoiseFrameDataset(data_path)
    train_loader, validation_loader, split = make_loaders(
        dataset, args.batch_size, args.validation_ratio, args.seed
    )
    print(f"device={device}; model_parameters={parameter_count(DenoiseMLP())}")
    print(f"dataset={dataset.summary()}")
    print(f"split={split}")
    run_metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "data": str(data_path),
        "data_sha256": sha256(data_path),
        "dataset": vars(dataset.summary()),
        "split": split,
        "arguments": vars(args),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "run.json", run_metadata)

    float_best: Path | None = None
    if args.stage in ("float", "all"):
        float_model = DenoiseMLP().to(device)
        float_best, _ = train_stage(
            float_model,
            "float",
            args.epochs,
            args.learning_rate,
            train_loader,
            validation_loader,
            device,
            output_dir,
            args,
        )

    if args.stage in ("qat", "all"):
        if device.type != "cuda":
            raise RuntimeError("Linger QAT for this project requires CUDA")
        if float_best is None:
            float_best = resolve(args.float_checkpoint) if args.float_checkpoint else output_dir / "float" / "best.pt"
        if not float_best.is_file():
            raise FileNotFoundError(f"float checkpoint not found: {float_best}")
        teacher_model = load_float_model(float_best, device)
        teacher_model.eval()
        float_model = load_float_model(float_best, device)
        import linger

        print(f"initializing Linger {linger.__version__} with {config_path}")
        qat_model = linger.init(float_model, config_file=str(config_path))
        # Populate MOM observers before the first optimizer update.
        qat_model.train()
        with torch.no_grad():
            for batch_index, (features, _, _) in enumerate(train_loader):
                qat_model(features.to(device, non_blocking=True))
                if batch_index >= 7:
                    break
        train_stage(
            qat_model,
            "qat",
            args.qat_epochs,
            args.qat_learning_rate,
            train_loader,
            validation_loader,
            device,
            output_dir,
            args,
            teacher_model,
            args.qat_distill_weight,
            args.qat_distill_cosine_weight,
        )


if __name__ == "__main__":
    main()
