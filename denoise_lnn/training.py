"""Shared loss, metrics, checkpoint, and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plain_tensor(value: torch.Tensor) -> torch.Tensor:
    try:
        from linger.quant.qtensor import QTensor, from_qtensor_to_tensor

        if isinstance(value, QTensor):
            return from_qtensor_to_tensor(value)
    except ImportError:
        pass
    return value


def target_gains(raw_gains: torch.Tensor) -> torch.Tensor:
    target = torch.clamp(raw_gains, min=0.0)
    return target * torch.tanh(5.0 * target).square()


def perceptual_gain_loss(
    logits: torch.Tensor,
    raw_gains: torch.Tensor,
    vad: torch.Tensor,
    gamma: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = plain_tensor(logits)
    predicted = torch.sigmoid(logits)
    target = target_gains(raw_gains)
    valid_mask = torch.clamp(raw_gains + 1.0, min=0.0, max=1.0)
    error = predicted.clamp_min(1e-8).pow(gamma) - target.clamp_min(1e-8).pow(gamma)
    loss = torch.mean((1.0 + vad) * valid_mask * error.square())
    return loss, predicted, target


class MetricAccumulator:
    def __init__(self) -> None:
        self.frames = 0
        self.loss_sum = 0.0
        self.absolute_error_sum = 0.0
        self.squared_error_sum = 0.0
        self.element_count = 0
        self.cosine_sum = 0.0

    def update(
        self,
        loss: torch.Tensor,
        predicted: torch.Tensor,
        target: torch.Tensor,
    ) -> None:
        frame_count = int(predicted.shape[0])
        error = predicted.detach() - target.detach()
        cosine = torch.nn.functional.cosine_similarity(predicted.detach(), target.detach(), dim=-1)
        self.frames += frame_count
        self.loss_sum += float(loss.detach().cpu()) * frame_count
        self.absolute_error_sum += float(error.abs().sum().cpu())
        self.squared_error_sum += float(error.square().sum().cpu())
        self.element_count += error.numel()
        self.cosine_sum += float(cosine.sum().cpu())

    def result(self) -> dict[str, float | int]:
        if not self.frames or not self.element_count:
            raise RuntimeError("no metric samples were accumulated")
        return {
            "frames": self.frames,
            "loss": self.loss_sum / self.frames,
            "gain_mae": self.absolute_error_sum / self.element_count,
            "gain_rmse": math.sqrt(self.squared_error_sum / self.element_count),
            "gain_cosine": self.cosine_sum / self.frames,
        }


def run_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gamma: float,
    weight_clip: float | None,
    teacher_model: nn.Module | None = None,
    distill_weight: float = 0.0,
    distill_cosine_weight: float = 0.0,
) -> dict[str, float | int]:
    training = optimizer is not None
    model.train(training)
    accumulator = MetricAccumulator()
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for features, raw_gains, vad in loader:
            features = features.to(device, non_blocking=True)
            raw_gains = raw_gains.to(device, non_blocking=True)
            vad = vad.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss, predicted, target = perceptual_gain_loss(logits, raw_gains, vad, gamma)
            if training and teacher_model is not None and (
                distill_weight > 0.0 or distill_cosine_weight > 0.0
            ):
                with torch.no_grad():
                    teacher_logits = plain_tensor(teacher_model(features))
                    teacher_gains = torch.sigmoid(teacher_logits)
                if distill_weight > 0.0:
                    loss = loss + distill_weight * torch.nn.functional.mse_loss(
                        predicted, teacher_gains
                    )
                if distill_cosine_weight > 0.0:
                    cosine = torch.nn.functional.cosine_similarity(
                        predicted, teacher_gains, dim=-1
                    )
                    loss = loss + distill_cosine_weight * (1.0 - cosine).mean()
            if training:
                loss.backward()
                optimizer.step()
                if weight_clip is not None:
                    with torch.no_grad():
                        for name, parameter in model.named_parameters():
                            if name.endswith("weight") and parameter.ndim >= 2:
                                parameter.clamp_(-weight_clip, weight_clip)
            accumulator.update(loss, predicted, target)
    return accumulator.result()


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def atomic_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, destination)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
