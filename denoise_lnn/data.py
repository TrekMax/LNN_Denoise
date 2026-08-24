"""Reader and deterministic split helpers for RNNoise ``training.f32`` files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


FEATURE_DIM = 42
GAIN_DIM = 22
VAD_DIM = 1
FRAME_DIM = FEATURE_DIM + GAIN_DIM + VAD_DIM


@dataclass(frozen=True)
class DatasetSummary:
    path: str
    frames: int
    feature_min: float
    feature_max: float
    gain_min: float
    gain_max: float
    vad_min: float
    vad_max: float


class RNNoiseFrameDataset(Dataset):
    """Expose every 65-float record as one stateless MLP training frame."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"feature file does not exist: {self.path}")
        byte_size = self.path.stat().st_size
        frame_bytes = FRAME_DIM * np.dtype(np.float32).itemsize
        if byte_size == 0 or byte_size % frame_bytes:
            raise ValueError(
                f"{self.path} has {byte_size} bytes; expected a non-empty multiple "
                f"of {frame_bytes} bytes ({FRAME_DIM} float32 values per frame)"
            )
        self._records = np.memmap(self.path, dtype=np.float32, mode="r").reshape(-1, FRAME_DIM)
        if not np.isfinite(self._records).all():
            raise ValueError(f"dataset contains NaN or Inf: {self.path}")

    def __len__(self) -> int:
        return int(self._records.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self._records[index]
        features = torch.from_numpy(record[:FEATURE_DIM].copy())
        gains = torch.from_numpy(record[FEATURE_DIM : FEATURE_DIM + GAIN_DIM].copy())
        vad = torch.from_numpy(record[-VAD_DIM:].copy())
        return features, gains, vad

    def summary(self) -> DatasetSummary:
        features = self._records[:, :FEATURE_DIM]
        gains = self._records[:, FEATURE_DIM : FEATURE_DIM + GAIN_DIM]
        vad = self._records[:, -VAD_DIM:]
        return DatasetSummary(
            path=str(self.path),
            frames=len(self),
            feature_min=float(features.min()),
            feature_max=float(features.max()),
            gain_min=float(gains.min()),
            gain_max=float(gains.max()),
            vad_min=float(vad.min()),
            vad_max=float(vad.max()),
        )


def make_loaders(
    dataset: RNNoiseFrameDataset,
    batch_size: int,
    validation_ratio: float,
    seed: int,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    if len(dataset) < 2:
        raise ValueError("at least two frames are required for train/validation splitting")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    validation_count = max(1, round(len(dataset) * validation_ratio))
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count:]
    effective_batch = min(batch_size, len(train_indices))

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=effective_batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
        num_workers=0,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=min(batch_size, len(validation_indices)),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    return train_loader, validation_loader, {
        "total_frames": len(dataset),
        "train_frames": len(train_indices),
        "validation_frames": len(validation_indices),
        "batch_size": effective_batch,
    }
