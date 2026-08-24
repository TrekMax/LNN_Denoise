"""PCM WAV helpers and objective integrity metrics."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np


EXPECTED_SAMPLE_RATE = 48_000


def read_pcm16_mono(path: str | Path) -> tuple[np.ndarray, int]:
    path = Path(path)
    with wave.open(str(path), "rb") as stream:
        channels = stream.getnchannels()
        sample_width = stream.getsampwidth()
        sample_rate = stream.getframerate()
        compression = stream.getcomptype()
        frames = stream.getnframes()
        payload = stream.readframes(frames)
    if channels != 1 or sample_width != 2 or compression != "NONE":
        raise ValueError(
            "input must be uncompressed mono PCM16 WAV; "
            f"channels={channels}, sample_width={sample_width}, compression={compression}"
        )
    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(f"input sample rate must be {EXPECTED_SAMPLE_RATE}, got {sample_rate}")
    samples = np.frombuffer(payload, dtype="<i2").copy()
    if samples.size != frames:
        raise ValueError(f"WAV frame count mismatch: header={frames}, decoded={samples.size}")
    return samples, sample_rate


def write_pcm16_mono(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.ascontiguousarray(samples, dtype="<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(samples.tobytes())


def _dbfs(value: float) -> float:
    return 20.0 * math.log10(max(value / 32768.0, 1e-12))


def integrity_metrics(input_pcm: np.ndarray, output_pcm: np.ndarray, sample_rate: int) -> dict:
    if input_pcm.shape != output_pcm.shape:
        raise ValueError(f"PCM shape mismatch: {input_pcm.shape} != {output_pcm.shape}")
    input_float = input_pcm.astype(np.float64)
    output_float = output_pcm.astype(np.float64)
    difference = output_float - input_float
    input_rms = float(np.sqrt(np.mean(input_float**2)))
    output_rms = float(np.sqrt(np.mean(output_float**2)))
    difference_rms = float(np.sqrt(np.mean(difference**2)))
    denominator = max(float(np.linalg.norm(input_float) * np.linalg.norm(output_float)), 1e-12)
    correlation = float(np.dot(input_float, output_float) / denominator)
    return {
        "sample_rate_hz": sample_rate,
        "channels": 1,
        "sample_width_bits": 16,
        "samples": int(input_pcm.size),
        "duration_seconds": float(input_pcm.size / sample_rate),
        "input_rms_dbfs": _dbfs(input_rms),
        "output_rms_dbfs": _dbfs(output_rms),
        "rms_change_db": 20.0 * math.log10(max(output_rms, 1e-12) / max(input_rms, 1e-12)),
        "input_peak_dbfs": _dbfs(float(np.max(np.abs(input_float)))),
        "output_peak_dbfs": _dbfs(float(np.max(np.abs(output_float)))),
        "difference_rms_dbfs": _dbfs(difference_rms),
        "input_output_cosine": max(-1.0, min(1.0, correlation)),
        "output_clipped_samples": int(np.count_nonzero(np.abs(output_pcm.astype(np.int32)) >= 32767)),
        "output_zero_samples": int(np.count_nonzero(output_pcm == 0)),
    }


def pcm_comparison(reference_pcm: np.ndarray, actual_pcm: np.ndarray) -> dict:
    if reference_pcm.shape != actual_pcm.shape:
        raise ValueError(f"PCM shape mismatch: {reference_pcm.shape} != {actual_pcm.shape}")
    reference = reference_pcm.astype(np.float64)
    actual = actual_pcm.astype(np.float64)
    difference = actual - reference
    denominator = max(float(np.linalg.norm(reference) * np.linalg.norm(actual)), 1e-12)
    return {
        "cosine": max(-1.0, min(1.0, float(np.dot(reference, actual) / denominator))),
        "mae_pcm": float(np.mean(np.abs(difference))),
        "rmse_pcm": float(np.sqrt(np.mean(difference**2))),
        "max_abs_pcm": float(np.max(np.abs(difference))),
        "exact_sample_ratio": float(np.mean(reference_pcm == actual_pcm)),
    }
