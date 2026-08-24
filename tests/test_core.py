from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from denoise_lnn.audio import (
    integrity_metrics,
    pcm_comparison,
    read_pcm16_mono,
    write_pcm16_mono,
)
from denoise_lnn.data import FRAME_DIM, RNNoiseFrameDataset, make_loaders
from denoise_lnn.host_dsp import FRAME_SIZE
from denoise_lnn.model import DenoiseMLP, parameter_count
from denoise_lnn.training import perceptual_gain_loss


class ModelTests(unittest.TestCase):
    def test_shape_and_parameter_count(self):
        model = DenoiseMLP()
        output = model(torch.zeros(3, 42))
        self.assertEqual(tuple(output.shape), (3, 22))
        self.assertEqual(parameter_count(model), 81920)

    def test_loss_is_finite_and_differentiable(self):
        model = DenoiseMLP()
        logits = model(torch.randn(4, 42))
        gains = torch.rand(4, 22)
        vad = torch.rand(4, 1)
        loss, predicted, target = perceptual_gain_loss(logits, gains, vad)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(predicted.shape, target.shape)
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))


class DatasetTests(unittest.TestCase):
    def test_dataset_layout_and_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.f32"
            records = np.zeros((10, FRAME_DIM), dtype=np.float32)
            records[:, 42:64] = 0.5
            records[:, 64] = 1.0
            records.tofile(path)
            dataset = RNNoiseFrameDataset(path)
            train, validation, split = make_loaders(dataset, 4, 0.2, 42)
            self.assertEqual(len(dataset), 10)
            self.assertEqual(split["train_frames"], 8)
            self.assertEqual(split["validation_frames"], 2)
            self.assertEqual(next(iter(train))[0].shape[-1], 42)
            self.assertEqual(next(iter(validation))[1].shape[-1], 22)


class AudioTests(unittest.TestCase):
    def test_pcm16_round_trip_and_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            samples = np.arange(-FRAME_SIZE // 2, FRAME_SIZE // 2, dtype=np.int16)
            write_pcm16_mono(path, samples, 48000)
            decoded, sample_rate = read_pcm16_mono(path)
            np.testing.assert_array_equal(decoded, samples)
            self.assertEqual(sample_rate, 48000)
            metrics = integrity_metrics(samples, decoded, sample_rate)
            self.assertEqual(metrics["samples"], FRAME_SIZE)
            self.assertAlmostEqual(metrics["input_output_cosine"], 1.0)
            self.assertAlmostEqual(metrics["rms_change_db"], 0.0)
            comparison = pcm_comparison(samples, decoded)
            self.assertAlmostEqual(comparison["cosine"], 1.0)
            self.assertEqual(comparison["mae_pcm"], 0.0)

    def test_rejects_wrong_sample_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            write_pcm16_mono(path, np.zeros(FRAME_SIZE, dtype=np.int16), 16000)
            with self.assertRaisesRegex(ValueError, "sample rate"):
                read_pcm16_mono(path)


if __name__ == "__main__":
    unittest.main()
