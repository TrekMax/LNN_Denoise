from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from denoise_lnn.data import FRAME_DIM, RNNoiseFrameDataset, make_loaders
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


if __name__ == "__main__":
    unittest.main()
