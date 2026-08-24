"""Linger checkpoint loading and ONNX quantization metadata helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch

from .model import DenoiseMLP


def checkpoint_state(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def load_qat_model(
    checkpoint_path: str | Path,
    config_path: str | Path,
    device: torch.device,
) -> DenoiseMLP:
    import linger

    model = DenoiseMLP().to(device)
    model = linger.init(model, config_file=str(Path(config_path).resolve()))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint_state(checkpoint), strict=True)
    model.eval()
    return model


def attribute_float(node: onnx.NodeProto, name: str) -> float:
    for attribute in node.attribute:
        if attribute.name == name:
            return float(onnx.helper.get_attribute_value(attribute))
    raise KeyError(f"node {node.op_type} has no {name!r} attribute")


def onnx_io_scales(path: str | Path) -> tuple[float, float]:
    model = onnx.load(path)
    quant_nodes = [node for node in model.graph.node if node.op_type == "Quant"]
    dequant_nodes = [node for node in model.graph.node if node.op_type == "Dequant"]
    if not quant_nodes or not dequant_nodes:
        raise ValueError("expected exported graph to contain input Quant and output Dequant nodes")
    return attribute_float(quant_nodes[0], "scale_x"), attribute_float(dequant_nodes[-1], "scale_o")


def quantize_floor_add(value: np.ndarray, scale: float) -> np.ndarray:
    quantized = np.floor(value.astype(np.float64) * scale + 0.5)
    return np.clip(quantized, -128, 127).astype(np.int8)
