#!/usr/bin/env python3
"""Pack the exported ARCS Linger ONNX graph into a Thinker resource."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", default="artifacts/onnx/denoise_arcs.onnx")
    parser.add_argument("--output", default="artifacts/thinker/denoise_arcs.bin")
    parser.add_argument("--tpacker", default=None)
    args = parser.parse_args()
    onnx_path = resolve(args.onnx)
    output_path = resolve(args.output)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    tpacker = args.tpacker or shutil.which("tpacker")
    if not tpacker:
        raise FileNotFoundError("tpacker is not on PATH; activate the lnn3 environment")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        tpacker,
        "-g",
        str(onnx_path),
        "-p",
        "arcs",
        "-d",
        "False",
        "-r",
        "393216",
        "--dma_prefetch",
        "false",
        "-o",
        str(output_path),
    ]
    print("running:", " ".join(command))
    result = subprocess.run(command, cwd=PROJECT_DIR, text=True, capture_output=True)
    log = result.stdout + result.stderr
    (output_path.parent / "pack.log").write_text(log, encoding="utf-8")
    print(log)
    if result.returncode:
        raise SystemExit(result.returncode)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"tpacker did not produce a valid resource: {output_path}")
    print(f"Thinker resource: {output_path} ({output_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
