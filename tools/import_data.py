#!/usr/bin/env python3
"""Import and validate a 65-float-per-frame denoising feature file."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from denoise_lnn.data import RNNoiseFrameDataset  # noqa: E402
from denoise_lnn.training import sha256  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=os.environ.get("DENOISE_SOURCE_DATA"))
    parser.add_argument("--output", default=str(PROJECT_DIR / "data/training.f32"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.force:
        existing = RNNoiseFrameDataset(output)
        print(f"dataset already exists: {existing.summary()}")
        return
    if not args.source:
        parser.error("--source or DENOISE_SOURCE_DATA is required when output does not exist")
    source = Path(args.source).expanduser().resolve()
    RNNoiseFrameDataset(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    imported = RNNoiseFrameDataset(output)
    provenance = {
        "source": str(source),
        "source_sha256": sha256(source),
        "output": str(output),
        "output_sha256": sha256(output),
        "summary": vars(imported.summary()),
    }
    with (output.parent / "provenance.json").open("w", encoding="utf-8") as stream:
        json.dump(provenance, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"imported: {imported.summary()}")


if __name__ == "__main__":
    main()
