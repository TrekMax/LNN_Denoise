"""Build and load the host version of the waveform DSP chain."""

from __future__ import annotations

import ctypes
import re
import subprocess
from pathlib import Path


FRAME_SIZE = 480
FEATURES = 42
BANDS = 22


def _c_float_literal(value: float) -> str:
    text = f"{value:.9g}"
    if "." not in text and "e" not in text.lower():
        text += ".0"
    return text + "f"


def _required_sources(dsp_root: Path) -> list[Path]:
    return [
        dsp_root / "Src/denoise.c",
        dsp_root / "Src/kiss_fft.c",
        dsp_root / "Src/pitch.c",
        dsp_root / "Src/celt_lpc.c",
        dsp_root / "Inc/rnnoise.h",
        dsp_root / "Inc/kiss_fft.h",
    ]


def build_host_dsp(
    dsp_root: str | Path,
    build_dir: str | Path,
    project_dir: str | Path,
    input_scale: float,
    output_scale: float,
) -> Path:
    """Compile the embedded DSP source for x86 and bind inference via a callback.

    The generated copy replaces the embedded fixed quantization constants with
    scales exported by Linger. The source tree passed by the caller is never
    modified.
    """

    dsp_root = Path(dsp_root).expanduser().resolve()
    build_dir = Path(build_dir).expanduser().resolve()
    project_dir = Path(project_dir).expanduser().resolve()
    missing = [path for path in _required_sources(dsp_root) if not path.is_file()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"DSP source tree is incomplete:\n{formatted}")
    if input_scale <= 0 or output_scale <= 0:
        raise ValueError("input_scale and output_scale must be positive")

    source = (dsp_root / "Src/denoise.c").read_text(encoding="utf-8")
    input_pattern = re.compile(r"round\(features\[i\]\s*\*\s*4\)")
    output_pattern = re.compile(r"(net_out\[i\]\s*/\s*)4(\s*;)")
    source, input_replacements = input_pattern.subn(
        "floor(features[i] * HOST_INPUT_SCALE + 0.5f)", source
    )
    source, output_replacements = output_pattern.subn(
        r"\g<1>HOST_OUTPUT_SCALE\g<2>", source
    )
    if input_replacements != 1 or output_replacements != 1:
        raise RuntimeError(
            "unexpected DSP quantization source layout: "
            f"input replacements={input_replacements}, output replacements={output_replacements}"
        )

    build_dir.mkdir(parents=True, exist_ok=True)
    generated_source = build_dir / "denoise_host.c"
    library = build_dir / "libdenoise_host.so"
    generated_source.write_text(source, encoding="utf-8")

    command = [
        "gcc",
        "-shared",
        "-fPIC",
        "-O2",
        "-std=gnu11",
        "-DRNNOISE_BUILD",
        f"-DHOST_INPUT_SCALE={_c_float_literal(input_scale)}",
        f"-DHOST_OUTPUT_SCALE={_c_float_literal(output_scale)}",
        f"-I{project_dir / 'native/include'}",
        f"-I{dsp_root / 'Inc'}",
        str(generated_source),
        str(dsp_root / "Src/kiss_fft.c"),
        str(dsp_root / "Src/pitch.c"),
        str(dsp_root / "Src/celt_lpc.c"),
        str(project_dir / "native/host_bridge.c"),
        "-lm",
        "-o",
        str(library),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    (build_dir / "build.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(
            f"host DSP build failed with exit code {result.returncode}; "
            f"see {build_dir / 'build.log'}"
        )
    return library


class HostDsp:
    """ctypes wrapper around one stateful 480-sample DSP stream."""

    Callback = ctypes.CFUNCTYPE(
        None,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
    )

    def __init__(self, library: str | Path, callback: Callback):
        self._library = ctypes.CDLL(str(Path(library).resolve()))
        self._library.host_set_infer_callback.argtypes = [self.Callback]
        self._library.host_set_infer_callback.restype = None
        self._library.rnnoise_create.argtypes = [ctypes.c_void_p]
        self._library.rnnoise_create.restype = ctypes.c_void_p
        self._library.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        self._library.rnnoise_destroy.restype = None
        float_pointer = ctypes.POINTER(ctypes.c_float)
        self._library.rnnoise_process_frame.argtypes = [
            ctypes.c_void_p,
            float_pointer,
            float_pointer,
        ]
        self._library.rnnoise_process_frame.restype = ctypes.c_float
        self._callback = callback
        self._library.host_set_infer_callback(callback)
        self._state = self._library.rnnoise_create(None)
        if not self._state:
            raise MemoryError("rnnoise_create returned NULL")

    def process(self, frame):
        import numpy as np

        frame = np.ascontiguousarray(frame, dtype=np.float32)
        if frame.shape != (FRAME_SIZE,):
            raise ValueError(f"expected frame shape ({FRAME_SIZE},), got {frame.shape}")
        output = np.empty(FRAME_SIZE, dtype=np.float32)
        self._library.rnnoise_process_frame(
            self._state,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return output

    def close(self) -> None:
        if self._state:
            self._library.rnnoise_destroy(self._state)
            self._state = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
