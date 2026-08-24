"""Persistent x86 Thinker session for frame-by-frame audio processing."""

from __future__ import annotations

import contextlib
import ctypes
import io
import sys
from pathlib import Path

import numpy as np


class ThinkerSession:
    """Load a resource once and reuse its executor for every audio frame."""

    def __init__(
        self,
        thinker_root: str | Path,
        resource: str | Path,
        verbose: bool = False,
    ):
        thinker_root = Path(thinker_root).expanduser().resolve()
        resource = Path(resource).expanduser().resolve()
        tools_dir = thinker_root / "tools"
        library = thinker_root / "executor/bin/libthinker.so"
        if not tools_dir.is_dir() or not library.is_file():
            raise FileNotFoundError(f"invalid Thinker root: {thinker_root}")
        if not resource.is_file():
            raise FileNotFoundError(f"Thinker resource not found: {resource}")
        sys.path.insert(0, str(tools_dir))
        from tvalidator.thinker_bind import DTYPE_TO_NP, dtype_bytes, tData
        from tvalidator.thinker_runner import ThinkerRunner

        self._t_data = tData
        self._dtype_to_np = DTYPE_TO_NP
        self._dtype_bytes = dtype_bytes
        self._runner = None
        stream = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        try:
            with stream:
                runner = ThinkerRunner(str(library), platform="arcs", dynamic_shape=False)
                if runner.lib is None or not runner.load_model(thinker_res_path=str(resource)):
                    raise RuntimeError(f"failed to load Thinker resource: {resource}")
                runner.run([np.zeros((1, 42), dtype=np.int8)])
            self._runner = runner
        except Exception:
            if "runner" in locals() and runner.lib is not None:
                runner.finalize()
            raise

    def infer(self, input_array: np.ndarray) -> np.ndarray:
        runner = self._runner
        if runner is None:
            raise RuntimeError("Thinker session is closed")
        input_array = np.ascontiguousarray(input_array)
        if input_array.shape != (1, 42) or input_array.dtype != np.int8:
            raise ValueError(
                f"expected Thinker input shape=(1, 42), dtype=int8; "
                f"got shape={input_array.shape}, dtype={input_array.dtype}"
            )
        input_info = self._t_data()
        result = runner.lib.tGetInputInfo(runner.exec_hdl, 0, ctypes.byref(input_info))
        if result != 0:
            raise RuntimeError(f"tGetInputInfo failed: {result}")
        input_info.dptr_ = input_array.ctypes.data_as(ctypes.c_void_p)
        result = runner.lib.tSetInput(runner.exec_hdl, 0, ctypes.byref(input_info))
        if result != 0:
            raise RuntimeError(f"tSetInput failed: {result}")
        result = runner.lib.tForward(runner.exec_hdl)
        if result != 0:
            raise RuntimeError(f"tForward failed: {result}")

        output_info = self._t_data()
        result = runner.lib.tGetOutput(runner.exec_hdl, 0, ctypes.byref(output_info))
        if result != 0:
            raise RuntimeError(f"tGetOutput failed: {result}")
        dimensions = [
            int(output_info.shape_.dims_[index])
            for index in range(output_info.shape_.ndim_)
            if output_info.shape_.dims_[index] > 0
        ]
        elements = int(np.prod(dimensions))
        np_dtype = self._dtype_to_np.get(output_info.dtype_)
        if np_dtype is None:
            raise TypeError(f"unsupported Thinker output dtype id: {output_info.dtype_}")
        byte_count = elements * self._dtype_bytes(output_info.dtype_)
        raw = ctypes.string_at(output_info.dptr_, byte_count)
        output = np.frombuffer(raw, dtype=np_dtype).copy().reshape(dimensions)
        if output.shape != (1, 22) or output.dtype != np.int8:
            raise RuntimeError(
                f"unexpected Thinker output shape={output.shape}, dtype={output.dtype}"
            )
        return output

    def close(self) -> None:
        runner = self._runner
        if runner is None:
            return
        if runner.exec_hdl is not None:
            runner.lib.tReleaseExecutor(runner.exec_hdl)
        if runner.model_hdl is not None:
            runner.lib.tModelFini(runner.model_hdl)
        runner.finalize()
        self._runner = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
