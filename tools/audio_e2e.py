#!/usr/bin/env python3
"""Run WAV -> DSP -> Thinker -> DSP -> WAV and create a listening report."""

from __future__ import annotations

import argparse
import ctypes
import html
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from denoise_lnn.audio import (  # noqa: E402
    integrity_metrics,
    pcm_comparison,
    read_pcm16_mono,
    write_pcm16_mono,
)
from denoise_lnn.host_dsp import BANDS, FEATURES, FRAME_SIZE, HostDsp, build_host_dsp  # noqa: E402
from denoise_lnn.thinker_runtime import ThinkerSession  # noqa: E402


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def render_image(wav_path: Path, output: Path, kind: str) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    if kind == "waveform":
        filter_graph = "showwavespic=s=1200x240:colors=0x22a6f2"
    elif kind == "spectrogram":
        filter_graph = "showspectrumpic=s=1200x400:legend=1:scale=log:color=intensity"
    else:
        raise ValueError(f"unknown image kind: {kind}")
    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-lavfi",
            filter_graph,
            "-frames:v",
            "1",
            str(output),
        ],
        text=True,
        capture_output=True,
    )
    return result.returncode == 0 and output.is_file()


def write_listening_report(output_dir: Path, report: dict, images: list[str]) -> None:
    metrics = report["audio"]
    rows = [
        ("时长", f"{metrics['duration_seconds']:.3f} s"),
        ("输入 RMS", f"{metrics['input_rms_dbfs']:.2f} dBFS"),
        ("输出 RMS", f"{metrics['output_rms_dbfs']:.2f} dBFS"),
        ("RMS 变化", f"{metrics['rms_change_db']:.2f} dB"),
        ("输出峰值", f"{metrics['output_peak_dbfs']:.2f} dBFS"),
        ("输出削波样本", str(metrics["output_clipped_samples"])),
        ("10 ms 延迟对齐余弦相似度", f"{metrics['delay_aligned_cosine']:.4f}"),
        ("有效 Thinker 帧", str(report["runtime"]["inferred_frames"])),
        ("实时系数", f"{report['runtime']['realtime_factor']:.3f} x"),
    ]
    if report.get("reference"):
        rows.extend(
            [
                ("PC/参考输出余弦相似度", f"{report['reference']['cosine']:.4f}"),
                ("PC/参考输出 MAE", f"{report['reference']['mae_pcm']:.2f} PCM"),
            ]
        )
    row_html = "\n".join(
        f"<tr><th>{html.escape(label)}</th><td>{html.escape(value)}</td></tr>"
        for label, value in rows
    )
    image_html = "\n".join(
        f'<figure><img src="{html.escape(name)}" alt="{html.escape(name)}"></figure>'
        for name in images
    )
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Denoise LNN 输入/输出音频对比</title>
<style>
body {{ max-width: 1080px; margin: 2rem auto; padding: 0 1rem; color: #e8eef4;
       background: #0c141d; font: 16px/1.6 system-ui, sans-serif; }}
h1, h2 {{ color: #7dd3fc; }} section {{ margin: 1.5rem 0; padding: 1rem 1.25rem;
       background: #142230; border-radius: 12px; }} audio {{ width: 100%; }}
table {{ border-collapse: collapse; }} th, td {{ padding: .4rem 1rem; text-align: left;
       border-bottom: 1px solid #33485c; }} img {{ width: 100%; border-radius: 8px; }}
.ok {{ color: #86efac; }} .note {{ color: #fcd34d; }}
</style>
</head>
<body>
<h1>Denoise LNN 完整链路音频对比</h1>
<p class="ok">链路完整性验收：{'PASS' if report['accepted'] else 'FAIL'}</p>
<section><h2>输入：带噪音频</h2><audio controls preload="metadata" src="input.wav"></audio></section>
<section><h2>输出：Thinker 量化模型降噪</h2><audio controls preload="metadata" src="output_denoised.wav"></audio></section>
{'<section><h2>已知参考输出</h2><audio controls preload="metadata" src="reference.wav"></audio></section>' if report.get('reference') else ''}
<section><h2>完整性指标</h2><table>{row_html}</table>
<p class="note">当前输入没有配套 clean 真值，这些数值用于链路、音量和削波检查，不代表 PESQ/STOI 产品效果结论。</p></section>
<section><h2>波形与频谱</h2>{image_html}</section>
</body></html>
"""
    (output_dir / "comparison.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="48 kHz mono PCM16 WAV")
    parser.add_argument("--dsp-root", required=True, help="DSP source tree containing Src/ and Inc/")
    parser.add_argument("--thinker-root", required=True)
    parser.add_argument("--resource", default="artifacts/thinker/denoise_arcs.bin")
    parser.add_argument("--metadata", default="artifacts/onnx/metadata.json")
    parser.add_argument("--output-dir", default="artifacts/audio")
    parser.add_argument("--reference-output", default=None, help="optional PCM WAV for PC/runtime comparison")
    parser.add_argument("--min-reference-cosine", type=float, default=0.95)
    parser.add_argument("--verbose-thinker", action="store_true")
    args = parser.parse_args()

    input_path = resolve(args.input)
    output_dir = resolve(args.output_dir)
    resource = resolve(args.resource)
    metadata_path = resolve(args.metadata)
    dsp_root = Path(args.dsp_root).expanduser().resolve()
    thinker_root = Path(args.thinker_root).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"input WAV not found: {input_path}")
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)
    input_scale = float(metadata["input_scale"])
    output_scale = float(metadata["output_scale"])
    output_dir.mkdir(parents=True, exist_ok=True)
    library = build_host_dsp(
        dsp_root,
        output_dir / "native",
        PROJECT_DIR,
        input_scale,
        output_scale,
    )
    input_pcm, sample_rate = read_pcm16_mono(input_path)
    padded_samples = ((input_pcm.size + FRAME_SIZE - 1) // FRAME_SIZE) * FRAME_SIZE
    padded = np.zeros(padded_samples, dtype=np.float32)
    padded[: input_pcm.size] = input_pcm.astype(np.float32)
    output_float = np.empty_like(padded)
    callback_errors: list[BaseException] = []
    runtime_stats = {
        "inferred_frames": 0,
        "silent_frames": 0,
        "input_saturated_values": 0,
        "output_saturated_values": 0,
    }

    with ThinkerSession(thinker_root, resource, args.verbose_thinker) as thinker:
        def infer_callback(input_pointer, output_pointer) -> None:
            try:
                network_input = np.ctypeslib.as_array(input_pointer, shape=(FEATURES,)).copy()
                network_input = network_input.reshape(1, FEATURES)
                network_output = thinker.infer(network_input)
                np.ctypeslib.as_array(output_pointer, shape=(BANDS,))[:] = network_output[0]
                runtime_stats["inferred_frames"] += 1
                runtime_stats["input_saturated_values"] += int(
                    np.count_nonzero((network_input == -128) | (network_input == 127))
                )
                runtime_stats["output_saturated_values"] += int(
                    np.count_nonzero((network_output == -128) | (network_output == 127))
                )
            except BaseException as error:
                callback_errors.append(error)
                ctypes.memset(output_pointer, 0, BANDS)

        callback = HostDsp.Callback(infer_callback)
        started = time.perf_counter()
        with HostDsp(library, callback) as dsp:
            for offset in range(0, padded_samples, FRAME_SIZE):
                before = runtime_stats["inferred_frames"]
                output_float[offset : offset + FRAME_SIZE] = dsp.process(
                    padded[offset : offset + FRAME_SIZE]
                )
                if callback_errors:
                    raise RuntimeError("Thinker callback failed") from callback_errors[0]
                if runtime_stats["inferred_frames"] == before:
                    runtime_stats["silent_frames"] += 1
        elapsed = time.perf_counter() - started

    unclipped = output_float[: input_pcm.size]
    finite = bool(np.all(np.isfinite(unclipped)))
    if not finite:
        raise RuntimeError("DSP output contains NaN or Inf")
    clipped_float_count = int(np.count_nonzero((unclipped < -32768.0) | (unclipped > 32767.0)))
    output_pcm = np.clip(np.rint(unclipped), -32768, 32767).astype(np.int16)
    input_copy = output_dir / "input.wav"
    output_wav = output_dir / "output_denoised.wav"
    shutil.copyfile(input_path, input_copy)
    write_pcm16_mono(output_wav, output_pcm, sample_rate)

    audio_metrics = integrity_metrics(input_pcm, output_pcm, sample_rate)
    if input_pcm.size > FRAME_SIZE:
        audio_metrics["algorithmic_delay_samples"] = FRAME_SIZE
        audio_metrics["delay_aligned_cosine"] = pcm_comparison(
            input_pcm[:-FRAME_SIZE], output_pcm[FRAME_SIZE:]
        )["cosine"]
    else:
        audio_metrics["algorithmic_delay_samples"] = 0
        audio_metrics["delay_aligned_cosine"] = audio_metrics["input_output_cosine"]
    duration = input_pcm.size / sample_rate
    runtime_stats.update(
        {
            "total_frames": padded_samples // FRAME_SIZE,
            "processing_seconds": elapsed,
            "realtime_factor": elapsed / duration,
            "throughput_realtime_multiple": duration / max(elapsed, 1e-12),
            "pre_clip_out_of_range_samples": clipped_float_count,
        }
    )
    total_input_values = runtime_stats["inferred_frames"] * FEATURES
    total_output_values = runtime_stats["inferred_frames"] * BANDS
    runtime_stats["input_saturation_ratio"] = (
        runtime_stats["input_saturated_values"] / max(total_input_values, 1)
    )
    runtime_stats["output_saturation_ratio"] = (
        runtime_stats["output_saturated_values"] / max(total_output_values, 1)
    )
    reference_metrics = None
    if args.reference_output:
        reference_path = resolve(args.reference_output)
        reference_pcm, reference_rate = read_pcm16_mono(reference_path)
        if reference_rate != sample_rate:
            raise ValueError(
                f"reference sample rate mismatch: {reference_rate} != {sample_rate}"
            )
        reference_metrics = pcm_comparison(reference_pcm, output_pcm)
        shutil.copyfile(reference_path, output_dir / "reference.wav")
    accepted = (
        finite
        and output_pcm.size == input_pcm.size
        and runtime_stats["inferred_frames"] > 0
        and audio_metrics["output_rms_dbfs"] > -70.0
        and clipped_float_count == 0
        and (
            reference_metrics is None
            or reference_metrics["cosine"] >= args.min_reference_cosine
        )
    )
    report = {
        "accepted": accepted,
        "chain": [
            "PCM16 WAV",
            "480-sample DSP frame",
            "42-dimension int8 feature",
            "x86 Thinker int8 inference",
            "22-band sigmoid gain",
            "pitch filter and spectral reconstruction",
            "PCM16 WAV",
        ],
        "model": {
            "resource": resource.name,
            "input_scale": input_scale,
            "output_scale": output_scale,
        },
        "audio": audio_metrics,
        "runtime": runtime_stats,
        "reference": reference_metrics,
        "acceptance": {
            "same_sample_count": output_pcm.size == input_pcm.size,
            "finite_output": finite,
            "thinker_inference_executed": runtime_stats["inferred_frames"] > 0,
            "output_rms_above_minus_70_dbfs": audio_metrics["output_rms_dbfs"] > -70.0,
            "no_pre_clip_out_of_range_samples": clipped_float_count == 0,
            "reference_cosine_at_least_threshold": (
                None
                if reference_metrics is None
                else reference_metrics["cosine"] >= args.min_reference_cosine
            ),
        },
        "limitations": [
            "No paired clean reference is available, so PESQ, STOI and SI-SDR are not reported.",
            "Integrity acceptance confirms the complete runtime path, not product-level denoising quality.",
        ],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    images = []
    for stem, wav in (("input", input_copy), ("output", output_wav)):
        for kind in ("waveform", "spectrogram"):
            name = f"{stem}_{kind}.png"
            if render_image(wav, output_dir / name, kind):
                images.append(name)
    write_listening_report(output_dir, report, images)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"input audio:  {input_copy}")
    print(f"output audio: {output_wav}")
    print(f"comparison:   {output_dir / 'comparison.html'}")
    if not accepted:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
