"""Compare the research and preserved legacy codecs on one real image."""

from __future__ import annotations

import argparse
import ast
import bisect
import ctypes
import io
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from bitarray import bitarray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compression import engine, legacy_engine
from compression.metrics import calculate_metrics

try:
    import imagecodecs
except ImportError:
    imagecodecs = None


def _working_set() -> tuple[int, int]:
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        process = ctypes.WinDLL("kernel32").GetCurrentProcess()
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        get_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        get_info.restype = ctypes.c_int
        if not get_info(process, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)

    import resource

    current = Path("/proc/self/status")
    if current.exists():
        for line in current.read_text(encoding="ascii").splitlines():
            if line.startswith("VmRSS:"):
                current_bytes = int(line.split()[1]) * 1024
                break
        else:
            current_bytes = 0
    else:
        current_bytes = 0
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform != "darwin":
        peak *= 1024
    return current_bytes, peak


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode in {"I", "I;16", "I;16B", "I;16L", "F"}:
            raise ValueError("Benchmark input must use 8-bit samples.")
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def _load_original_streamlit_codec() -> dict[str, Any]:
    """Load only the archived codec definitions, without importing Streamlit UI."""
    source_path = Path(__file__).resolve().parents[1] / "legacy" / "streamlit_app.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    selected_names = {
        "RangeEncoder",
        "RangeDecoder",
        "predict_pixel_weighted",
        "context_for_pixel",
        "rgb_to_ycocg_uint16",
        "ycocg_to_rgb_uint8",
        "compress_channel_contextual",
        "decompress_channel_contextual",
    }
    constants = {"FULL", "HALF", "QUARTER", "THREE_QUARTER", "SCALE"}
    definitions = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in selected_names:
            definitions.append(node)
        elif isinstance(node, ast.Assign):
            assigned = set()
            for target in node.targets:
                targets = target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]
                assigned.update(item.id for item in targets if isinstance(item, ast.Name))
            if assigned & constants:
                definitions.append(node)
    namespace: dict[str, Any] = {
        "np": np,
        "bisect": bisect,
        "Counter": Counter,
        "bitarray": bitarray,
    }
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(source_path), "exec"), namespace)
    if not selected_names.issubset(namespace):
        raise RuntimeError("The archived Streamlit codec definitions are incomplete.")
    return namespace


def _run_original_streamlit_codec(pixels: np.ndarray) -> tuple[bytes, np.ndarray, float, float]:
    codec = _load_original_streamlit_codec()
    transformed = codec["rgb_to_ycocg_uint16"](pixels)
    started = time.perf_counter()
    channels = [
        codec["compress_channel_contextual"](
            transformed[..., channel_index].astype(np.int32)
        )
        for channel_index in range(3)
    ]
    compression_seconds = time.perf_counter() - started

    output = io.BytesIO()
    output.write(b"CAPX")
    for data, symbols, counts, offset, height, width in channels:
        output.write(struct.pack("<IIq", height, width, offset))
        for context in range(4):
            output.write(struct.pack("<I", len(symbols[context])))
            for symbol, count in zip(symbols[context], counts[context]):
                output.write(struct.pack("<qq", symbol, count))
        output.write(struct.pack("<I", len(data)))
        output.write(data)
    encoded = output.getvalue()

    started = time.perf_counter()
    stream = io.BytesIO(encoded)
    if stream.read(4) != b"CAPX":
        raise RuntimeError("The archived encoder returned an invalid CAPX header.")
    reconstructed_channels = []
    for _ in range(3):
        header = stream.read(16)
        if len(header) != 16:
            raise RuntimeError("The archived encoder returned a truncated channel.")
        height, width, offset = struct.unpack("<IIq", header)
        symbols_by_context, counts_by_context = [], []
        for _ in range(4):
            symbol_count_data = stream.read(4)
            if len(symbol_count_data) != 4:
                raise RuntimeError("The archived encoder returned a truncated model.")
            symbol_count = struct.unpack("<I", symbol_count_data)[0]
            symbols, counts = [], []
            for _ in range(symbol_count):
                entry = stream.read(16)
                if len(entry) != 16:
                    raise RuntimeError("The archived encoder returned a truncated model.")
                symbol, count = struct.unpack("<qq", entry)
                symbols.append(symbol)
                counts.append(count)
            symbols_by_context.append(symbols)
            counts_by_context.append(counts)
        length_data = stream.read(4)
        if len(length_data) != 4:
            raise RuntimeError("The archived encoder omitted a channel stream length.")
        length = struct.unpack("<I", length_data)[0]
        data = stream.read(length)
        if len(data) != length:
            raise RuntimeError("The archived encoder returned a truncated range stream.")
        reconstructed_channels.append(
            codec["decompress_channel_contextual"](
                data, symbols_by_context, counts_by_context, offset, height, width
            )
        )
    reconstructed = codec["ycocg_to_rgb_uint8"](
        np.stack(reconstructed_channels, axis=2).astype(np.uint16)
    )
    decompression_seconds = time.perf_counter() - started
    return encoded, reconstructed, compression_seconds, decompression_seconds


def _run_worker(image_path: Path, codec_name: str) -> dict[str, Any]:
    pixels = _load_rgb(image_path)
    before_current, _ = _working_set()
    started = time.perf_counter()
    options = {"max_pixels": int(pixels.shape[0] * pixels.shape[1])}
    if codec_name == "research":
        encoded, reconstructed, compression_seconds, decompression_seconds = (
            engine.encode_rgb(pixels, **options)
        )
        codec_version = engine.CODEC_VERSION
    elif codec_name == "legacy":
        encoded, reconstructed, compression_seconds, decompression_seconds = (
            legacy_engine.encode_rgb(pixels, **options)
        )
        codec_version = engine.LEGACY_CODEC_VERSION
    elif codec_name == "original-streamlit":
        (
            encoded,
            reconstructed,
            compression_seconds,
            decompression_seconds,
        ) = _run_original_streamlit_codec(pixels)
        codec_version = "original-streamlit-static-CAPX"
    elif codec_name == "png":
        encode_started = time.perf_counter()
        encoded_file = io.BytesIO()
        Image.fromarray(pixels).save(
            encoded_file,
            format="PNG",
            optimize=False,
            compress_level=6,
        )
        compression_seconds = time.perf_counter() - encode_started
        encoded = encoded_file.getvalue()
        decode_started = time.perf_counter()
        with Image.open(io.BytesIO(encoded)) as image:
            reconstructed = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        decompression_seconds = time.perf_counter() - decode_started
        codec_version = "Pillow PNG (compression level 6)"
    elif codec_name == "jpeg-ls":
        if imagecodecs is None:
            raise RuntimeError("Optional imagecodecs package is not installed.")
        if not hasattr(imagecodecs, "jpegls_encode") or not hasattr(
            imagecodecs, "jpegls_decode"
        ):
            raise RuntimeError("Installed imagecodecs does not expose JPEG-LS encode/decode.")
        encode_started = time.perf_counter()
        encoded = imagecodecs.jpegls_encode(pixels, level=0)
        compression_seconds = time.perf_counter() - encode_started
        decode_started = time.perf_counter()
        reconstructed = imagecodecs.jpegls_decode(encoded)
        decompression_seconds = time.perf_counter() - decode_started
        codec_version = f"JPEG-LS (imagecodecs {imagecodecs.__version__})"
    else:
        raise ValueError(f"Unknown benchmark codec: {codec_name}")
    elapsed = time.perf_counter() - started
    current, peak_working_set = _working_set()
    metrics = calculate_metrics(
        pixels,
        reconstructed,
        uploaded_size=image_path.stat().st_size,
        compressed_size=len(encoded),
        compression_seconds=compression_seconds,
        decompression_seconds=decompression_seconds,
        codec_version=codec_version,
        environment=f"{platform.python_implementation()} {platform.python_version()}",
    )
    return {
        "codec": codec_name,
        "codec_version": codec_version,
        "dimensions": [int(pixels.shape[1]), int(pixels.shape[0])],
        "source_bytes": image_path.stat().st_size,
        "raw_pixel_bytes": int(pixels.nbytes),
        "compressed_bytes": len(encoded),
        "source_compression_ratio": metrics["uploaded_compression_ratio"],
        "raw_compression_ratio": metrics["raw_compression_ratio"],
        "source_space_savings_percent": metrics["uploaded_space_savings_percent"],
        "standard_bits_per_pixel": metrics["standard_bits_per_pixel"],
        "compression_seconds": compression_seconds,
        "decompression_seconds": decompression_seconds,
        "total_seconds": elapsed,
        "verified": bool(np.array_equal(pixels, reconstructed)),
        "mse": metrics["mse"],
        "psnr": metrics["psnr"],
        "working_set_before_bytes": before_current,
        "working_set_after_bytes": current,
        "process_peak_working_set_bytes": peak_working_set,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="BMP, PNG, or TIFF input")
    parser.add_argument("--trials", type=int, default=3, help="Isolated runs per codec (default: 3)")
    parser.add_argument(
        "--_worker",
        choices=("original-streamlit", "research", "legacy", "png", "jpeg-ls"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("--trials must be positive.")
    image_path = args.image.resolve(strict=True)

    if args._worker:
        print(json.dumps(_run_worker(image_path, args._worker), sort_keys=True))
        return

    report: dict[str, Any] = {
        "input": str(image_path),
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "trial_count": args.trials,
        "measurements": [],
    }
    for codec_name in ("original-streamlit", "legacy", "research", "png", "jpeg-ls"):
        if codec_name == "jpeg-ls" and imagecodecs is None:
            report["measurements"].append(
                {
                    "codec": "jpeg-ls",
                    "status": "unavailable",
                    "reason": "Install optional imagecodecs to run genuine JPEG-LS.",
                }
            )
            continue
        trials = []
        for trial_number in range(args.trials):
            try:
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--image",
                        str(image_path),
                        "--trials",
                        "1",
                        "--_worker",
                        codec_name,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                trial = json.loads(completed.stdout)
            except subprocess.CalledProcessError as error:
                report["measurements"].append(
                    {
                        "codec": codec_name,
                        "status": "failed",
                        "trial": trial_number + 1,
                        "error": error.stderr.strip()[-2000:],
                    }
                )
                break
            trial["trial"] = trial_number + 1
            trials.append(trial)
        if not trials:
            continue
        summary = {
            "codec": codec_name,
            "status": "measured" if len(trials) == args.trials else "partial",
            "trials": trials,
            "mean_compression_seconds": statistics.mean(
                trial["compression_seconds"] for trial in trials
            ),
            "stdev_compression_seconds": statistics.pstdev(
                trial["compression_seconds"] for trial in trials
            ),
            "mean_decompression_seconds": statistics.mean(
                trial["decompression_seconds"] for trial in trials
            ),
            "stdev_decompression_seconds": statistics.pstdev(
                trial["decompression_seconds"] for trial in trials
            ),
        }
        report["measurements"].append(summary)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
