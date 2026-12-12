import engineSource from "../../compression/engine.py?raw";
import legacyEngineSource from "../../compression/legacy_engine.py?raw";
import metricsSource from "../../compression/metrics.py?raw";
import { MAX_BROWSER_PIXELS, MAX_FILE_BYTES } from "../limits.js";

const PYODIDE_INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
let runtimePromise;

const pythonBootstrap = `
import io
import json
import sys
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, "/")
import caprc_codec.engine as codec
from caprc_codec.metrics import calculate_metrics

MAX_BROWSER_PIXELS = ${MAX_BROWSER_PIXELS}
MAX_BROWSER_CAPX_BYTES = ${MAX_FILE_BYTES}
ALLOWED_IMAGE_FORMATS = {"BMP", "PNG", "TIFF"}

def _write_png(path, pixels):
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, format="PNG")
    with open(path, "wb") as target:
        target.write(output.getvalue())

def _open_pixels(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("Only BMP, TIFF, and PNG images are supported.")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_BROWSER_PIXELS:
                raise ValueError(
                    f"Image exceeds the browser processing limit of {MAX_BROWSER_PIXELS:,} pixels."
                )
            if "A" in image.mode or "transparency" in image.info:
                raise ValueError("Alpha/transparency is not supported.")
            if image.mode in {"I", "I;16", "I;16B", "I;16L", "F"}:
                raise ValueError("Only 8-bit image samples are supported.")
            if image.mode in {"1", "L"}:
                target_mode = "L"
            elif image.mode in {"RGB", "P"}:
                target_mode = "RGB"
            else:
                raise ValueError("Only grayscale, RGB, and opaque palette images are supported.")
            image.load()
            return np.asarray(image.convert(target_mode), dtype=np.uint8).copy(), width, height
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The uploaded image is invalid or corrupted.") from error

def _process_file(path, mode):
    with open(path, "rb") as source:
        raw = source.read()
    original_size = len(raw)
    if not raw:
        raise ValueError("The uploaded file is empty.")

    if mode == "compress":
        pixels, width, height = _open_pixels(raw)
        del raw

        diagnostics = {}
        capx, reconstructed, compression_time, decompression_time = codec.encode_rgb(
            pixels,
            max_pixels=MAX_BROWSER_PIXELS,
            max_capx_bytes=MAX_BROWSER_CAPX_BYTES,
            diagnostics=diagnostics,
        )
        uploaded_ratio = original_size / len(capx) if len(capx) else 0
        measured = calculate_metrics(
            pixels,
            reconstructed,
            uploaded_size=original_size,
            compressed_size=len(capx),
            compression_seconds=compression_time,
            decompression_seconds=decompression_time,
            codec_version=codec.CODEC_VERSION,
            environment="Pyodide/Web Worker",
        )
        verified = bool(measured["verified"])
        if not verified:
            raise ValueError("CAP-RC+++ failed its pixel-level lossless verification.")
        with open("/caprc_output.capx", "wb") as output:
            output.write(capx)
        _write_png("/caprc_output.png", reconstructed)
        image_pixel_count = width * height
        compressed_size = len(capx)
        metrics = {
            "width": int(width),
            "height": int(height),
            "channels": int(measured["channels"]),
            "originalSize": original_size,
            "rawSize": int(measured["raw_size"]),
            "compressed": compressed_size,
            "ratio": uploaded_ratio,
            "rawRatio": float(measured["raw_compression_ratio"]),
            "saved": float(measured["uploaded_space_savings_percent"]),
            "rawSaved": float(measured["raw_space_savings_percent"]),
            "bpp": float(measured["standard_bits_per_pixel"]),
            "bitsPerChannel": float(measured["bits_per_channel_sample"]),
            "compressionTime": float(measured["compression_seconds"]),
            "decompressionTime": float(measured["decompression_seconds"]),
            "mse": float(measured["mse"]),
            "psnr": measured["psnr"],
            "verified": verified,
            "codecVersion": codec.CODEC_VERSION,
            "environment": "Pyodide/Web Worker",
            "diagnostics": diagnostics,
        }
        del pixels, reconstructed, capx
    elif mode == "decompress":
        started = time.perf_counter()
        reconstructed = codec.decode_capx(
            raw,
            max_pixels=MAX_BROWSER_PIXELS,
            max_capx_bytes=MAX_BROWSER_CAPX_BYTES,
        )
        decompression_time = time.perf_counter() - started
        height, width = reconstructed.shape[:2]
        channels = reconstructed.shape[2] if reconstructed.ndim == 3 else 1
        image_pixel_count = width * height
        _write_png("/caprc_output.png", reconstructed)
        metrics = {
            "width": int(width),
            "height": int(height),
            "channels": int(channels),
            "originalSize": original_size,
            "rawSize": None,
            "compressed": original_size,
            "ratio": None,
            "rawRatio": None,
            "saved": None,
            "rawSaved": None,
            "bpp": original_size * 8 / image_pixel_count,
            "bitsPerChannel": original_size * 8 / (image_pixel_count * channels),
            "compressionTime": None,
            "decompressionTime": decompression_time,
            "mse": None,
            "psnr": None,
            "verified": None,
            "codecVersion": codec.codec_version(raw),
            "environment": "Pyodide/Web Worker",
        }
        del raw, reconstructed
    else:
        raise ValueError("Unknown processing mode.")

    return json.dumps(metrics)

def process_file(path, mode):
    try:
        return _process_file(path, mode)
    except Exception as error:
        return json.dumps({"error": f"{type(error).__name__}: {error}"})
`;

async function getRuntime() {
  if (!runtimePromise) {
    runtimePromise = (async () => {
      self.postMessage({ type: "progress", message: "Loading browser codec…" });
      const { loadPyodide } = await import(
        /* @vite-ignore */ `${PYODIDE_INDEX_URL}pyodide.mjs`
      );
      const pyodide = await loadPyodide({ indexURL: PYODIDE_INDEX_URL });
      self.postMessage({ type: "progress", message: "Loading codec packages…" });
      await pyodide.loadPackage(["numpy", "Pillow", "bitarray"]);
      pyodide.FS.mkdir("/caprc_codec");
      pyodide.FS.writeFile("/caprc_codec/__init__.py", "");
      pyodide.FS.writeFile("/caprc_codec/engine.py", engineSource);
      pyodide.FS.writeFile("/caprc_codec/legacy_engine.py", legacyEngineSource);
      pyodide.FS.writeFile("/caprc_codec/metrics.py", metricsSource);
      await pyodide.runPythonAsync(pythonBootstrap);
      return pyodide;
    })();
  }
  return runtimePromise;
}

self.onmessage = async ({ data }) => {
  if (data.type !== "process") return;
  const { mode } = data;
  let inputBuffer = data.buffer;
  let pyodide;
  try {
    if (!(inputBuffer instanceof ArrayBuffer) || inputBuffer.byteLength > MAX_FILE_BYTES) {
      throw new Error("The file exceeds the 50,000,000-byte browser limit.");
    }

    pyodide = await getRuntime();
    self.postMessage({
      type: "progress",
      message: mode === "compress" ? "Decoding image and preparing pixels…" : "Decoding CAPX data…",
    });
    let inputBytes = new Uint8Array(inputBuffer);
    pyodide.FS.writeFile("/caprc_input.bin", inputBytes);
    inputBytes = null;
    inputBuffer = null;
    self.postMessage({
      type: "progress",
      message: mode === "compress" ? "Running CAP-RC+++ and verifying pixels…" : "Reconstructing PNG…",
    });
    const outcome = JSON.parse(
      await pyodide.runPythonAsync(
        `process_file("/caprc_input.bin", ${JSON.stringify(mode)})`,
      ),
    );
    if (outcome.error) throw new Error(outcome.error);
    const metrics = outcome;
    const png = pyodide.FS.readFile("/caprc_output.png").slice().buffer;
    const capx = mode === "compress"
      ? pyodide.FS.readFile("/caprc_output.capx").slice().buffer
      : null;
    pyodide.FS.unlink("/caprc_input.bin");
    pyodide.FS.unlink("/caprc_output.png");
    if (mode === "compress") pyodide.FS.unlink("/caprc_output.capx");
    const transfer = capx ? [capx, png] : [png];
    self.postMessage({ type: "result", metrics, capx, png }, transfer);
  } catch (error) {
    self.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  } finally {
    inputBuffer = null;
    if (pyodide) {
      for (const path of ["/caprc_input.bin", "/caprc_output.png", "/caprc_output.capx"]) {
        if (pyodide.FS.analyzePath(path).exists) pyodide.FS.unlink(path);
      }
    }
  }
};
