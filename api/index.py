"""Stateless API endpoints for the CAP-RC+++ web application."""

import io
import re
from pathlib import Path
from platform import python_implementation, python_version
from time import perf_counter

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from compression.engine import (
    CODEC_VERSION,
    MAX_CAPX_BYTES,
    MAX_FILE_BYTES,
    MAX_IMAGE_PIXELS,
    CapxError,
    ResourceLimitError,
    codec_version,
    decode_capx,
    encode_rgb,
    predictive_diagnostics,
)
from compression.metrics import calculate_metrics

app = FastAPI(title="CAP-RC+++ API", version="1.0.0")
ALLOWED_IMAGE_FORMATS = {"BMP", "PNG", "TIFF"}
IMAGE_FILE_TYPES = {"image/bmp", "image/png", "image/tiff"}
MAX_VERIFY_REQUEST_BYTES = 4 * 1024 * 1024
MULTIPART_OVERHEAD_RESERVE = 64 * 1024


def _check_request_size(upload: UploadFile, maximum: int):
    content_length = upload.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > maximum:
                raise HTTPException(
                    413,
                    f"File exceeds the {maximum:,}-byte upload limit.",
                )
        except ValueError:
            raise HTTPException(400, "Invalid upload content length.")
    if upload.content_type and upload.content_type not in IMAGE_FILE_TYPES | {
        "application/octet-stream"
    }:
        raise HTTPException(415, "Unsupported upload content type.")


def _read_upload(upload: UploadFile, maximum=MAX_FILE_BYTES):
    _check_request_size(upload, maximum)
    data = upload.file.read(maximum + 1)
    if len(data) > maximum:
        raise HTTPException(413, f"File exceeds the {maximum // (1024 * 1024)} MiB limit.")
    if not data:
        raise HTTPException(422, "Uploaded file is empty.")
    return data


def _open_pixels(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(415, "Only BMP, TIFF, and PNG images are supported.")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    413,
                    f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel processing limit.",
                )
            if "A" in image.mode or "transparency" in image.info:
                raise HTTPException(
                    415,
                    "Alpha/transparency is not encoded; upload an opaque grayscale or RGB image.",
                )
            if image.mode in {"I", "I;16", "I;16B", "I;16L", "F"}:
                raise HTTPException(
                    415,
                    "Only 8-bit samples are supported; higher bit-depth images are rejected.",
                )
            if image.mode in {"1", "L"}:
                target_mode = "L"
            elif image.mode in {"RGB", "P"}:
                target_mode = "RGB"
            else:
                raise HTTPException(
                    415,
                    "Only 8-bit grayscale, RGB, and opaque palette images are supported.",
                )
            image.load()
            return np.asarray(image.convert(target_mode), dtype=np.uint8).copy()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "The uploaded image is invalid or corrupted.") from error


def _decode_capx(data):
    try:
        return decode_capx(data)
    except ResourceLimitError as error:
        raise HTTPException(413, str(error)) from error
    except CapxError as error:
        raise HTTPException(422, str(error)) from error


def _download_stem(filename):
    stem = Path(filename or "image").stem
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return clean[:100] or "image"


def _metrics_headers(
    original_bytes,
    compressed_bytes,
    rgb,
    reconstructed,
    compression_time,
    decompression_time,
    verified,
):
    measured = calculate_metrics(
        rgb,
        reconstructed,
        uploaded_size=len(original_bytes),
        compressed_size=len(compressed_bytes),
        compression_seconds=compression_time,
        decompression_seconds=decompression_time,
        codec_version=CODEC_VERSION,
        environment=f"FastAPI/{python_implementation()} {python_version()}",
    )
    psnr = str(measured["psnr"])
    return {
        "X-Original-Size": str(measured["uploaded_size"]),
        "X-Raw-Image-Size": str(measured["raw_size"]),
        "X-Compressed-Size": str(measured["compressed_size"]),
        "X-Compression-Ratio": f"{measured['uploaded_compression_ratio']:.8f}",
        "X-Uploaded-Compression-Ratio": f"{measured['uploaded_compression_ratio']:.8f}",
        "X-Raw-Compression-Ratio": f"{measured['raw_compression_ratio']:.8f}",
        "X-Space-Savings-Percent": f"{measured['uploaded_space_savings_percent']:.8f}",
        "X-Compression-Time-Seconds": f"{compression_time:.8f}",
        "X-Decompression-Time-Seconds": f"{decompression_time:.8f}",
        "X-Bits-Per-Pixel": f"{measured['standard_bits_per_pixel']:.8f}",
        "X-Standard-Bits-Per-Pixel": f"{measured['standard_bits_per_pixel']:.8f}",
        "X-Bits-Per-Channel-Sample": f"{measured['bits_per_channel_sample']:.8f}",
        "X-MSE": f"{measured['mse']:.8f}",
        "X-PSNR": psnr,
        "X-Lossless-Verified": str(bool(verified and measured["verified"])).lower(),
        "X-Image-Width": str(measured["width"]),
        "X-Image-Height": str(measured["height"]),
        "X-Channel-Count": str(measured["channels"]),
        "X-Codec-Version": str(measured["codec_version"]),
        "X-Processing-Environment": str(measured["environment"]),
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "algorithm": "CAP-RC+++",
        "codec_version": CODEC_VERSION,
        "max_upload_bytes": MAX_FILE_BYTES,
        "max_image_pixels": MAX_IMAGE_PIXELS,
        "max_capx_bytes": MAX_CAPX_BYTES,
    }


@app.post("/api/compress")
def compress_image(file: UploadFile = File(...)):
    original = _read_upload(file)
    pixels = _open_pixels(original)
    try:
        compressed, reconstructed, compression_time, decompression_time = encode_rgb(pixels)
    except ResourceLimitError as error:
        raise HTTPException(413, str(error)) from error
    except CapxError as error:
        raise HTTPException(422, str(error)) from error
    verified = bool(
        pixels.shape == reconstructed.shape
        and pixels.dtype == reconstructed.dtype
        and np.array_equal(pixels, reconstructed)
    )
    headers = _metrics_headers(
        original,
        compressed,
        pixels,
        reconstructed,
        compression_time,
        decompression_time,
        verified,
    )
    file_name = _download_stem(file.filename)
    return Response(
        content=compressed,
        media_type="application/octet-stream",
        headers={
            **headers,
            "Content-Disposition": f'attachment; filename="{file_name}_CAPRCppp.capx"',
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/decompress")
def decompress_file(file: UploadFile = File(...)):
    compressed = _read_upload(file, MAX_CAPX_BYTES)
    started = perf_counter()
    reconstructed = _decode_capx(compressed)
    elapsed = perf_counter() - started
    output = io.BytesIO()
    Image.fromarray(reconstructed).save(output, format="PNG")
    headers = {
        "X-Decompression-Time-Seconds": f"{elapsed:.8f}",
        "X-Image-Width": str(reconstructed.shape[1]),
        "X-Image-Height": str(reconstructed.shape[0]),
        "X-Channel-Count": str(reconstructed.shape[2] if reconstructed.ndim == 3 else 1),
        "X-Codec-Version": codec_version(compressed),
        "Cache-Control": "no-store",
        "Content-Disposition": 'attachment; filename="reconstructed.png"',
    }
    return Response(content=output.getvalue(), media_type="image/png", headers=headers)


@app.post("/api/diagnostics")
def image_diagnostics(file: UploadFile = File(...)):
    pixels = _open_pixels(_read_upload(file))
    return predictive_diagnostics(pixels)


def _check_verify_request(request: Request, uploads: tuple[UploadFile, UploadFile]) -> None:
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_VERIFY_REQUEST_BYTES:
                raise HTTPException(
                    413,
                    f"Combined verification request exceeds {MAX_VERIFY_REQUEST_BYTES:,} bytes.",
                )
        except ValueError:
            raise HTTPException(400, "Invalid request content length.")
    declared_file_bytes = sum(upload.size or 0 for upload in uploads)
    if declared_file_bytes > MAX_VERIFY_REQUEST_BYTES - MULTIPART_OVERHEAD_RESERVE:
        raise HTTPException(
            413,
            f"Combined verification files exceed the "
            f"{MAX_VERIFY_REQUEST_BYTES - MULTIPART_OVERHEAD_RESERVE:,}-byte limit.",
        )


@app.post("/api/verify")
def verify_image(
    request: Request,
    original: UploadFile = File(...),
    compressed: UploadFile = File(...),
):
    _check_verify_request(request, (original, compressed))
    original_pixels = _open_pixels(_read_upload(original))
    compressed_bytes = _read_upload(compressed, MAX_CAPX_BYTES)
    decoded_rgb = _decode_capx(compressed_bytes)
    if original_pixels.shape != decoded_rgb.shape:
        return {
            "lossless": False,
            "reason": "Image dimensions differ.",
            "original_dimensions": [int(original_pixels.shape[1]), int(original_pixels.shape[0])],
            "decoded_dimensions": [int(decoded_rgb.shape[1]), int(decoded_rgb.shape[0])],
        }
    difference = original_pixels.astype(np.int32) - decoded_rgb.astype(np.int32)
    mse = float(np.mean(difference * difference, dtype=np.float64))
    verified = bool(np.array_equal(original_pixels, decoded_rgb))
    return {
        "lossless": verified,
        "mse": mse,
        "psnr": "inf" if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse))),
        "codec_version": codec_version(compressed_bytes),
        "width": int(original_pixels.shape[1]),
        "height": int(original_pixels.shape[0]),
    }


if Path("dist").is_dir():
    app.frontend("/", directory="dist", fallback="index.html")
