"""Reproducible image-level compression metrics for the CAP-RC+++ codecs."""

from __future__ import annotations

import math

import numpy as np


def calculate_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
    *,
    uploaded_size: int,
    compressed_size: int,
    compression_seconds: float,
    decompression_seconds: float,
    codec_version: str,
    environment: str,
) -> dict[str, int | float | str | bool]:
    if original.dtype != np.uint8 or reconstructed.dtype != np.uint8:
        raise ValueError("Metrics require 8-bit source and reconstructed pixels.")
    if original.shape != reconstructed.shape:
        raise ValueError("Source and reconstructed image shapes differ.")
    if original.ndim not in (2, 3) or (original.ndim == 3 and original.shape[2] != 3):
        raise ValueError("Metrics support grayscale or RGB images.")
    if uploaded_size < 0 or compressed_size <= 0:
        raise ValueError("File sizes must be non-negative and compressed size must be positive.")

    height, width = original.shape[:2]
    channels = original.shape[2] if original.ndim == 3 else 1
    raw_size = int(original.nbytes)
    pixels = height * width
    difference = original.astype(np.int32) - reconstructed.astype(np.int32)
    mse = float(np.mean(difference * difference, dtype=np.float64))
    verified = bool(np.array_equal(original, reconstructed))
    if verified and mse != 0:
        raise AssertionError("Pixel equality and MSE zero must agree.")
    if not verified and mse == 0:
        raise AssertionError("A zero MSE must imply pixel equality.")
    psnr: float | str
    if mse == 0:
        psnr = "inf"
    else:
        psnr = float(20 * math.log10(255.0 / math.sqrt(mse)))

    return {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "uploaded_size": int(uploaded_size),
        "raw_size": raw_size,
        "compressed_size": int(compressed_size),
        "raw_compression_ratio": raw_size / compressed_size,
        "uploaded_compression_ratio": uploaded_size / compressed_size
        if uploaded_size
        else 0.0,
        "standard_bits_per_pixel": compressed_size * 8 / pixels,
        "bits_per_channel_sample": compressed_size * 8 / (pixels * channels),
        "uploaded_space_savings_percent": (1 - compressed_size / uploaded_size) * 100
        if uploaded_size
        else 0.0,
        "raw_space_savings_percent": (1 - compressed_size / raw_size) * 100
        if raw_size
        else 0.0,
        "mse": mse,
        "psnr": psnr,
        "compression_seconds": float(compression_seconds),
        "decompression_seconds": float(decompression_seconds),
        "codec_version": codec_version,
        "environment": environment,
        "verified": verified,
    }
