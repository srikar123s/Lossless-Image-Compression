import numpy as np
import pytest

from compression.metrics import calculate_metrics


def test_metrics_report_both_bpp_conventions_and_exact_losslessness():
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    metrics = calculate_metrics(
        image,
        image.copy(),
        uploaded_size=30,
        compressed_size=12,
        compression_seconds=0.25,
        decompression_seconds=0.5,
        codec_version="research-1",
        environment="test",
    )

    assert metrics["raw_size"] == 18
    assert metrics["raw_compression_ratio"] == 1.5
    assert metrics["uploaded_compression_ratio"] == 2.5
    assert metrics["standard_bits_per_pixel"] == 16
    assert metrics["bits_per_channel_sample"] == pytest.approx(16 / 3)
    assert metrics["mse"] == 0
    assert metrics["psnr"] == "inf"
    assert metrics["verified"] is True


def test_metrics_calculate_nonzero_mse_without_unsigned_overflow():
    original = np.zeros((1, 1, 3), dtype=np.uint8)
    reconstructed = np.full((1, 1, 3), 255, dtype=np.uint8)
    metrics = calculate_metrics(
        original,
        reconstructed,
        uploaded_size=1,
        compressed_size=2,
        compression_seconds=0,
        decompression_seconds=0,
        codec_version="research-1",
        environment="test",
    )

    assert metrics["mse"] == 65_025
    assert metrics["psnr"] == 0
    assert metrics["verified"] is False
    assert metrics["uploaded_space_savings_percent"] == -100


def test_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError, match="shapes differ"):
        calculate_metrics(
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((2, 3), dtype=np.uint8),
            uploaded_size=4,
            compressed_size=8,
            compression_seconds=0,
            decompression_seconds=0,
            codec_version="research-1",
            environment="test",
        )
