import numpy as np

from scripts.benchmark_codecs import _run_original_streamlit_codec


def test_original_streamlit_baseline_exposes_historical_round_trip_mismatch():
    pixels = np.random.default_rng(44).integers(0, 256, (8, 9, 3), dtype=np.uint8)

    encoded, reconstructed, compression_time, decompression_time = (
        _run_original_streamlit_codec(pixels)
    )

    assert encoded.startswith(b"CAPX")
    assert reconstructed.shape == pixels.shape
    assert not np.array_equal(reconstructed, pixels)
    assert compression_time >= 0
    assert decompression_time >= 0
