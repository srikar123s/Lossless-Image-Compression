import base64

import numpy as np
import pytest

from compression.engine import CapxError, _check_dimensions, decode_capx, encode_rgb

LEGACY_CAPX = base64.b64decode(
    "Q0FQWAEAAAAQAAAAAAgAAAAAAAABAAAAUggAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAEIAAAAAAAADwAAAAAAAAABAAAAAAEAAAAQAAAAAAgAAAAAAAABAAAA8woAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAIAAAAAAAADwAAAAAAAAABAAAAAAEAAAAQAAAAAAgAAAAAAAABAAAAmwkAAAAAAAABAAAAAAAAAAAAAAAAAAAAAQAAAAAIAAAAAAAADwAAAAAAAAABAAAAAA=="
)


@pytest.mark.parametrize(
    "rgb",
    [
        np.zeros((1, 1, 3), dtype=np.uint8),
        np.full((8, 9, 3), 127, dtype=np.uint8),
        np.random.default_rng(42).integers(0, 256, (32, 29, 3), dtype=np.uint8),
    ],
)
def test_encode_decode_is_pixel_exact(rgb):
    compressed, reconstructed, compression_time, decompression_time = encode_rgb(rgb)

    assert compressed.startswith(b"CAPX")
    assert np.array_equal(reconstructed, rgb)
    assert compression_time >= 0
    assert decompression_time >= 0
    assert np.array_equal(decode_capx(compressed), rgb)


def test_decodes_capx_file_from_original_application():
    reconstructed = decode_capx(LEGACY_CAPX)

    assert reconstructed.shape == (1, 16, 3)
    assert np.all(reconstructed == np.array([255, 32, 12], dtype=np.uint8))


def test_processing_pixel_limit_is_overridable_without_changing_default():
    with pytest.raises(CapxError):
        _check_dimensions(501, 500)

    _check_dimensions(1000, 1000, max_pixels=1_000_000)
    with pytest.raises(CapxError, match="1,000,000-pixel"):
        _check_dimensions(1001, 1000, max_pixels=1_000_000)


@pytest.mark.parametrize(
    "invalid",
    [
        b"",
        b"NOPE",
        b"CAPX\x00",
        b"CAPX" + b"\x00" * 100,
    ],
)
def test_rejects_malformed_capx(invalid):
    with pytest.raises(CapxError):
        decode_capx(invalid)
