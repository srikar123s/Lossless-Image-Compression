from fractions import Fraction

import numpy as np
import pytest

from compression.engine import (
    AdaptiveFrequencyModel,
    CapxError,
    FenwickTree,
    LEGACY_CODEC_VERSION,
    VERSIONED_MAGIC,
    _context_for_gradient,
    codec_version,
    decode_capx,
    decode_channel_adaptive,
    encode_channel_adaptive,
    encode_rgb,
    predict_from_neighbors,
    predictive_diagnostics,
)
from compression import legacy_engine


@pytest.mark.parametrize(
    "neighbors",
    [
        (-32768, 32767, 0),
        (32767, -32768, 1),
        (0, 0, 0),
        (255, -255, 255),
    ],
)
def test_predictor_matches_fraction_floor_for_extreme_values(neighbors):
    left, above, upper_left = neighbors
    expected = Fraction(
        left * (1 + abs(left - upper_left))
        + above * (1 + abs(above - upper_left)),
        2 + abs(left - upper_left) + abs(above - upper_left),
    )

    assert predict_from_neighbors(left, above, upper_left) == (
        expected.numerator // expected.denominator
    )


def test_predictor_matches_fraction_floor_for_seeded_random_values():
    rng = np.random.default_rng(20261213)
    for left, above, upper_left in rng.integers(-767, 768, size=(20_000, 3)):
        left, above, upper_left = map(int, (left, above, upper_left))
        expected = Fraction(
            left * (1 + abs(left - upper_left))
            + above * (1 + abs(above - upper_left)),
            2 + abs(left - upper_left) + abs(above - upper_left),
        )
        assert predict_from_neighbors(left, above, upper_left) == (
            expected.numerator // expected.denominator
        )


@pytest.mark.parametrize(
    ("gradient", "expected"),
    [(0, 0), (3, 0), (4, 1), (15, 1), (16, 2), (63, 2), (64, 3)],
)
def test_context_threshold_boundaries(gradient, expected):
    assert _context_for_gradient(gradient) == expected


def test_fenwick_queries_match_naive_frequency_sums():
    frequencies = [1, 4, 2, 7, 3, 5]
    tree = FenwickTree(frequencies)

    for end in range(len(frequencies) + 1):
        assert tree.prefix_sum(end) == sum(frequencies[:end])
    assert tree.total == sum(frequencies)

    for target in range(tree.total):
        index = tree.find_by_cumulative(target)
        assert sum(frequencies[:index]) <= target
        assert target < sum(frequencies[: index + 1])

    tree.add(2, 3)
    frequencies[2] += 3
    assert tree.prefix_sum(len(frequencies)) == sum(frequencies)


def test_adaptive_models_start_independently_and_update_immediately():
    models = [
        AdaptiveFrequencyModel(alphabet_min=-2, alphabet_size=5, rescale_threshold=32)
        for _ in range(4)
    ]
    initial = models[0].frequencies

    models[2].update(0)

    assert models[2].frequency(0) == 2
    assert models[2].total == 6
    assert models[0].frequencies == initial
    assert models[1].frequencies == initial
    assert models[3].frequencies == initial


def test_adaptive_frequency_rescaling_is_deterministic_and_positive():
    model = AdaptiveFrequencyModel(
        alphabet_min=0,
        alphabet_size=5,
        rescale_threshold=9,
    )
    snapshots = []

    for _ in range(8):
        model.update(2)
        snapshots.append(model.frequencies)

    assert snapshots[0] == (1, 1, 2, 1, 1)
    assert snapshots[2] == (1, 1, 4, 1, 1)
    assert snapshots[3] == (1, 1, 3, 1, 1)
    assert snapshots[4] == (1, 1, 4, 1, 1)
    assert all(frequency > 0 for frequency in model.frequencies)
    assert model.total < model.rescale_threshold


@pytest.mark.parametrize(
    "plane",
    [
        np.zeros((1, 1), dtype=np.int16),
        np.full((7, 9), 127, dtype=np.int16),
        np.tile(np.array([[-255, 255]], dtype=np.int16), (5, 6)),
        np.random.default_rng(8).integers(-255, 256, (13, 17), dtype=np.int16),
    ],
)
def test_adaptive_channel_round_trip_and_model_synchronization(plane):
    encoded, encoder_states = encode_channel_adaptive(plane)
    decoded, decoder_states = decode_channel_adaptive(
        encoded,
        plane.shape[0],
        plane.shape[1],
        channel_min=-255,
        channel_max=255,
    )

    assert np.array_equal(decoded, plane)
    assert encoder_states == decoder_states


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((1, 1, 3), dtype=np.uint8),
        np.full((8, 9, 3), 127, dtype=np.uint8),
        np.random.default_rng(42).integers(0, 256, (17, 19, 3), dtype=np.uint8),
        np.arange(255, dtype=np.uint8).reshape(15, 17),
    ],
)
def test_versioned_codec_round_trips_rgb_and_grayscale(image):
    compressed, reconstructed, compression_time, decompression_time = encode_rgb(image)

    assert compressed.startswith(VERSIONED_MAGIC)
    assert reconstructed.shape == image.shape
    assert reconstructed.dtype == image.dtype
    assert np.array_equal(reconstructed, image)
    assert np.array_equal(decode_capx(compressed), image)
    assert compression_time >= 0
    assert decompression_time >= 0


def test_research_container_rejects_truncation_and_corruption():
    compressed, _, _, _ = encode_rgb(np.zeros((3, 5, 3), dtype=np.uint8))

    with pytest.raises(CapxError):
        decode_capx(compressed[:-1])

    damaged = bytearray(compressed)
    damaged[-1] ^= 0x80
    with pytest.raises(CapxError):
        decode_capx(bytes(damaged))


def test_prediction_diagnostics_match_codec_pass_and_pixel_error_is_zero():
    image = np.random.default_rng(2027).integers(0, 256, (7, 9, 3), dtype=np.uint8)
    encoded_diagnostics = {}
    encode_rgb(image, diagnostics=encoded_diagnostics)
    standalone_diagnostics = predictive_diagnostics(image)

    assert encoded_diagnostics["residual_histogram"] == standalone_diagnostics["residual_histogram"]
    assert sum(encoded_diagnostics["residual_histogram"]) == image.size
    error_map = encoded_diagnostics["reconstruction_error_map"]
    assert error_map["width"] == encoded_diagnostics["residual_map"]["width"]
    assert error_map["height"] == encoded_diagnostics["residual_map"]["height"]
    assert not any(error_map["values"])


def test_dispatch_preserves_legacy_capx_decoding_and_reports_versions():
    image = np.random.default_rng(2026).integers(0, 256, (8, 11, 3), dtype=np.uint8)
    legacy, _, _, _ = legacy_engine.encode_rgb(image)

    assert legacy.startswith(b"CAPX")
    assert not legacy.startswith(VERSIONED_MAGIC)
    assert codec_version(legacy) == LEGACY_CODEC_VERSION
    assert np.array_equal(decode_capx(legacy), image)

    research, _, _, _ = encode_rgb(image)
    assert codec_version(research) == "research-1"
