"""Versioned, online-adaptive CAP-RC+++ codec with legacy format dispatch."""

from __future__ import annotations

import hashlib
import json
import struct
import time
from collections.abc import Sequence

import numpy as np

from . import legacy_engine

MAX_IMAGE_PIXELS = legacy_engine.MAX_IMAGE_PIXELS
MAX_FILE_BYTES = legacy_engine.MAX_FILE_BYTES
MAX_CAPX_BYTES = legacy_engine.MAX_CAPX_BYTES
VERSIONED_MAGIC = b"CAPXRC01"
CODEC_VERSION = "research-1"
LEGACY_CODEC_VERSION = "legacy-static-capx"
CONTEXT_THRESHOLDS = (4, 16, 64)
RANGE_BITS = 24
RESIDUAL_MIN = -510
RESIDUAL_MAX = 510
RESIDUAL_ALPHABET_SIZE = RESIDUAL_MAX - RESIDUAL_MIN + 1
INITIAL_FREQUENCY = 1
RESCALE_THRESHOLD = 1 << 15
MAX_HEADER_BYTES = 16 * 1024
_FULL = 1 << RANGE_BITS
_HALF = 1 << (RANGE_BITS - 1)
_QUARTER = 1 << (RANGE_BITS - 2)
_THREE_QUARTER = 3 << (RANGE_BITS - 2)
_MAX_MODEL_TOTAL = 1 << (RANGE_BITS - 2)
_PREDICTOR_ID = "inverse-gradient-rational-floor-v1"
_COLOR_TRANSFORM_ID = "ycocg-rct-v1"

CapxError = legacy_engine.CapxError


class ResourceLimitError(CapxError):
    """A valid operation cannot run within the configured resource limits."""


def _check_dimensions(height: int, width: int, max_pixels: int = MAX_IMAGE_PIXELS) -> None:
    if height <= 0 or width <= 0 or height * width > max_pixels:
        raise ResourceLimitError(
            f"Image dimensions exceed the {max_pixels:,}-pixel processing limit."
        )


def predict_from_neighbors(left: int, above: int, upper_left: int) -> int:
    """Predict using exact reciprocal-gradient weights and floor rounding."""
    left = int(left)
    above = int(above)
    upper_left = int(upper_left)
    horizontal_gradient = abs(left - upper_left)
    vertical_gradient = abs(above - upper_left)
    numerator = left * (1 + horizontal_gradient) + above * (1 + vertical_gradient)
    denominator = 2 + horizontal_gradient + vertical_gradient
    return numerator // denominator


def predict_pixel_weighted(x: int, y: int, image: np.ndarray) -> int:
    left = int(image[y, x - 1]) if x > 0 else 0
    above = int(image[y - 1, x]) if y > 0 else 0
    upper_left = int(image[y - 1, x - 1]) if x > 0 and y > 0 else 0
    return predict_from_neighbors(left, above, upper_left)


def _context_for_gradient(gradient: int) -> int:
    if gradient < 0:
        raise ValueError("A context gradient cannot be negative.")
    if gradient < CONTEXT_THRESHOLDS[0]:
        return 0
    if gradient < CONTEXT_THRESHOLDS[1]:
        return 1
    if gradient < CONTEXT_THRESHOLDS[2]:
        return 2
    return 3


def context_for_pixel(x: int, y: int, image: np.ndarray) -> int:
    left = int(image[y, x - 1]) if x > 0 else 0
    above = int(image[y - 1, x]) if y > 0 else 0
    return _context_for_gradient(abs(left - above))


class _ResidualDiagnostics:
    def __init__(self, width: int, height: int, channels: int, maximum_side: int = 192):
        self.width = width
        self.height = height
        self.channels = channels
        self.x_step = max(1, (width + maximum_side - 1) // maximum_side)
        self.y_step = max(1, (height + maximum_side - 1) // maximum_side)
        self.map_width = (width + self.x_step - 1) // self.x_step
        self.map_height = (height + self.y_step - 1) // self.y_step
        self.histogram = np.zeros(RESIDUAL_ALPHABET_SIZE, dtype=np.uint32)
        self.residual_map_sum = np.zeros(
            (self.map_height, self.map_width), dtype=np.uint32
        )

    def record(self, x: int, y: int, residual: int) -> None:
        self.histogram[residual - RESIDUAL_MIN] += 1
        if x % self.x_step == 0 and y % self.y_step == 0:
            self.residual_map_sum[y // self.y_step, x // self.x_step] += abs(residual)

    def as_dict(self) -> dict[str, object]:
        residual_map = self.residual_map_sum // self.channels
        return {
            "residual_histogram": self.histogram.tolist(),
            "residual_map": {
                "width": self.map_width,
                "height": self.map_height,
                "scale": RESIDUAL_MAX,
                "values": residual_map.ravel().tolist(),
            },
            "residual_sample_count": self.width * self.height * self.channels,
        }


def rgb_to_ycocg_signed(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB image.")
    red = image[..., 0].astype(np.int32)
    green = image[..., 1].astype(np.int32)
    blue = image[..., 2].astype(np.int32)
    co = red - blue
    temporary = blue + (co >> 1)
    cg = green - temporary
    luminance = temporary + (cg >> 1)
    return np.stack((luminance, co, cg), axis=2).astype(np.int16)


def ycocg_signed_to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected three signed YCoCg components.")
    luminance = image[..., 0].astype(np.int32)
    co = image[..., 1].astype(np.int32)
    cg = image[..., 2].astype(np.int32)
    temporary = luminance - (cg >> 1)
    green = cg + temporary
    blue = temporary - (co >> 1)
    red = blue + co
    if (
        np.any(red < 0)
        or np.any(red > 255)
        or np.any(green < 0)
        or np.any(green > 255)
        or np.any(blue < 0)
        or np.any(blue > 255)
    ):
        raise CapxError("The decoded YCoCg values are outside the RGB sample range.")
    return np.stack((red, green, blue), axis=2).astype(np.uint8)


class FenwickTree:
    """Mutable prefix-sum tree with O(log n) update and cumulative lookup."""

    def __init__(self, frequencies: Sequence[int]):
        if not frequencies:
            raise ValueError("A Fenwick tree requires at least one frequency.")
        if any(frequency <= 0 for frequency in frequencies):
            raise ValueError("Fenwick frequencies must be positive.")
        self.size = len(frequencies)
        self._tree = [0] + list(frequencies)
        for index in range(1, self.size + 1):
            parent = index + (index & -index)
            if parent <= self.size:
                self._tree[parent] += self._tree[index]

    def prefix_sum(self, end: int) -> int:
        if end < 0 or end > self.size:
            raise IndexError("Fenwick prefix endpoint is outside the tree.")
        total = 0
        while end:
            total += self._tree[end]
            end -= end & -end
        return total

    @property
    def total(self) -> int:
        return self.prefix_sum(self.size)

    def add(self, index: int, delta: int) -> None:
        if index < 0 or index >= self.size:
            raise IndexError("Fenwick update index is outside the tree.")
        if delta == 0:
            return
        index += 1
        while index <= self.size:
            self._tree[index] += delta
            index += index & -index

    def find_by_cumulative(self, target: int) -> int:
        if target < 0 or target >= self.total:
            raise ValueError("Cumulative target is outside the Fenwick total.")
        index = 0
        bit = 1 << (self.size.bit_length() - 1)
        remaining = target
        while bit:
            candidate = index + bit
            if candidate <= self.size and self._tree[candidate] <= remaining:
                remaining -= self._tree[candidate]
                index = candidate
            bit >>= 1
        if index >= self.size:
            raise ValueError("Cumulative lookup did not resolve a symbol.")
        return index


class AdaptiveFrequencyModel:
    """One deterministic context model over a fixed, escape-free residual alphabet."""

    def __init__(
        self,
        alphabet_min: int = RESIDUAL_MIN,
        alphabet_size: int = RESIDUAL_ALPHABET_SIZE,
        rescale_threshold: int = RESCALE_THRESHOLD,
    ):
        if alphabet_size <= 0:
            raise ValueError("The adaptive model alphabet must be non-empty.")
        if rescale_threshold <= alphabet_size:
            raise ValueError("The rescale threshold must exceed the initial model total.")
        if rescale_threshold > _MAX_MODEL_TOTAL:
            raise ValueError("The rescale threshold exceeds the range coder's safe total.")
        self.alphabet_min = int(alphabet_min)
        self.alphabet_size = int(alphabet_size)
        self.rescale_threshold = int(rescale_threshold)
        self._frequencies = [INITIAL_FREQUENCY] * self.alphabet_size
        self._tree = FenwickTree(self._frequencies)

    @property
    def total(self) -> int:
        return self._tree.total

    @property
    def frequencies(self) -> tuple[int, ...]:
        return tuple(self._frequencies)

    def frequency(self, symbol: int) -> int:
        index = int(symbol) - self.alphabet_min
        if index < 0 or index >= self.alphabet_size:
            raise CapxError("The requested residual is outside the adaptive model alphabet.")
        return self._frequencies[index]

    def interval_for_symbol(self, symbol: int) -> tuple[int, int, int]:
        index = int(symbol) - self.alphabet_min
        if index < 0 or index >= self.alphabet_size:
            raise CapxError(
                f"Residual {symbol} is outside the adaptive model alphabet "
                f"[{self.alphabet_min}, {self.alphabet_min + self.alphabet_size - 1}]."
            )
        lower = self._tree.prefix_sum(index)
        return lower, lower + self._frequencies[index], self.total

    def symbol_for_cumulative(self, target: int) -> int:
        index = self._tree.find_by_cumulative(target)
        return self.alphabet_min + index

    def update(self, symbol: int) -> None:
        index = int(symbol) - self.alphabet_min
        if index < 0 or index >= self.alphabet_size:
            raise CapxError("The adaptive model cannot update an out-of-alphabet residual.")
        self._frequencies[index] += 1
        self._tree.add(index, 1)
        if self._tree.total >= self.rescale_threshold:
            self._frequencies = [(frequency + 1) // 2 for frequency in self._frequencies]
            self._tree = FenwickTree(self._frequencies)


class _BitWriter:
    def __init__(self):
        self._bytes = bytearray()
        self._partial = 0
        self._bits = 0

    def write_bit(self, bit: int) -> None:
        self._partial = (self._partial << 1) | (1 if bit else 0)
        self._bits += 1
        if self._bits == 8:
            self._bytes.append(self._partial)
            self._partial = 0
            self._bits = 0

    def finish(self) -> bytes:
        if self._bits:
            self._bytes.append(self._partial << (8 - self._bits))
            self._partial = 0
            self._bits = 0
        return bytes(self._bytes)


class _BitReader:
    def __init__(self, data: bytes):
        self._data = data
        self.position = 0

    def read_bit(self) -> int:
        byte_index = self.position >> 3
        if byte_index >= len(self._data):
            self.position += 1
            return 0
        bit = (self._data[byte_index] >> (7 - (self.position & 7))) & 1
        self.position += 1
        return bit


class _RangeEncoder:
    def __init__(self):
        self.low = 0
        self.high = _FULL - 1
        self.pending = 0
        self._writer = _BitWriter()

    def _emit_bit(self, bit: int) -> None:
        self._writer.write_bit(bit)
        while self.pending:
            self._writer.write_bit(1 - bit)
            self.pending -= 1

    def encode(self, cumulative_low: int, cumulative_high: int, total: int) -> None:
        interval = self.high - self.low + 1
        if total <= 0 or total > _MAX_MODEL_TOTAL:
            raise CapxError("The adaptive frequency total exceeds the range coder limit.")
        self.high = self.low + (interval * cumulative_high) // total - 1
        self.low = self.low + (interval * cumulative_low) // total
        if self.high < self.low:
            raise CapxError("The range coder produced an empty interval.")
        while True:
            if self.high < _HALF:
                self._emit_bit(0)
                self.low <<= 1
                self.high = (self.high << 1) | 1
            elif self.low >= _HALF:
                self._emit_bit(1)
                self.low = (self.low - _HALF) << 1
                self.high = ((self.high - _HALF) << 1) | 1
            elif self.low >= _QUARTER and self.high < _THREE_QUARTER:
                self.pending += 1
                self.low = (self.low - _QUARTER) << 1
                self.high = ((self.high - _QUARTER) << 1) | 1
            else:
                break

    def finish(self) -> bytes:
        self.pending += 1
        self._emit_bit(0 if self.low < _QUARTER else 1)
        return self._writer.finish()


class _RangeDecoder:
    def __init__(self, data: bytes):
        if not data:
            raise CapxError("The adaptive range-coded stream is empty.")
        self.low = 0
        self.high = _FULL - 1
        self.code = 0
        self._reader = _BitReader(data)
        for _ in range(RANGE_BITS):
            self.code = (self.code << 1) | self._reader.read_bit()

    def decode(self, model: AdaptiveFrequencyModel) -> int:
        interval = self.high - self.low + 1
        total = model.total
        if total <= 0 or total > _MAX_MODEL_TOTAL:
            raise CapxError("The adaptive frequency total exceeds the range coder limit.")
        target = ((self.code - self.low + 1) * total - 1) // interval
        if target < 0 or target >= total:
            raise CapxError("The range-coded value is outside the active model.")
        symbol = model.symbol_for_cumulative(target)
        cumulative_low, cumulative_high, _ = model.interval_for_symbol(symbol)
        self.high = self.low + (interval * cumulative_high) // total - 1
        self.low = self.low + (interval * cumulative_low) // total
        if self.high < self.low:
            raise CapxError("The range decoder produced an empty interval.")
        while True:
            if self.high < _HALF:
                pass
            elif self.low >= _HALF:
                self.code -= _HALF
                self.low -= _HALF
                self.high -= _HALF
            elif self.low >= _QUARTER and self.high < _THREE_QUARTER:
                self.code -= _QUARTER
                self.low -= _QUARTER
                self.high -= _QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.code = (self.code << 1) | self._reader.read_bit()
        model.update(symbol)
        return symbol


def _model_snapshots(models: Sequence[AdaptiveFrequencyModel]) -> tuple[tuple[int, ...], ...]:
    return tuple(model.frequencies for model in models)


def encode_channel_adaptive(
    channel: np.ndarray,
    *,
    channel_min: int = -255,
    channel_max: int = 255,
    rescale_threshold: int = RESCALE_THRESHOLD,
    diagnostics: _ResidualDiagnostics | None = None,
) -> tuple[bytes, tuple[tuple[int, ...], ...]]:
    if not isinstance(channel, np.ndarray) or channel.ndim != 2:
        raise ValueError("Expected a two-dimensional signed channel.")
    height, width = channel.shape
    if height <= 0 or width <= 0 or not np.issubdtype(channel.dtype, np.integer):
        raise ValueError("Expected a non-empty integer channel.")
    models = [
        AdaptiveFrequencyModel(rescale_threshold=rescale_threshold)
        for _ in range(4)
    ]
    encoder = _RangeEncoder()
    for y in range(height):
        for x in range(width):
            sample = int(channel[y, x])
            if sample < channel_min or sample > channel_max:
                raise CapxError("A channel sample is outside its supported range.")
            prediction = predict_pixel_weighted(x, y, channel)
            residual = sample - prediction
            if residual < RESIDUAL_MIN or residual > RESIDUAL_MAX:
                raise CapxError("A residual is outside the research alphabet.")
            if diagnostics is not None:
                diagnostics.record(x, y, residual)
            context = context_for_pixel(x, y, channel)
            model = models[context]
            cumulative_low, cumulative_high, total = model.interval_for_symbol(residual)
            encoder.encode(cumulative_low, cumulative_high, total)
            model.update(residual)
    return encoder.finish(), _model_snapshots(models)


def decode_channel_adaptive(
    data: bytes,
    height: int,
    width: int,
    *,
    channel_min: int = -255,
    channel_max: int = 255,
    rescale_threshold: int = RESCALE_THRESHOLD,
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    if height <= 0 or width <= 0:
        raise CapxError("The adaptive channel dimensions must be positive.")
    models = [
        AdaptiveFrequencyModel(rescale_threshold=rescale_threshold)
        for _ in range(4)
    ]
    decoder = _RangeDecoder(data)
    channel = np.empty((height, width), dtype=np.int16)
    for y in range(height):
        for x in range(width):
            context = context_for_pixel(x, y, channel)
            residual = decoder.decode(models[context])
            prediction = predict_pixel_weighted(x, y, channel)
            value = prediction + residual
            if value < channel_min or value > channel_max:
                raise CapxError("The decoded channel sample is outside its supported range.")
            channel[y, x] = value
    return channel, _model_snapshots(models)


def _transform_channel(rgb: np.ndarray, channel_index: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    output = np.empty((height, width), dtype=np.int16)
    for y in range(height):
        row = rgb[y]
        red = row[:, 0].astype(np.int32)
        green = row[:, 1].astype(np.int32)
        blue = row[:, 2].astype(np.int32)
        co = red - blue
        temporary = blue + (co >> 1)
        cg = green - temporary
        if channel_index == 0:
            output[y] = temporary + (cg >> 1)
        elif channel_index == 1:
            output[y] = co
        else:
            output[y] = cg
    return output


def predictive_diagnostics(image: np.ndarray) -> dict[str, object]:
    """Return a sampled mean-absolute prediction map and signed residual histogram."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Expected 8-bit grayscale or RGB pixels.")
    if image.ndim == 2:
        channels = 1
        height, width = image.shape
        plane_count = 1
    elif image.ndim == 3 and image.shape[2] == 3:
        channels = 3
        height, width = image.shape[:2]
        plane_count = 3
    else:
        raise ValueError("Expected 8-bit grayscale or RGB pixels.")
    _check_dimensions(height, width)
    diagnostics = _ResidualDiagnostics(width, height, channels)
    for channel_index in range(plane_count):
        plane = (
            image
            if channels == 1
            else _transform_channel(image, channel_index)
        )
        for y in range(height):
            for x in range(width):
                residual = int(plane[y, x]) - predict_pixel_weighted(x, y, plane)
                diagnostics.record(x, y, residual)
        if channels == 3:
            del plane
    return diagnostics.as_dict()


def _untransform_channels(
    channels: Sequence[np.ndarray],
    height: int,
    width: int,
) -> np.ndarray:
    luminance, co, cg = channels
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    for y in range(height):
        y_values = luminance[y].astype(np.int32)
        co_values = co[y].astype(np.int32)
        cg_values = cg[y].astype(np.int32)
        temporary = y_values - (cg_values >> 1)
        green = cg_values + temporary
        blue = temporary - (co_values >> 1)
        red = blue + co_values
        if (
            np.any(red < 0)
            or np.any(red > 255)
            or np.any(green < 0)
            or np.any(green > 255)
            or np.any(blue < 0)
            or np.any(blue > 255)
        ):
            raise CapxError("The decoded YCoCg values are outside the RGB sample range.")
        rgb[y, :, 0] = red
        rgb[y, :, 1] = green
        rgb[y, :, 2] = blue
    return rgb


def _pixel_bytes(image: np.ndarray) -> memoryview:
    if not image.flags.c_contiguous:
        image = np.ascontiguousarray(image)
    return memoryview(image).cast("B")


def _encode_research(
    image: np.ndarray,
    *,
    max_pixels: int,
    max_capx_bytes: int,
    diagnostics: dict[str, object] | None = None,
) -> tuple[bytes, np.ndarray, float, float]:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit grayscale or RGB image array.")
    if image.ndim == 2:
        channels_count = 1
        height, width = image.shape
        color_transform = "none"
    elif image.ndim == 3 and image.shape[2] == 3:
        channels_count = 3
        height, width = image.shape[:2]
        color_transform = _COLOR_TRANSFORM_ID
    else:
        raise ValueError("Expected an 8-bit grayscale or RGB image array.")
    _check_dimensions(height, width, max_pixels)
    if not image.flags.c_contiguous:
        image = np.ascontiguousarray(image)
    pixel_digest = hashlib.sha256(_pixel_bytes(image)).hexdigest()

    compression_started = time.perf_counter()
    residual_diagnostics = (
        _ResidualDiagnostics(width, height, channels_count) if diagnostics is not None else None
    )
    streams = []
    if channels_count == 1:
        stream, _ = encode_channel_adaptive(
            image,
            channel_min=0,
            channel_max=255,
            diagnostics=residual_diagnostics,
        )
        streams.append(stream)
    else:
        for channel_index in range(3):
            plane = _transform_channel(image, channel_index)
            limits = (0, 255) if channel_index == 0 else (-255, 255)
            stream, _ = encode_channel_adaptive(
                plane,
                channel_min=limits[0],
                channel_max=limits[1],
                diagnostics=residual_diagnostics,
            )
            streams.append(stream)
            del plane
    payload = b"".join(streams)
    header = {
        "format": "CAPX-RC",
        "version": 1,
        "codec_version": CODEC_VERSION,
        "width": int(width),
        "height": int(height),
        "channels": channels_count,
        "sample_type": "uint8",
        "color_transform": color_transform,
        "predictor": _PREDICTOR_ID,
        "rounding": "floor",
        "boundary": "zero-neighbors",
        "context_thresholds": list(CONTEXT_THRESHOLDS),
        "context_rule": "abs(left-above)",
        "adaptive_model": {
            "alphabet_min": RESIDUAL_MIN,
            "alphabet_size": RESIDUAL_ALPHABET_SIZE,
            "initial_frequency": INITIAL_FREQUENCY,
            "rescale_threshold": RESCALE_THRESHOLD,
            "rescale_rule": "ceil-half",
        },
        "range_bits": RANGE_BITS,
        "channel_lengths": [len(stream) for stream in streams],
        "pixel_sha256": pixel_digest,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    header_bytes = json.dumps(
        header,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise CapxError("The research CAPX metadata exceeds its size limit.")
    output = VERSIONED_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + payload
    if len(output) > max_capx_bytes:
        raise ResourceLimitError(
            f"The compressed output exceeds the configured {max_capx_bytes:,}-byte limit."
        )
    compression_seconds = time.perf_counter() - compression_started

    decompression_started = time.perf_counter()
    reconstructed = decode_capx(
        output,
        max_pixels=max_pixels,
        max_capx_bytes=max_capx_bytes,
    )
    decompression_seconds = time.perf_counter() - decompression_started
    if (
        reconstructed.shape != image.shape
        or reconstructed.dtype != image.dtype
        or not np.array_equal(image, reconstructed)
    ):
        raise CapxError("CAP-RC+++ failed its pixel-level lossless verification.")
    if diagnostics is not None and residual_diagnostics is not None:
        diagnostics.update(residual_diagnostics.as_dict())
        diagnostics["reconstruction_error_map"] = {
            "width": residual_diagnostics.map_width,
            "height": residual_diagnostics.map_height,
            "scale": 255,
            "values": [0] * (
                residual_diagnostics.map_width * residual_diagnostics.map_height
            ),
        }
    return output, reconstructed, compression_seconds, decompression_seconds


def encode_rgb(
    rgb: np.ndarray,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_capx_bytes: int = MAX_CAPX_BYTES,
    diagnostics: dict[str, object] | None = None,
) -> tuple[bytes, np.ndarray, float, float]:
    """Encode grayscale or RGB uint8 pixels using the research codec."""
    return _encode_research(
        rgb,
        max_pixels=max_pixels,
        max_capx_bytes=max_capx_bytes,
        diagnostics=diagnostics,
    )


def encode_legacy_rgb(
    rgb: np.ndarray,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_capx_bytes: int = MAX_CAPX_BYTES,
) -> tuple[bytes, np.ndarray, float, float]:
    """Explicitly create an unversioned static-model CAPX stream."""
    return legacy_engine.encode_rgb(
        rgb,
        max_pixels=max_pixels,
        max_capx_bytes=max_capx_bytes,
    )


def _decode_research(
    data: bytes,
    *,
    max_pixels: int,
    max_capx_bytes: int,
) -> np.ndarray:
    if len(data) > max_capx_bytes:
        raise ResourceLimitError(
            f"The CAPX file exceeds the configured {max_capx_bytes:,}-byte processing limit."
        )
    if len(data) < len(VERSIONED_MAGIC) + 4 or data[:8] != VERSIONED_MAGIC:
        raise CapxError("The file does not have a supported research CAPX signature.")
    header_length = struct.unpack_from("<I", data, len(VERSIONED_MAGIC))[0]
    if header_length <= 0 or header_length > MAX_HEADER_BYTES:
        raise CapxError("The research CAPX metadata length is invalid.")
    payload_start = len(VERSIONED_MAGIC) + 4 + header_length
    if payload_start > len(data):
        raise CapxError("The research CAPX metadata is truncated.")
    try:
        header = json.loads(data[len(VERSIONED_MAGIC) + 4 : payload_start].decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CapxError("The research CAPX metadata is malformed.") from error
    if not isinstance(header, dict):
        raise CapxError("The research CAPX metadata must be an object.")
    required = {
        "format": "CAPX-RC",
        "version": 1,
        "codec_version": CODEC_VERSION,
        "sample_type": "uint8",
        "predictor": _PREDICTOR_ID,
        "rounding": "floor",
        "boundary": "zero-neighbors",
        "context_thresholds": list(CONTEXT_THRESHOLDS),
        "context_rule": "abs(left-above)",
        "range_bits": RANGE_BITS,
    }
    for key, expected in required.items():
        if header.get(key) != expected:
            raise CapxError(f"The research CAPX {key} value is unsupported.")
    height = header.get("height")
    width = header.get("width")
    channels_count = header.get("channels")
    if (
        not isinstance(height, int)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or isinstance(width, bool)
        or not isinstance(channels_count, int)
        or isinstance(channels_count, bool)
        or channels_count not in (1, 3)
    ):
        raise CapxError("The research CAPX dimensions or channel count are invalid.")
    _check_dimensions(height, width, max_pixels)
    color_transform = "none" if channels_count == 1 else _COLOR_TRANSFORM_ID
    if header.get("color_transform") != color_transform:
        raise CapxError("The research CAPX color transform is unsupported.")
    model_metadata = header.get("adaptive_model")
    expected_model = {
        "alphabet_min": RESIDUAL_MIN,
        "alphabet_size": RESIDUAL_ALPHABET_SIZE,
        "initial_frequency": INITIAL_FREQUENCY,
        "rescale_threshold": RESCALE_THRESHOLD,
        "rescale_rule": "ceil-half",
    }
    if model_metadata != expected_model:
        raise CapxError("The research CAPX adaptive-model configuration is unsupported.")
    lengths = header.get("channel_lengths")
    if (
        not isinstance(lengths, list)
        or len(lengths) != channels_count
        or any(
            not isinstance(length, int) or isinstance(length, bool) or length <= 0
            for length in lengths
        )
        or sum(lengths) != len(data) - payload_start
    ):
        raise CapxError("The research CAPX channel lengths are invalid.")
    payload = data[payload_start:]
    payload_digest = header.get("payload_sha256")
    if (
        not isinstance(payload_digest, str)
        or len(payload_digest) != 64
        or hashlib.sha256(payload).hexdigest() != payload_digest
    ):
        raise CapxError("The research CAPX payload checksum does not match.")
    pixel_digest = header.get("pixel_sha256")
    if not isinstance(pixel_digest, str) or len(pixel_digest) != 64:
        raise CapxError("The research CAPX pixel checksum is invalid.")

    streams = []
    cursor = 0
    for length in lengths:
        streams.append(payload[cursor : cursor + length])
        cursor += length
    if channels_count == 1:
        image, _ = decode_channel_adaptive(
            streams[0],
            height,
            width,
            channel_min=0,
            channel_max=255,
        )
        reconstructed = image.astype(np.uint8)
    else:
        decoded_channels = []
        for channel_index, stream in enumerate(streams):
            limits = (0, 255) if channel_index == 0 else (-255, 255)
            channel, _ = decode_channel_adaptive(
                stream,
                height,
                width,
                channel_min=limits[0],
                channel_max=limits[1],
            )
            decoded_channels.append(channel)
        reconstructed = _untransform_channels(decoded_channels, height, width)
    if hashlib.sha256(_pixel_bytes(reconstructed)).hexdigest() != pixel_digest:
        raise CapxError("The research CAPX reconstructed-pixel checksum does not match.")
    return reconstructed


def decode_capx(
    data: bytes,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
    max_capx_bytes: int = MAX_CAPX_BYTES,
) -> np.ndarray:
    if not isinstance(data, bytes) or not data:
        raise CapxError("The CAPX file is empty or has an invalid byte representation.")
    if data.startswith(VERSIONED_MAGIC):
        return _decode_research(
            data,
            max_pixels=max_pixels,
            max_capx_bytes=max_capx_bytes,
        )
    if data.startswith(b"CAPX"):
        if len(data) > max_capx_bytes:
            raise ResourceLimitError(
                f"The CAPX file exceeds the configured {max_capx_bytes:,}-byte processing limit."
            )
        try:
            return legacy_engine.decode_capx(
                data,
                max_pixels=max_pixels,
                max_capx_bytes=max_capx_bytes,
            )
        except legacy_engine.CapxError:
            raise
    raise CapxError("The file does not have a supported CAPX signature.")


def codec_version(data: bytes | None = None) -> str:
    if data is None or data.startswith(VERSIONED_MAGIC):
        return CODEC_VERSION
    if data.startswith(b"CAPX"):
        return LEGACY_CODEC_VERSION
    return "unknown"
