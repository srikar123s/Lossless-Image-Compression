"""Legacy static-model CAPX codec retained for backwards compatibility."""

import bisect
import io
import struct
import time
from collections import Counter

import numpy as np
from bitarray import bitarray

MAX_IMAGE_PIXELS = 250_000
MAX_FILE_BYTES = 3 * 1024 * 1024
MAX_CAPX_BYTES = 4 * 1024 * 1024
FULL, HALF, QUARTER, THREE_QUARTER = 1 << 24, 1 << 23, 1 << 22, 3 << 22
SCALE = 256


class CapxError(ValueError):
    """Raised when a CAPX file is malformed or exceeds safe limits."""


class RangeEncoder:
    def __init__(self):
        self.low, self.high, self.pending, self.out_bits = 0, FULL - 1, 0, []

    def _emit_bit(self, bit):
        self.out_bits.append(bit)
        while self.pending > 0:
            self.out_bits.append(1 - bit)
            self.pending -= 1

    def encode(self, symbol, cumulative, total):
        interval = self.high - self.low + 1
        self.high = self.low + (interval * cumulative[symbol + 1]) // total - 1
        self.low = self.low + (interval * cumulative[symbol]) // total
        while True:
            if self.high < HALF:
                self._emit_bit(0)
                self.low <<= 1
                self.high = (self.high << 1) | 1
            elif self.low >= HALF:
                self._emit_bit(1)
                self.low = (self.low - HALF) << 1
                self.high = ((self.high - HALF) << 1) | 1
            elif self.low >= QUARTER and self.high < THREE_QUARTER:
                self.pending += 1
                self.low = (self.low - QUARTER) << 1
                self.high = ((self.high - QUARTER) << 1) | 1
            else:
                break

    def finish(self):
        self.pending += 1
        self._emit_bit(0 if self.low < QUARTER else 1)

    def to_bytes(self):
        output = bitarray(self.out_bits)
        while len(output) % 8:
            output.append(0)
        return output.tobytes()


class RangeDecoder:
    def __init__(self, data):
        self.low, self.high, self.code = 0, FULL - 1, 0
        self.data = bitarray(endian="big")
        self.data.frombytes(data)
        self.pos = 0
        for _ in range(24):
            self.code = (self.code << 1) | self._bit()

    def _bit(self):
        if self.pos >= len(self.data):
            return 0
        bit = 1 if self.data[self.pos] else 0
        self.pos += 1
        return bit


def predict_pixel_weighted(x, y, image):
    left = int(image[y, x - 1]) if x > 0 else 0
    above = int(image[y - 1, x]) if y > 0 else 0
    upper_left = int(image[y - 1, x - 1]) if x > 0 and y > 0 else 0
    horizontal_gradient = abs(left - upper_left)
    vertical_gradient = abs(above - upper_left)
    left_weight = SCALE // (1 + vertical_gradient)
    above_weight = SCALE // (1 + horizontal_gradient)
    if left_weight + above_weight:
        return (left * left_weight + above * above_weight) // (
            left_weight + above_weight
        )
    return (left + above) // 2


def context_for_pixel(x, y, image):
    left = int(image[y, x - 1]) if x > 0 else 0
    above = int(image[y - 1, x]) if y > 0 else 0
    gradient = abs(left - above)
    return 0 if gradient < 4 else 1 if gradient < 16 else 2 if gradient < 64 else 3


def rgb_to_ycocg_uint16(image):
    red = image[..., 0].astype(np.int32)
    green = image[..., 1].astype(np.int32)
    blue = image[..., 2].astype(np.int32)
    co = red - blue
    temporary = blue + (co >> 1)
    cg = green - temporary
    luminance = temporary + (cg >> 1)
    return np.stack([luminance, co + 512, cg + 512], axis=2).astype(np.uint16)


def ycocg_to_rgb_uint8(image):
    luminance = image[..., 0].astype(np.int32)
    co = image[..., 1].astype(np.int32) - 512
    cg = image[..., 2].astype(np.int32) - 512
    temporary = luminance - (cg >> 1)
    green = cg + temporary
    blue = temporary - (co >> 1)
    red = blue + co
    return np.clip(np.stack([red, green, blue], axis=2), 0, 255).astype(np.uint8)


def compress_channel_contextual(channel, num_contexts=4, offset=2048):
    height, width = channel.shape
    context_residuals = [[] for _ in range(num_contexts)]

    for y in range(height):
        for x in range(width):
            prediction = predict_pixel_weighted(x, y, channel)
            residual = int(channel[y, x]) - prediction
            context = context_for_pixel(x, y, channel)
            context_residuals[context].append(residual + offset)

    context_symbols, context_counts, context_cumulative, context_totals = [], [], [], []
    context_indexes = []
    for residuals in context_residuals:
        frequencies = Counter(residuals)
        symbols = sorted(frequencies)
        counts = [frequencies[symbol] for symbol in symbols]
        cumulative = [0]
        for count in counts:
            cumulative.append(cumulative[-1] + count)
        context_symbols.append(symbols)
        context_counts.append(counts)
        context_cumulative.append(cumulative)
        context_totals.append(cumulative[-1])
        context_indexes.append({symbol: index for index, symbol in enumerate(symbols)})

    encoder = RangeEncoder()
    for y in range(height):
        for x in range(width):
            prediction = predict_pixel_weighted(x, y, channel)
            symbol = int(channel[y, x]) - prediction + offset
            context = context_for_pixel(x, y, channel)
            encoder.encode(
                context_indexes[context][symbol],
                context_cumulative[context],
                context_totals[context],
            )
    encoder.finish()
    return encoder.to_bytes(), context_symbols, context_counts, offset, height, width


def _decode_channel(data, context_symbols, context_counts, offset, height, width):
    context_cumulative, context_totals = [], []
    for counts in context_counts:
        cumulative = [0]
        for count in counts:
            cumulative.append(cumulative[-1] + count)
        context_cumulative.append(cumulative)
        context_totals.append(cumulative[-1])

    decoder = RangeDecoder(data)
    image = np.zeros((height, width), dtype=np.int32)
    for y in range(height):
        for x in range(width):
            context = context_for_pixel(x, y, image)
            total = context_totals[context]
            if total == 0:
                raise CapxError("The CAPX stream references an empty context.")

            interval = decoder.high - decoder.low + 1
            target = ((decoder.code - decoder.low + 1) * total - 1) // interval
            cumulative = context_cumulative[context]
            symbol_index = bisect.bisect_right(cumulative, target) - 1
            if symbol_index < 0 or symbol_index >= len(context_symbols[context]):
                raise CapxError("The CAPX stream contains an invalid range-coded symbol.")

            decoder.high = (
                decoder.low + (interval * cumulative[symbol_index + 1]) // total - 1
            )
            decoder.low = decoder.low + (interval * cumulative[symbol_index]) // total
            while True:
                if decoder.high < HALF:
                    pass
                elif decoder.low >= HALF:
                    decoder.code -= HALF
                    decoder.low -= HALF
                    decoder.high -= HALF
                elif decoder.low >= QUARTER and decoder.high < THREE_QUARTER:
                    decoder.code -= QUARTER
                    decoder.low -= QUARTER
                    decoder.high -= QUARTER
                else:
                    break
                decoder.low <<= 1
                decoder.high = (decoder.high << 1) | 1
                decoder.code = (decoder.code << 1) | decoder._bit()

            residual = context_symbols[context][symbol_index] - offset
            prediction = predict_pixel_weighted(x, y, image)
            image[y, x] = int(np.clip(prediction + residual, 0, 65535))
    return image


def _check_dimensions(height, width, max_pixels=MAX_IMAGE_PIXELS):
    if height <= 0 or width <= 0 or height * width > max_pixels:
        raise CapxError(
            f"Image dimensions exceed the {max_pixels:,}-pixel processing limit."
        )


def encode_rgb(
    rgb,
    *,
    max_pixels=MAX_IMAGE_PIXELS,
    max_capx_bytes=MAX_CAPX_BYTES,
):
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB image array.")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with three channels.")
    height, width = rgb.shape[:2]
    _check_dimensions(height, width, max_pixels)

    transformed = rgb_to_ycocg_uint16(rgb)
    channels = []
    compression_started = time.perf_counter()
    for channel_index in range(3):
        channels.append(
            compress_channel_contextual(
                transformed[..., channel_index].astype(np.int32)
            )
        )
    compression_seconds = time.perf_counter() - compression_started

    output = io.BytesIO()
    output.write(b"CAPX")
    for data, symbols, counts, offset, channel_height, channel_width in channels:
        output.write(struct.pack("<IIq", channel_height, channel_width, offset))
        for context in range(4):
            output.write(struct.pack("<I", len(symbols[context])))
            for symbol, count in zip(symbols[context], counts[context]):
                output.write(struct.pack("<qq", symbol, count))
        output.write(struct.pack("<I", len(data)))
        output.write(data)
    capx = output.getvalue()
    if len(capx) > max_capx_bytes:
        raise CapxError(
            f"The compressed output exceeds the configured {max_capx_bytes:,}-byte limit."
        )

    decompression_started = time.perf_counter()
    reconstructed = decode_capx(
        capx,
        max_pixels=max_pixels,
        max_capx_bytes=max_capx_bytes,
    )
    decompression_seconds = time.perf_counter() - decompression_started
    if not np.array_equal(rgb, reconstructed):
        raise CapxError("CAP-RC+++ failed its pixel-level lossless verification.")
    return capx, reconstructed, compression_seconds, decompression_seconds


def decode_capx(
    data,
    *,
    max_pixels=MAX_IMAGE_PIXELS,
    max_capx_bytes=MAX_CAPX_BYTES,
):
    if not isinstance(data, bytes) or len(data) < 4 or len(data) > max_capx_bytes:
        raise CapxError(
            f"The CAPX file is empty or exceeds the configured {max_capx_bytes:,}-byte processing limit."
        )
    if data[:4] != b"CAPX":
        raise CapxError("The file does not have the CAPX signature.")

    stream = io.BytesIO(data)
    stream.seek(4)
    recovered_channels = []
    expected_dimensions = None
    for _ in range(3):
        header = stream.read(16)
        if len(header) != 16:
            raise CapxError("The CAPX file is truncated.")
        height, width, offset = struct.unpack("<IIq", header)
        _check_dimensions(height, width, max_pixels)
        if expected_dimensions is None:
            expected_dimensions = (height, width)
        elif expected_dimensions != (height, width):
            raise CapxError("CAPX channel dimensions do not match.")
        if offset < 0 or offset > 65535:
            raise CapxError("The CAPX residual offset is invalid.")

        context_symbols, context_counts = [], []
        total_pixels = 0
        for _ in range(4):
            size_data = stream.read(4)
            if len(size_data) != 4:
                raise CapxError("The CAPX frequency table is truncated.")
            symbol_count = struct.unpack("<I", size_data)[0]
            if symbol_count > min(height * width, 65536):
                raise CapxError("The CAPX frequency table is too large.")
            symbols, counts = [], []
            previous_symbol = None
            for _ in range(symbol_count):
                entry = stream.read(16)
                if len(entry) != 16:
                    raise CapxError("The CAPX frequency table is truncated.")
                symbol, count = struct.unpack("<qq", entry)
                if (
                    symbol < 0
                    or symbol > 4095
                    or count <= 0
                    or (previous_symbol is not None and symbol <= previous_symbol)
                ):
                    raise CapxError("The CAPX frequency table is invalid.")
                symbols.append(symbol)
                counts.append(count)
                previous_symbol = symbol
                total_pixels += count
                if total_pixels > height * width:
                    raise CapxError("The CAPX frequency totals exceed image dimensions.")
            context_symbols.append(symbols)
            context_counts.append(counts)
        if total_pixels != height * width:
            raise CapxError("The CAPX frequency totals do not match image dimensions.")

        length_data = stream.read(4)
        if len(length_data) != 4:
            raise CapxError("The CAPX stream length is missing.")
        stream_length = struct.unpack("<I", length_data)[0]
        if stream_length == 0 or stream_length > max_capx_bytes:
            raise CapxError("The CAPX range-coded stream length is invalid.")
        channel_data = stream.read(stream_length)
        if len(channel_data) != stream_length:
            raise CapxError("The CAPX range-coded stream is truncated.")
        recovered_channels.append(
            _decode_channel(
                channel_data,
                context_symbols,
                context_counts,
                offset,
                height,
                width,
            )
        )

    if stream.read(1):
        raise CapxError("The CAPX file contains unexpected trailing data.")
    transformed = np.stack(recovered_channels, axis=2).astype(np.uint16)
    return ycocg_to_rgb_uint8(transformed)
