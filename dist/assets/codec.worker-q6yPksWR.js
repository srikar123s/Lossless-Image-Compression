var p=`"""Versioned, online-adaptive CAP-RC+++ codec with legacy format dispatch."""\r
\r
from __future__ import annotations\r
\r
import hashlib\r
import json\r
import struct\r
import time\r
from collections.abc import Sequence\r
\r
import numpy as np\r
\r
from . import legacy_engine\r
\r
MAX_IMAGE_PIXELS = legacy_engine.MAX_IMAGE_PIXELS\r
MAX_FILE_BYTES = legacy_engine.MAX_FILE_BYTES\r
MAX_CAPX_BYTES = legacy_engine.MAX_CAPX_BYTES\r
VERSIONED_MAGIC = b"CAPXRC01"\r
CODEC_VERSION = "research-1"\r
LEGACY_CODEC_VERSION = "legacy-static-capx"\r
CONTEXT_THRESHOLDS = (4, 16, 64)\r
RANGE_BITS = 24\r
RESIDUAL_MIN = -510\r
RESIDUAL_MAX = 510\r
RESIDUAL_ALPHABET_SIZE = RESIDUAL_MAX - RESIDUAL_MIN + 1\r
INITIAL_FREQUENCY = 1\r
RESCALE_THRESHOLD = 1 << 15\r
MAX_HEADER_BYTES = 16 * 1024\r
_FULL = 1 << RANGE_BITS\r
_HALF = 1 << (RANGE_BITS - 1)\r
_QUARTER = 1 << (RANGE_BITS - 2)\r
_THREE_QUARTER = 3 << (RANGE_BITS - 2)\r
_MAX_MODEL_TOTAL = 1 << (RANGE_BITS - 2)\r
_PREDICTOR_ID = "inverse-gradient-rational-floor-v1"\r
_COLOR_TRANSFORM_ID = "ycocg-rct-v1"\r
\r
CapxError = legacy_engine.CapxError\r
\r
\r
class ResourceLimitError(CapxError):\r
    """A valid operation cannot run within the configured resource limits."""\r
\r
\r
def _check_dimensions(height: int, width: int, max_pixels: int = MAX_IMAGE_PIXELS) -> None:\r
    if height <= 0 or width <= 0 or height * width > max_pixels:\r
        raise ResourceLimitError(\r
            f"Image dimensions exceed the {max_pixels:,}-pixel processing limit."\r
        )\r
\r
\r
def predict_from_neighbors(left: int, above: int, upper_left: int) -> int:\r
    """Predict using exact reciprocal-gradient weights and floor rounding."""\r
    left = int(left)\r
    above = int(above)\r
    upper_left = int(upper_left)\r
    horizontal_gradient = abs(left - upper_left)\r
    vertical_gradient = abs(above - upper_left)\r
    numerator = left * (1 + horizontal_gradient) + above * (1 + vertical_gradient)\r
    denominator = 2 + horizontal_gradient + vertical_gradient\r
    return numerator // denominator\r
\r
\r
def predict_pixel_weighted(x: int, y: int, image: np.ndarray) -> int:\r
    left = int(image[y, x - 1]) if x > 0 else 0\r
    above = int(image[y - 1, x]) if y > 0 else 0\r
    upper_left = int(image[y - 1, x - 1]) if x > 0 and y > 0 else 0\r
    return predict_from_neighbors(left, above, upper_left)\r
\r
\r
def _context_for_gradient(gradient: int) -> int:\r
    if gradient < 0:\r
        raise ValueError("A context gradient cannot be negative.")\r
    if gradient < CONTEXT_THRESHOLDS[0]:\r
        return 0\r
    if gradient < CONTEXT_THRESHOLDS[1]:\r
        return 1\r
    if gradient < CONTEXT_THRESHOLDS[2]:\r
        return 2\r
    return 3\r
\r
\r
def context_for_pixel(x: int, y: int, image: np.ndarray) -> int:\r
    left = int(image[y, x - 1]) if x > 0 else 0\r
    above = int(image[y - 1, x]) if y > 0 else 0\r
    return _context_for_gradient(abs(left - above))\r
\r
\r
class _ResidualDiagnostics:\r
    def __init__(self, width: int, height: int, channels: int, maximum_side: int = 192):\r
        self.width = width\r
        self.height = height\r
        self.channels = channels\r
        self.x_step = max(1, (width + maximum_side - 1) // maximum_side)\r
        self.y_step = max(1, (height + maximum_side - 1) // maximum_side)\r
        self.map_width = (width + self.x_step - 1) // self.x_step\r
        self.map_height = (height + self.y_step - 1) // self.y_step\r
        self.histogram = np.zeros(RESIDUAL_ALPHABET_SIZE, dtype=np.uint32)\r
        self.residual_map_sum = np.zeros(\r
            (self.map_height, self.map_width), dtype=np.uint32\r
        )\r
\r
    def record(self, x: int, y: int, residual: int) -> None:\r
        self.histogram[residual - RESIDUAL_MIN] += 1\r
        if x % self.x_step == 0 and y % self.y_step == 0:\r
            self.residual_map_sum[y // self.y_step, x // self.x_step] += abs(residual)\r
\r
    def as_dict(self) -> dict[str, object]:\r
        residual_map = self.residual_map_sum // self.channels\r
        return {\r
            "residual_histogram": self.histogram.tolist(),\r
            "residual_map": {\r
                "width": self.map_width,\r
                "height": self.map_height,\r
                "scale": RESIDUAL_MAX,\r
                "values": residual_map.ravel().tolist(),\r
            },\r
            "residual_sample_count": self.width * self.height * self.channels,\r
        }\r
\r
\r
def rgb_to_ycocg_signed(image: np.ndarray) -> np.ndarray:\r
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:\r
        raise ValueError("Expected an 8-bit RGB image.")\r
    red = image[..., 0].astype(np.int32)\r
    green = image[..., 1].astype(np.int32)\r
    blue = image[..., 2].astype(np.int32)\r
    co = red - blue\r
    temporary = blue + (co >> 1)\r
    cg = green - temporary\r
    luminance = temporary + (cg >> 1)\r
    return np.stack((luminance, co, cg), axis=2).astype(np.int16)\r
\r
\r
def ycocg_signed_to_rgb(image: np.ndarray) -> np.ndarray:\r
    if image.ndim != 3 or image.shape[2] != 3:\r
        raise ValueError("Expected three signed YCoCg components.")\r
    luminance = image[..., 0].astype(np.int32)\r
    co = image[..., 1].astype(np.int32)\r
    cg = image[..., 2].astype(np.int32)\r
    temporary = luminance - (cg >> 1)\r
    green = cg + temporary\r
    blue = temporary - (co >> 1)\r
    red = blue + co\r
    if (\r
        np.any(red < 0)\r
        or np.any(red > 255)\r
        or np.any(green < 0)\r
        or np.any(green > 255)\r
        or np.any(blue < 0)\r
        or np.any(blue > 255)\r
    ):\r
        raise CapxError("The decoded YCoCg values are outside the RGB sample range.")\r
    return np.stack((red, green, blue), axis=2).astype(np.uint8)\r
\r
\r
class FenwickTree:\r
    """Mutable prefix-sum tree with O(log n) update and cumulative lookup."""\r
\r
    def __init__(self, frequencies: Sequence[int]):\r
        if not frequencies:\r
            raise ValueError("A Fenwick tree requires at least one frequency.")\r
        if any(frequency <= 0 for frequency in frequencies):\r
            raise ValueError("Fenwick frequencies must be positive.")\r
        self.size = len(frequencies)\r
        self._tree = [0] + list(frequencies)\r
        for index in range(1, self.size + 1):\r
            parent = index + (index & -index)\r
            if parent <= self.size:\r
                self._tree[parent] += self._tree[index]\r
\r
    def prefix_sum(self, end: int) -> int:\r
        if end < 0 or end > self.size:\r
            raise IndexError("Fenwick prefix endpoint is outside the tree.")\r
        total = 0\r
        while end:\r
            total += self._tree[end]\r
            end -= end & -end\r
        return total\r
\r
    @property\r
    def total(self) -> int:\r
        return self.prefix_sum(self.size)\r
\r
    def add(self, index: int, delta: int) -> None:\r
        if index < 0 or index >= self.size:\r
            raise IndexError("Fenwick update index is outside the tree.")\r
        if delta == 0:\r
            return\r
        index += 1\r
        while index <= self.size:\r
            self._tree[index] += delta\r
            index += index & -index\r
\r
    def find_by_cumulative(self, target: int) -> int:\r
        if target < 0 or target >= self.total:\r
            raise ValueError("Cumulative target is outside the Fenwick total.")\r
        index = 0\r
        bit = 1 << (self.size.bit_length() - 1)\r
        remaining = target\r
        while bit:\r
            candidate = index + bit\r
            if candidate <= self.size and self._tree[candidate] <= remaining:\r
                remaining -= self._tree[candidate]\r
                index = candidate\r
            bit >>= 1\r
        if index >= self.size:\r
            raise ValueError("Cumulative lookup did not resolve a symbol.")\r
        return index\r
\r
\r
class AdaptiveFrequencyModel:\r
    """One deterministic context model over a fixed, escape-free residual alphabet."""\r
\r
    def __init__(\r
        self,\r
        alphabet_min: int = RESIDUAL_MIN,\r
        alphabet_size: int = RESIDUAL_ALPHABET_SIZE,\r
        rescale_threshold: int = RESCALE_THRESHOLD,\r
    ):\r
        if alphabet_size <= 0:\r
            raise ValueError("The adaptive model alphabet must be non-empty.")\r
        if rescale_threshold <= alphabet_size:\r
            raise ValueError("The rescale threshold must exceed the initial model total.")\r
        if rescale_threshold > _MAX_MODEL_TOTAL:\r
            raise ValueError("The rescale threshold exceeds the range coder's safe total.")\r
        self.alphabet_min = int(alphabet_min)\r
        self.alphabet_size = int(alphabet_size)\r
        self.rescale_threshold = int(rescale_threshold)\r
        self._frequencies = [INITIAL_FREQUENCY] * self.alphabet_size\r
        self._tree = FenwickTree(self._frequencies)\r
\r
    @property\r
    def total(self) -> int:\r
        return self._tree.total\r
\r
    @property\r
    def frequencies(self) -> tuple[int, ...]:\r
        return tuple(self._frequencies)\r
\r
    def frequency(self, symbol: int) -> int:\r
        index = int(symbol) - self.alphabet_min\r
        if index < 0 or index >= self.alphabet_size:\r
            raise CapxError("The requested residual is outside the adaptive model alphabet.")\r
        return self._frequencies[index]\r
\r
    def interval_for_symbol(self, symbol: int) -> tuple[int, int, int]:\r
        index = int(symbol) - self.alphabet_min\r
        if index < 0 or index >= self.alphabet_size:\r
            raise CapxError(\r
                f"Residual {symbol} is outside the adaptive model alphabet "\r
                f"[{self.alphabet_min}, {self.alphabet_min + self.alphabet_size - 1}]."\r
            )\r
        lower = self._tree.prefix_sum(index)\r
        return lower, lower + self._frequencies[index], self.total\r
\r
    def symbol_for_cumulative(self, target: int) -> int:\r
        index = self._tree.find_by_cumulative(target)\r
        return self.alphabet_min + index\r
\r
    def update(self, symbol: int) -> None:\r
        index = int(symbol) - self.alphabet_min\r
        if index < 0 or index >= self.alphabet_size:\r
            raise CapxError("The adaptive model cannot update an out-of-alphabet residual.")\r
        self._frequencies[index] += 1\r
        self._tree.add(index, 1)\r
        if self._tree.total >= self.rescale_threshold:\r
            self._frequencies = [(frequency + 1) // 2 for frequency in self._frequencies]\r
            self._tree = FenwickTree(self._frequencies)\r
\r
\r
class _BitWriter:\r
    def __init__(self):\r
        self._bytes = bytearray()\r
        self._partial = 0\r
        self._bits = 0\r
\r
    def write_bit(self, bit: int) -> None:\r
        self._partial = (self._partial << 1) | (1 if bit else 0)\r
        self._bits += 1\r
        if self._bits == 8:\r
            self._bytes.append(self._partial)\r
            self._partial = 0\r
            self._bits = 0\r
\r
    def finish(self) -> bytes:\r
        if self._bits:\r
            self._bytes.append(self._partial << (8 - self._bits))\r
            self._partial = 0\r
            self._bits = 0\r
        return bytes(self._bytes)\r
\r
\r
class _BitReader:\r
    def __init__(self, data: bytes):\r
        self._data = data\r
        self.position = 0\r
\r
    def read_bit(self) -> int:\r
        byte_index = self.position >> 3\r
        if byte_index >= len(self._data):\r
            self.position += 1\r
            return 0\r
        bit = (self._data[byte_index] >> (7 - (self.position & 7))) & 1\r
        self.position += 1\r
        return bit\r
\r
\r
class _RangeEncoder:\r
    def __init__(self):\r
        self.low = 0\r
        self.high = _FULL - 1\r
        self.pending = 0\r
        self._writer = _BitWriter()\r
\r
    def _emit_bit(self, bit: int) -> None:\r
        self._writer.write_bit(bit)\r
        while self.pending:\r
            self._writer.write_bit(1 - bit)\r
            self.pending -= 1\r
\r
    def encode(self, cumulative_low: int, cumulative_high: int, total: int) -> None:\r
        interval = self.high - self.low + 1\r
        if total <= 0 or total > _MAX_MODEL_TOTAL:\r
            raise CapxError("The adaptive frequency total exceeds the range coder limit.")\r
        self.high = self.low + (interval * cumulative_high) // total - 1\r
        self.low = self.low + (interval * cumulative_low) // total\r
        if self.high < self.low:\r
            raise CapxError("The range coder produced an empty interval.")\r
        while True:\r
            if self.high < _HALF:\r
                self._emit_bit(0)\r
                self.low <<= 1\r
                self.high = (self.high << 1) | 1\r
            elif self.low >= _HALF:\r
                self._emit_bit(1)\r
                self.low = (self.low - _HALF) << 1\r
                self.high = ((self.high - _HALF) << 1) | 1\r
            elif self.low >= _QUARTER and self.high < _THREE_QUARTER:\r
                self.pending += 1\r
                self.low = (self.low - _QUARTER) << 1\r
                self.high = ((self.high - _QUARTER) << 1) | 1\r
            else:\r
                break\r
\r
    def finish(self) -> bytes:\r
        self.pending += 1\r
        self._emit_bit(0 if self.low < _QUARTER else 1)\r
        return self._writer.finish()\r
\r
\r
class _RangeDecoder:\r
    def __init__(self, data: bytes):\r
        if not data:\r
            raise CapxError("The adaptive range-coded stream is empty.")\r
        self.low = 0\r
        self.high = _FULL - 1\r
        self.code = 0\r
        self._reader = _BitReader(data)\r
        for _ in range(RANGE_BITS):\r
            self.code = (self.code << 1) | self._reader.read_bit()\r
\r
    def decode(self, model: AdaptiveFrequencyModel) -> int:\r
        interval = self.high - self.low + 1\r
        total = model.total\r
        if total <= 0 or total > _MAX_MODEL_TOTAL:\r
            raise CapxError("The adaptive frequency total exceeds the range coder limit.")\r
        target = ((self.code - self.low + 1) * total - 1) // interval\r
        if target < 0 or target >= total:\r
            raise CapxError("The range-coded value is outside the active model.")\r
        symbol = model.symbol_for_cumulative(target)\r
        cumulative_low, cumulative_high, _ = model.interval_for_symbol(symbol)\r
        self.high = self.low + (interval * cumulative_high) // total - 1\r
        self.low = self.low + (interval * cumulative_low) // total\r
        if self.high < self.low:\r
            raise CapxError("The range decoder produced an empty interval.")\r
        while True:\r
            if self.high < _HALF:\r
                pass\r
            elif self.low >= _HALF:\r
                self.code -= _HALF\r
                self.low -= _HALF\r
                self.high -= _HALF\r
            elif self.low >= _QUARTER and self.high < _THREE_QUARTER:\r
                self.code -= _QUARTER\r
                self.low -= _QUARTER\r
                self.high -= _QUARTER\r
            else:\r
                break\r
            self.low <<= 1\r
            self.high = (self.high << 1) | 1\r
            self.code = (self.code << 1) | self._reader.read_bit()\r
        model.update(symbol)\r
        return symbol\r
\r
\r
def _model_snapshots(models: Sequence[AdaptiveFrequencyModel]) -> tuple[tuple[int, ...], ...]:\r
    return tuple(model.frequencies for model in models)\r
\r
\r
def encode_channel_adaptive(\r
    channel: np.ndarray,\r
    *,\r
    channel_min: int = -255,\r
    channel_max: int = 255,\r
    rescale_threshold: int = RESCALE_THRESHOLD,\r
    diagnostics: _ResidualDiagnostics | None = None,\r
) -> tuple[bytes, tuple[tuple[int, ...], ...]]:\r
    if not isinstance(channel, np.ndarray) or channel.ndim != 2:\r
        raise ValueError("Expected a two-dimensional signed channel.")\r
    height, width = channel.shape\r
    if height <= 0 or width <= 0 or not np.issubdtype(channel.dtype, np.integer):\r
        raise ValueError("Expected a non-empty integer channel.")\r
    models = [\r
        AdaptiveFrequencyModel(rescale_threshold=rescale_threshold)\r
        for _ in range(4)\r
    ]\r
    encoder = _RangeEncoder()\r
    for y in range(height):\r
        for x in range(width):\r
            sample = int(channel[y, x])\r
            if sample < channel_min or sample > channel_max:\r
                raise CapxError("A channel sample is outside its supported range.")\r
            prediction = predict_pixel_weighted(x, y, channel)\r
            residual = sample - prediction\r
            if residual < RESIDUAL_MIN or residual > RESIDUAL_MAX:\r
                raise CapxError("A residual is outside the research alphabet.")\r
            if diagnostics is not None:\r
                diagnostics.record(x, y, residual)\r
            context = context_for_pixel(x, y, channel)\r
            model = models[context]\r
            cumulative_low, cumulative_high, total = model.interval_for_symbol(residual)\r
            encoder.encode(cumulative_low, cumulative_high, total)\r
            model.update(residual)\r
    return encoder.finish(), _model_snapshots(models)\r
\r
\r
def decode_channel_adaptive(\r
    data: bytes,\r
    height: int,\r
    width: int,\r
    *,\r
    channel_min: int = -255,\r
    channel_max: int = 255,\r
    rescale_threshold: int = RESCALE_THRESHOLD,\r
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:\r
    if height <= 0 or width <= 0:\r
        raise CapxError("The adaptive channel dimensions must be positive.")\r
    models = [\r
        AdaptiveFrequencyModel(rescale_threshold=rescale_threshold)\r
        for _ in range(4)\r
    ]\r
    decoder = _RangeDecoder(data)\r
    channel = np.empty((height, width), dtype=np.int16)\r
    for y in range(height):\r
        for x in range(width):\r
            context = context_for_pixel(x, y, channel)\r
            residual = decoder.decode(models[context])\r
            prediction = predict_pixel_weighted(x, y, channel)\r
            value = prediction + residual\r
            if value < channel_min or value > channel_max:\r
                raise CapxError("The decoded channel sample is outside its supported range.")\r
            channel[y, x] = value\r
    return channel, _model_snapshots(models)\r
\r
\r
def _transform_channel(rgb: np.ndarray, channel_index: int) -> np.ndarray:\r
    height, width = rgb.shape[:2]\r
    output = np.empty((height, width), dtype=np.int16)\r
    for y in range(height):\r
        row = rgb[y]\r
        red = row[:, 0].astype(np.int32)\r
        green = row[:, 1].astype(np.int32)\r
        blue = row[:, 2].astype(np.int32)\r
        co = red - blue\r
        temporary = blue + (co >> 1)\r
        cg = green - temporary\r
        if channel_index == 0:\r
            output[y] = temporary + (cg >> 1)\r
        elif channel_index == 1:\r
            output[y] = co\r
        else:\r
            output[y] = cg\r
    return output\r
\r
\r
def predictive_diagnostics(image: np.ndarray) -> dict[str, object]:\r
    """Return a sampled mean-absolute prediction map and signed residual histogram."""\r
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:\r
        raise ValueError("Expected 8-bit grayscale or RGB pixels.")\r
    if image.ndim == 2:\r
        channels = 1\r
        height, width = image.shape\r
        plane_count = 1\r
    elif image.ndim == 3 and image.shape[2] == 3:\r
        channels = 3\r
        height, width = image.shape[:2]\r
        plane_count = 3\r
    else:\r
        raise ValueError("Expected 8-bit grayscale or RGB pixels.")\r
    _check_dimensions(height, width)\r
    diagnostics = _ResidualDiagnostics(width, height, channels)\r
    for channel_index in range(plane_count):\r
        plane = (\r
            image\r
            if channels == 1\r
            else _transform_channel(image, channel_index)\r
        )\r
        for y in range(height):\r
            for x in range(width):\r
                residual = int(plane[y, x]) - predict_pixel_weighted(x, y, plane)\r
                diagnostics.record(x, y, residual)\r
        if channels == 3:\r
            del plane\r
    return diagnostics.as_dict()\r
\r
\r
def _untransform_channels(\r
    channels: Sequence[np.ndarray],\r
    height: int,\r
    width: int,\r
) -> np.ndarray:\r
    luminance, co, cg = channels\r
    rgb = np.empty((height, width, 3), dtype=np.uint8)\r
    for y in range(height):\r
        y_values = luminance[y].astype(np.int32)\r
        co_values = co[y].astype(np.int32)\r
        cg_values = cg[y].astype(np.int32)\r
        temporary = y_values - (cg_values >> 1)\r
        green = cg_values + temporary\r
        blue = temporary - (co_values >> 1)\r
        red = blue + co_values\r
        if (\r
            np.any(red < 0)\r
            or np.any(red > 255)\r
            or np.any(green < 0)\r
            or np.any(green > 255)\r
            or np.any(blue < 0)\r
            or np.any(blue > 255)\r
        ):\r
            raise CapxError("The decoded YCoCg values are outside the RGB sample range.")\r
        rgb[y, :, 0] = red\r
        rgb[y, :, 1] = green\r
        rgb[y, :, 2] = blue\r
    return rgb\r
\r
\r
def _pixel_bytes(image: np.ndarray) -> memoryview:\r
    if not image.flags.c_contiguous:\r
        image = np.ascontiguousarray(image)\r
    return memoryview(image).cast("B")\r
\r
\r
def _encode_research(\r
    image: np.ndarray,\r
    *,\r
    max_pixels: int,\r
    max_capx_bytes: int,\r
    diagnostics: dict[str, object] | None = None,\r
) -> tuple[bytes, np.ndarray, float, float]:\r
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:\r
        raise ValueError("Expected an 8-bit grayscale or RGB image array.")\r
    if image.ndim == 2:\r
        channels_count = 1\r
        height, width = image.shape\r
        color_transform = "none"\r
    elif image.ndim == 3 and image.shape[2] == 3:\r
        channels_count = 3\r
        height, width = image.shape[:2]\r
        color_transform = _COLOR_TRANSFORM_ID\r
    else:\r
        raise ValueError("Expected an 8-bit grayscale or RGB image array.")\r
    _check_dimensions(height, width, max_pixels)\r
    if not image.flags.c_contiguous:\r
        image = np.ascontiguousarray(image)\r
    pixel_digest = hashlib.sha256(_pixel_bytes(image)).hexdigest()\r
\r
    compression_started = time.perf_counter()\r
    residual_diagnostics = (\r
        _ResidualDiagnostics(width, height, channels_count) if diagnostics is not None else None\r
    )\r
    streams = []\r
    if channels_count == 1:\r
        stream, _ = encode_channel_adaptive(\r
            image,\r
            channel_min=0,\r
            channel_max=255,\r
            diagnostics=residual_diagnostics,\r
        )\r
        streams.append(stream)\r
    else:\r
        for channel_index in range(3):\r
            plane = _transform_channel(image, channel_index)\r
            limits = (0, 255) if channel_index == 0 else (-255, 255)\r
            stream, _ = encode_channel_adaptive(\r
                plane,\r
                channel_min=limits[0],\r
                channel_max=limits[1],\r
                diagnostics=residual_diagnostics,\r
            )\r
            streams.append(stream)\r
            del plane\r
    payload = b"".join(streams)\r
    header = {\r
        "format": "CAPX-RC",\r
        "version": 1,\r
        "codec_version": CODEC_VERSION,\r
        "width": int(width),\r
        "height": int(height),\r
        "channels": channels_count,\r
        "sample_type": "uint8",\r
        "color_transform": color_transform,\r
        "predictor": _PREDICTOR_ID,\r
        "rounding": "floor",\r
        "boundary": "zero-neighbors",\r
        "context_thresholds": list(CONTEXT_THRESHOLDS),\r
        "context_rule": "abs(left-above)",\r
        "adaptive_model": {\r
            "alphabet_min": RESIDUAL_MIN,\r
            "alphabet_size": RESIDUAL_ALPHABET_SIZE,\r
            "initial_frequency": INITIAL_FREQUENCY,\r
            "rescale_threshold": RESCALE_THRESHOLD,\r
            "rescale_rule": "ceil-half",\r
        },\r
        "range_bits": RANGE_BITS,\r
        "channel_lengths": [len(stream) for stream in streams],\r
        "pixel_sha256": pixel_digest,\r
        "payload_sha256": hashlib.sha256(payload).hexdigest(),\r
    }\r
    header_bytes = json.dumps(\r
        header,\r
        sort_keys=True,\r
        separators=(",", ":"),\r
    ).encode("ascii")\r
    if len(header_bytes) > MAX_HEADER_BYTES:\r
        raise CapxError("The research CAPX metadata exceeds its size limit.")\r
    output = VERSIONED_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + payload\r
    if len(output) > max_capx_bytes:\r
        raise ResourceLimitError(\r
            f"The compressed output exceeds the configured {max_capx_bytes:,}-byte limit."\r
        )\r
    compression_seconds = time.perf_counter() - compression_started\r
\r
    decompression_started = time.perf_counter()\r
    reconstructed = decode_capx(\r
        output,\r
        max_pixels=max_pixels,\r
        max_capx_bytes=max_capx_bytes,\r
    )\r
    decompression_seconds = time.perf_counter() - decompression_started\r
    if (\r
        reconstructed.shape != image.shape\r
        or reconstructed.dtype != image.dtype\r
        or not np.array_equal(image, reconstructed)\r
    ):\r
        raise CapxError("CAP-RC+++ failed its pixel-level lossless verification.")\r
    if diagnostics is not None and residual_diagnostics is not None:\r
        diagnostics.update(residual_diagnostics.as_dict())\r
        diagnostics["reconstruction_error_map"] = {\r
            "width": residual_diagnostics.map_width,\r
            "height": residual_diagnostics.map_height,\r
            "scale": 255,\r
            "values": [0] * (\r
                residual_diagnostics.map_width * residual_diagnostics.map_height\r
            ),\r
        }\r
    return output, reconstructed, compression_seconds, decompression_seconds\r
\r
\r
def encode_rgb(\r
    rgb: np.ndarray,\r
    *,\r
    max_pixels: int = MAX_IMAGE_PIXELS,\r
    max_capx_bytes: int = MAX_CAPX_BYTES,\r
    diagnostics: dict[str, object] | None = None,\r
) -> tuple[bytes, np.ndarray, float, float]:\r
    """Encode grayscale or RGB uint8 pixels using the research codec."""\r
    return _encode_research(\r
        rgb,\r
        max_pixels=max_pixels,\r
        max_capx_bytes=max_capx_bytes,\r
        diagnostics=diagnostics,\r
    )\r
\r
\r
def encode_legacy_rgb(\r
    rgb: np.ndarray,\r
    *,\r
    max_pixels: int = MAX_IMAGE_PIXELS,\r
    max_capx_bytes: int = MAX_CAPX_BYTES,\r
) -> tuple[bytes, np.ndarray, float, float]:\r
    """Explicitly create an unversioned static-model CAPX stream."""\r
    return legacy_engine.encode_rgb(\r
        rgb,\r
        max_pixels=max_pixels,\r
        max_capx_bytes=max_capx_bytes,\r
    )\r
\r
\r
def _decode_research(\r
    data: bytes,\r
    *,\r
    max_pixels: int,\r
    max_capx_bytes: int,\r
) -> np.ndarray:\r
    if len(data) > max_capx_bytes:\r
        raise ResourceLimitError(\r
            f"The CAPX file exceeds the configured {max_capx_bytes:,}-byte processing limit."\r
        )\r
    if len(data) < len(VERSIONED_MAGIC) + 4 or data[:8] != VERSIONED_MAGIC:\r
        raise CapxError("The file does not have a supported research CAPX signature.")\r
    header_length = struct.unpack_from("<I", data, len(VERSIONED_MAGIC))[0]\r
    if header_length <= 0 or header_length > MAX_HEADER_BYTES:\r
        raise CapxError("The research CAPX metadata length is invalid.")\r
    payload_start = len(VERSIONED_MAGIC) + 4 + header_length\r
    if payload_start > len(data):\r
        raise CapxError("The research CAPX metadata is truncated.")\r
    try:\r
        header = json.loads(data[len(VERSIONED_MAGIC) + 4 : payload_start].decode("ascii"))\r
    except (UnicodeDecodeError, json.JSONDecodeError) as error:\r
        raise CapxError("The research CAPX metadata is malformed.") from error\r
    if not isinstance(header, dict):\r
        raise CapxError("The research CAPX metadata must be an object.")\r
    required = {\r
        "format": "CAPX-RC",\r
        "version": 1,\r
        "codec_version": CODEC_VERSION,\r
        "sample_type": "uint8",\r
        "predictor": _PREDICTOR_ID,\r
        "rounding": "floor",\r
        "boundary": "zero-neighbors",\r
        "context_thresholds": list(CONTEXT_THRESHOLDS),\r
        "context_rule": "abs(left-above)",\r
        "range_bits": RANGE_BITS,\r
    }\r
    for key, expected in required.items():\r
        if header.get(key) != expected:\r
            raise CapxError(f"The research CAPX {key} value is unsupported.")\r
    height = header.get("height")\r
    width = header.get("width")\r
    channels_count = header.get("channels")\r
    if (\r
        not isinstance(height, int)\r
        or isinstance(height, bool)\r
        or not isinstance(width, int)\r
        or isinstance(width, bool)\r
        or not isinstance(channels_count, int)\r
        or isinstance(channels_count, bool)\r
        or channels_count not in (1, 3)\r
    ):\r
        raise CapxError("The research CAPX dimensions or channel count are invalid.")\r
    _check_dimensions(height, width, max_pixels)\r
    color_transform = "none" if channels_count == 1 else _COLOR_TRANSFORM_ID\r
    if header.get("color_transform") != color_transform:\r
        raise CapxError("The research CAPX color transform is unsupported.")\r
    model_metadata = header.get("adaptive_model")\r
    expected_model = {\r
        "alphabet_min": RESIDUAL_MIN,\r
        "alphabet_size": RESIDUAL_ALPHABET_SIZE,\r
        "initial_frequency": INITIAL_FREQUENCY,\r
        "rescale_threshold": RESCALE_THRESHOLD,\r
        "rescale_rule": "ceil-half",\r
    }\r
    if model_metadata != expected_model:\r
        raise CapxError("The research CAPX adaptive-model configuration is unsupported.")\r
    lengths = header.get("channel_lengths")\r
    if (\r
        not isinstance(lengths, list)\r
        or len(lengths) != channels_count\r
        or any(\r
            not isinstance(length, int) or isinstance(length, bool) or length <= 0\r
            for length in lengths\r
        )\r
        or sum(lengths) != len(data) - payload_start\r
    ):\r
        raise CapxError("The research CAPX channel lengths are invalid.")\r
    payload = data[payload_start:]\r
    payload_digest = header.get("payload_sha256")\r
    if (\r
        not isinstance(payload_digest, str)\r
        or len(payload_digest) != 64\r
        or hashlib.sha256(payload).hexdigest() != payload_digest\r
    ):\r
        raise CapxError("The research CAPX payload checksum does not match.")\r
    pixel_digest = header.get("pixel_sha256")\r
    if not isinstance(pixel_digest, str) or len(pixel_digest) != 64:\r
        raise CapxError("The research CAPX pixel checksum is invalid.")\r
\r
    streams = []\r
    cursor = 0\r
    for length in lengths:\r
        streams.append(payload[cursor : cursor + length])\r
        cursor += length\r
    if channels_count == 1:\r
        image, _ = decode_channel_adaptive(\r
            streams[0],\r
            height,\r
            width,\r
            channel_min=0,\r
            channel_max=255,\r
        )\r
        reconstructed = image.astype(np.uint8)\r
    else:\r
        decoded_channels = []\r
        for channel_index, stream in enumerate(streams):\r
            limits = (0, 255) if channel_index == 0 else (-255, 255)\r
            channel, _ = decode_channel_adaptive(\r
                stream,\r
                height,\r
                width,\r
                channel_min=limits[0],\r
                channel_max=limits[1],\r
            )\r
            decoded_channels.append(channel)\r
        reconstructed = _untransform_channels(decoded_channels, height, width)\r
    if hashlib.sha256(_pixel_bytes(reconstructed)).hexdigest() != pixel_digest:\r
        raise CapxError("The research CAPX reconstructed-pixel checksum does not match.")\r
    return reconstructed\r
\r
\r
def decode_capx(\r
    data: bytes,\r
    *,\r
    max_pixels: int = MAX_IMAGE_PIXELS,\r
    max_capx_bytes: int = MAX_CAPX_BYTES,\r
) -> np.ndarray:\r
    if not isinstance(data, bytes) or not data:\r
        raise CapxError("The CAPX file is empty or has an invalid byte representation.")\r
    if data.startswith(VERSIONED_MAGIC):\r
        return _decode_research(\r
            data,\r
            max_pixels=max_pixels,\r
            max_capx_bytes=max_capx_bytes,\r
        )\r
    if data.startswith(b"CAPX"):\r
        if len(data) > max_capx_bytes:\r
            raise ResourceLimitError(\r
                f"The CAPX file exceeds the configured {max_capx_bytes:,}-byte processing limit."\r
            )\r
        try:\r
            return legacy_engine.decode_capx(\r
                data,\r
                max_pixels=max_pixels,\r
                max_capx_bytes=max_capx_bytes,\r
            )\r
        except legacy_engine.CapxError:\r
            raise\r
    raise CapxError("The file does not have a supported CAPX signature.")\r
\r
\r
def codec_version(data: bytes | None = None) -> str:\r
    if data is None or data.startswith(VERSIONED_MAGIC):\r
        return CODEC_VERSION\r
    if data.startswith(b"CAPX"):\r
        return LEGACY_CODEC_VERSION\r
    return "unknown"\r
`,h=`"""Legacy static-model CAPX codec retained for backwards compatibility."""\r
\r
import bisect\r
import io\r
import struct\r
import time\r
from collections import Counter\r
\r
import numpy as np\r
from bitarray import bitarray\r
\r
MAX_IMAGE_PIXELS = 250_000\r
MAX_FILE_BYTES = 3 * 1024 * 1024\r
MAX_CAPX_BYTES = 4 * 1024 * 1024\r
FULL, HALF, QUARTER, THREE_QUARTER = 1 << 24, 1 << 23, 1 << 22, 3 << 22\r
SCALE = 256\r
\r
\r
class CapxError(ValueError):\r
    """Raised when a CAPX file is malformed or exceeds safe limits."""\r
\r
\r
class RangeEncoder:\r
    def __init__(self):\r
        self.low, self.high, self.pending, self.out_bits = 0, FULL - 1, 0, []\r
\r
    def _emit_bit(self, bit):\r
        self.out_bits.append(bit)\r
        while self.pending > 0:\r
            self.out_bits.append(1 - bit)\r
            self.pending -= 1\r
\r
    def encode(self, symbol, cumulative, total):\r
        interval = self.high - self.low + 1\r
        self.high = self.low + (interval * cumulative[symbol + 1]) // total - 1\r
        self.low = self.low + (interval * cumulative[symbol]) // total\r
        while True:\r
            if self.high < HALF:\r
                self._emit_bit(0)\r
                self.low <<= 1\r
                self.high = (self.high << 1) | 1\r
            elif self.low >= HALF:\r
                self._emit_bit(1)\r
                self.low = (self.low - HALF) << 1\r
                self.high = ((self.high - HALF) << 1) | 1\r
            elif self.low >= QUARTER and self.high < THREE_QUARTER:\r
                self.pending += 1\r
                self.low = (self.low - QUARTER) << 1\r
                self.high = ((self.high - QUARTER) << 1) | 1\r
            else:\r
                break\r
\r
    def finish(self):\r
        self.pending += 1\r
        self._emit_bit(0 if self.low < QUARTER else 1)\r
\r
    def to_bytes(self):\r
        output = bitarray(self.out_bits)\r
        while len(output) % 8:\r
            output.append(0)\r
        return output.tobytes()\r
\r
\r
class RangeDecoder:\r
    def __init__(self, data):\r
        self.low, self.high, self.code = 0, FULL - 1, 0\r
        self.data = bitarray(endian="big")\r
        self.data.frombytes(data)\r
        self.pos = 0\r
        for _ in range(24):\r
            self.code = (self.code << 1) | self._bit()\r
\r
    def _bit(self):\r
        if self.pos >= len(self.data):\r
            return 0\r
        bit = 1 if self.data[self.pos] else 0\r
        self.pos += 1\r
        return bit\r
\r
\r
def predict_pixel_weighted(x, y, image):\r
    left = int(image[y, x - 1]) if x > 0 else 0\r
    above = int(image[y - 1, x]) if y > 0 else 0\r
    upper_left = int(image[y - 1, x - 1]) if x > 0 and y > 0 else 0\r
    horizontal_gradient = abs(left - upper_left)\r
    vertical_gradient = abs(above - upper_left)\r
    left_weight = SCALE // (1 + vertical_gradient)\r
    above_weight = SCALE // (1 + horizontal_gradient)\r
    if left_weight + above_weight:\r
        return (left * left_weight + above * above_weight) // (\r
            left_weight + above_weight\r
        )\r
    return (left + above) // 2\r
\r
\r
def context_for_pixel(x, y, image):\r
    left = int(image[y, x - 1]) if x > 0 else 0\r
    above = int(image[y - 1, x]) if y > 0 else 0\r
    gradient = abs(left - above)\r
    return 0 if gradient < 4 else 1 if gradient < 16 else 2 if gradient < 64 else 3\r
\r
\r
def rgb_to_ycocg_uint16(image):\r
    red = image[..., 0].astype(np.int32)\r
    green = image[..., 1].astype(np.int32)\r
    blue = image[..., 2].astype(np.int32)\r
    co = red - blue\r
    temporary = blue + (co >> 1)\r
    cg = green - temporary\r
    luminance = temporary + (cg >> 1)\r
    return np.stack([luminance, co + 512, cg + 512], axis=2).astype(np.uint16)\r
\r
\r
def ycocg_to_rgb_uint8(image):\r
    luminance = image[..., 0].astype(np.int32)\r
    co = image[..., 1].astype(np.int32) - 512\r
    cg = image[..., 2].astype(np.int32) - 512\r
    temporary = luminance - (cg >> 1)\r
    green = cg + temporary\r
    blue = temporary - (co >> 1)\r
    red = blue + co\r
    return np.clip(np.stack([red, green, blue], axis=2), 0, 255).astype(np.uint8)\r
\r
\r
def compress_channel_contextual(channel, num_contexts=4, offset=2048):\r
    height, width = channel.shape\r
    context_residuals = [[] for _ in range(num_contexts)]\r
\r
    for y in range(height):\r
        for x in range(width):\r
            prediction = predict_pixel_weighted(x, y, channel)\r
            residual = int(channel[y, x]) - prediction\r
            context = context_for_pixel(x, y, channel)\r
            context_residuals[context].append(residual + offset)\r
\r
    context_symbols, context_counts, context_cumulative, context_totals = [], [], [], []\r
    context_indexes = []\r
    for residuals in context_residuals:\r
        frequencies = Counter(residuals)\r
        symbols = sorted(frequencies)\r
        counts = [frequencies[symbol] for symbol in symbols]\r
        cumulative = [0]\r
        for count in counts:\r
            cumulative.append(cumulative[-1] + count)\r
        context_symbols.append(symbols)\r
        context_counts.append(counts)\r
        context_cumulative.append(cumulative)\r
        context_totals.append(cumulative[-1])\r
        context_indexes.append({symbol: index for index, symbol in enumerate(symbols)})\r
\r
    encoder = RangeEncoder()\r
    for y in range(height):\r
        for x in range(width):\r
            prediction = predict_pixel_weighted(x, y, channel)\r
            symbol = int(channel[y, x]) - prediction + offset\r
            context = context_for_pixel(x, y, channel)\r
            encoder.encode(\r
                context_indexes[context][symbol],\r
                context_cumulative[context],\r
                context_totals[context],\r
            )\r
    encoder.finish()\r
    return encoder.to_bytes(), context_symbols, context_counts, offset, height, width\r
\r
\r
def _decode_channel(data, context_symbols, context_counts, offset, height, width):\r
    context_cumulative, context_totals = [], []\r
    for counts in context_counts:\r
        cumulative = [0]\r
        for count in counts:\r
            cumulative.append(cumulative[-1] + count)\r
        context_cumulative.append(cumulative)\r
        context_totals.append(cumulative[-1])\r
\r
    decoder = RangeDecoder(data)\r
    image = np.zeros((height, width), dtype=np.int32)\r
    for y in range(height):\r
        for x in range(width):\r
            context = context_for_pixel(x, y, image)\r
            total = context_totals[context]\r
            if total == 0:\r
                raise CapxError("The CAPX stream references an empty context.")\r
\r
            interval = decoder.high - decoder.low + 1\r
            target = ((decoder.code - decoder.low + 1) * total - 1) // interval\r
            cumulative = context_cumulative[context]\r
            symbol_index = bisect.bisect_right(cumulative, target) - 1\r
            if symbol_index < 0 or symbol_index >= len(context_symbols[context]):\r
                raise CapxError("The CAPX stream contains an invalid range-coded symbol.")\r
\r
            decoder.high = (\r
                decoder.low + (interval * cumulative[symbol_index + 1]) // total - 1\r
            )\r
            decoder.low = decoder.low + (interval * cumulative[symbol_index]) // total\r
            while True:\r
                if decoder.high < HALF:\r
                    pass\r
                elif decoder.low >= HALF:\r
                    decoder.code -= HALF\r
                    decoder.low -= HALF\r
                    decoder.high -= HALF\r
                elif decoder.low >= QUARTER and decoder.high < THREE_QUARTER:\r
                    decoder.code -= QUARTER\r
                    decoder.low -= QUARTER\r
                    decoder.high -= QUARTER\r
                else:\r
                    break\r
                decoder.low <<= 1\r
                decoder.high = (decoder.high << 1) | 1\r
                decoder.code = (decoder.code << 1) | decoder._bit()\r
\r
            residual = context_symbols[context][symbol_index] - offset\r
            prediction = predict_pixel_weighted(x, y, image)\r
            image[y, x] = int(np.clip(prediction + residual, 0, 65535))\r
    return image\r
\r
\r
def _check_dimensions(height, width, max_pixels=MAX_IMAGE_PIXELS):\r
    if height <= 0 or width <= 0 or height * width > max_pixels:\r
        raise CapxError(\r
            f"Image dimensions exceed the {max_pixels:,}-pixel processing limit."\r
        )\r
\r
\r
def encode_rgb(\r
    rgb,\r
    *,\r
    max_pixels=MAX_IMAGE_PIXELS,\r
    max_capx_bytes=MAX_CAPX_BYTES,\r
):\r
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:\r
        raise ValueError("Expected an 8-bit RGB image array.")\r
    if rgb.ndim != 3 or rgb.shape[2] != 3:\r
        raise ValueError("Expected an RGB image with three channels.")\r
    height, width = rgb.shape[:2]\r
    _check_dimensions(height, width, max_pixels)\r
\r
    transformed = rgb_to_ycocg_uint16(rgb)\r
    channels = []\r
    compression_started = time.perf_counter()\r
    for channel_index in range(3):\r
        channels.append(\r
            compress_channel_contextual(\r
                transformed[..., channel_index].astype(np.int32)\r
            )\r
        )\r
    compression_seconds = time.perf_counter() - compression_started\r
\r
    output = io.BytesIO()\r
    output.write(b"CAPX")\r
    for data, symbols, counts, offset, channel_height, channel_width in channels:\r
        output.write(struct.pack("<IIq", channel_height, channel_width, offset))\r
        for context in range(4):\r
            output.write(struct.pack("<I", len(symbols[context])))\r
            for symbol, count in zip(symbols[context], counts[context]):\r
                output.write(struct.pack("<qq", symbol, count))\r
        output.write(struct.pack("<I", len(data)))\r
        output.write(data)\r
    capx = output.getvalue()\r
    if len(capx) > max_capx_bytes:\r
        raise CapxError(\r
            f"The compressed output exceeds the configured {max_capx_bytes:,}-byte limit."\r
        )\r
\r
    decompression_started = time.perf_counter()\r
    reconstructed = decode_capx(\r
        capx,\r
        max_pixels=max_pixels,\r
        max_capx_bytes=max_capx_bytes,\r
    )\r
    decompression_seconds = time.perf_counter() - decompression_started\r
    if not np.array_equal(rgb, reconstructed):\r
        raise CapxError("CAP-RC+++ failed its pixel-level lossless verification.")\r
    return capx, reconstructed, compression_seconds, decompression_seconds\r
\r
\r
def decode_capx(\r
    data,\r
    *,\r
    max_pixels=MAX_IMAGE_PIXELS,\r
    max_capx_bytes=MAX_CAPX_BYTES,\r
):\r
    if not isinstance(data, bytes) or len(data) < 4 or len(data) > max_capx_bytes:\r
        raise CapxError(\r
            f"The CAPX file is empty or exceeds the configured {max_capx_bytes:,}-byte processing limit."\r
        )\r
    if data[:4] != b"CAPX":\r
        raise CapxError("The file does not have the CAPX signature.")\r
\r
    stream = io.BytesIO(data)\r
    stream.seek(4)\r
    recovered_channels = []\r
    expected_dimensions = None\r
    for _ in range(3):\r
        header = stream.read(16)\r
        if len(header) != 16:\r
            raise CapxError("The CAPX file is truncated.")\r
        height, width, offset = struct.unpack("<IIq", header)\r
        _check_dimensions(height, width, max_pixels)\r
        if expected_dimensions is None:\r
            expected_dimensions = (height, width)\r
        elif expected_dimensions != (height, width):\r
            raise CapxError("CAPX channel dimensions do not match.")\r
        if offset < 0 or offset > 65535:\r
            raise CapxError("The CAPX residual offset is invalid.")\r
\r
        context_symbols, context_counts = [], []\r
        total_pixels = 0\r
        for _ in range(4):\r
            size_data = stream.read(4)\r
            if len(size_data) != 4:\r
                raise CapxError("The CAPX frequency table is truncated.")\r
            symbol_count = struct.unpack("<I", size_data)[0]\r
            if symbol_count > min(height * width, 65536):\r
                raise CapxError("The CAPX frequency table is too large.")\r
            symbols, counts = [], []\r
            previous_symbol = None\r
            for _ in range(symbol_count):\r
                entry = stream.read(16)\r
                if len(entry) != 16:\r
                    raise CapxError("The CAPX frequency table is truncated.")\r
                symbol, count = struct.unpack("<qq", entry)\r
                if (\r
                    symbol < 0\r
                    or symbol > 4095\r
                    or count <= 0\r
                    or (previous_symbol is not None and symbol <= previous_symbol)\r
                ):\r
                    raise CapxError("The CAPX frequency table is invalid.")\r
                symbols.append(symbol)\r
                counts.append(count)\r
                previous_symbol = symbol\r
                total_pixels += count\r
                if total_pixels > height * width:\r
                    raise CapxError("The CAPX frequency totals exceed image dimensions.")\r
            context_symbols.append(symbols)\r
            context_counts.append(counts)\r
        if total_pixels != height * width:\r
            raise CapxError("The CAPX frequency totals do not match image dimensions.")\r
\r
        length_data = stream.read(4)\r
        if len(length_data) != 4:\r
            raise CapxError("The CAPX stream length is missing.")\r
        stream_length = struct.unpack("<I", length_data)[0]\r
        if stream_length == 0 or stream_length > max_capx_bytes:\r
            raise CapxError("The CAPX range-coded stream length is invalid.")\r
        channel_data = stream.read(stream_length)\r
        if len(channel_data) != stream_length:\r
            raise CapxError("The CAPX range-coded stream is truncated.")\r
        recovered_channels.append(\r
            _decode_channel(\r
                channel_data,\r
                context_symbols,\r
                context_counts,\r
                offset,\r
                height,\r
                width,\r
            )\r
        )\r
\r
    if stream.read(1):\r
        raise CapxError("The CAPX file contains unexpected trailing data.")\r
    transformed = np.stack(recovered_channels, axis=2).astype(np.uint16)\r
    return ycocg_to_rgb_uint8(transformed)\r
`,f=`"""Reproducible image-level compression metrics for the CAP-RC+++ codecs."""\r
\r
from __future__ import annotations\r
\r
import math\r
\r
import numpy as np\r
\r
\r
def calculate_metrics(\r
    original: np.ndarray,\r
    reconstructed: np.ndarray,\r
    *,\r
    uploaded_size: int,\r
    compressed_size: int,\r
    compression_seconds: float,\r
    decompression_seconds: float,\r
    codec_version: str,\r
    environment: str,\r
) -> dict[str, int | float | str | bool]:\r
    if original.dtype != np.uint8 or reconstructed.dtype != np.uint8:\r
        raise ValueError("Metrics require 8-bit source and reconstructed pixels.")\r
    if original.shape != reconstructed.shape:\r
        raise ValueError("Source and reconstructed image shapes differ.")\r
    if original.ndim not in (2, 3) or (original.ndim == 3 and original.shape[2] != 3):\r
        raise ValueError("Metrics support grayscale or RGB images.")\r
    if uploaded_size < 0 or compressed_size <= 0:\r
        raise ValueError("File sizes must be non-negative and compressed size must be positive.")\r
\r
    height, width = original.shape[:2]\r
    channels = original.shape[2] if original.ndim == 3 else 1\r
    raw_size = int(original.nbytes)\r
    pixels = height * width\r
    difference = original.astype(np.int32) - reconstructed.astype(np.int32)\r
    mse = float(np.mean(difference * difference, dtype=np.float64))\r
    verified = bool(np.array_equal(original, reconstructed))\r
    if verified and mse != 0:\r
        raise AssertionError("Pixel equality and MSE zero must agree.")\r
    if not verified and mse == 0:\r
        raise AssertionError("A zero MSE must imply pixel equality.")\r
    psnr: float | str\r
    if mse == 0:\r
        psnr = "inf"\r
    else:\r
        psnr = float(20 * math.log10(255.0 / math.sqrt(mse)))\r
\r
    return {\r
        "width": int(width),\r
        "height": int(height),\r
        "channels": int(channels),\r
        "uploaded_size": int(uploaded_size),\r
        "raw_size": raw_size,\r
        "compressed_size": int(compressed_size),\r
        "raw_compression_ratio": raw_size / compressed_size,\r
        "uploaded_compression_ratio": uploaded_size / compressed_size\r
        if uploaded_size\r
        else 0.0,\r
        "standard_bits_per_pixel": compressed_size * 8 / pixels,\r
        "bits_per_channel_sample": compressed_size * 8 / (pixels * channels),\r
        "uploaded_space_savings_percent": (1 - compressed_size / uploaded_size) * 100\r
        if uploaded_size\r
        else 0.0,\r
        "raw_space_savings_percent": (1 - compressed_size / raw_size) * 100\r
        if raw_size\r
        else 0.0,\r
        "mse": mse,\r
        "psnr": psnr,\r
        "compression_seconds": float(compression_seconds),\r
        "decompression_seconds": float(decompression_seconds),\r
        "codec_version": codec_version,\r
        "environment": environment,\r
        "verified": verified,\r
    }\r
`;const d="https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";let l;const m=`
import io
import json
import sys
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, "/")
import caprc_codec.engine as codec
from caprc_codec.metrics import calculate_metrics

MAX_BROWSER_PIXELS = 17000000
MAX_BROWSER_CAPX_BYTES = 50000000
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
`;async function u(){return l||(l=(async()=>{self.postMessage({type:"progress",message:"Loading browser codec…"});const{loadPyodide:t}=await import(`${d}pyodide.mjs`),e=await t({indexURL:d});return self.postMessage({type:"progress",message:"Loading codec packages…"}),await e.loadPackage(["numpy","Pillow","bitarray"]),e.FS.mkdir("/caprc_codec"),e.FS.writeFile("/caprc_codec/__init__.py",""),e.FS.writeFile("/caprc_codec/engine.py",p),e.FS.writeFile("/caprc_codec/legacy_engine.py",h),e.FS.writeFile("/caprc_codec/metrics.py",f),await e.runPythonAsync(m),e})()),l}self.onmessage=async({data:t})=>{if(t.type!=="process")return;const{mode:e}=t;let i=t.buffer,r;try{if(!(i instanceof ArrayBuffer)||i.byteLength>5e7)throw new Error("The file exceeds the 50,000,000-byte browser limit.");r=await u(),self.postMessage({type:"progress",message:e==="compress"?"Decoding image and preparing pixels…":"Decoding CAPX data…"});let n=new Uint8Array(i);r.FS.writeFile("/caprc_input.bin",n),n=null,i=null,self.postMessage({type:"progress",message:e==="compress"?"Running CAP-RC+++ and verifying pixels…":"Reconstructing PNG…"});const a=JSON.parse(await r.runPythonAsync(`process_file("/caprc_input.bin", ${JSON.stringify(e)})`));if(a.error)throw new Error(a.error);const c=a,s=r.FS.readFile("/caprc_output.png").slice().buffer,o=e==="compress"?r.FS.readFile("/caprc_output.capx").slice().buffer:null;r.FS.unlink("/caprc_input.bin"),r.FS.unlink("/caprc_output.png"),e==="compress"&&r.FS.unlink("/caprc_output.capx");const _=o?[o,s]:[s];self.postMessage({type:"result",metrics:c,capx:o,png:s},_)}catch(n){self.postMessage({type:"error",message:n instanceof Error?n.message:String(n)})}finally{if(i=null,r)for(const n of["/caprc_input.bin","/caprc_output.png","/caprc_output.capx"])r.FS.analyzePath(n).exists&&r.FS.unlink(n)}};
