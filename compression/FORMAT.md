# CAPX-RC version 1 format

The research codec uses an explicit versioned container so its predictor and
probability model cannot be confused with the historical, unversioned CAPX
stream.

## Container

| Offset | Size | Description |
| --- | ---: | --- |
| 0 | 8 bytes | ASCII magic `CAPXRC01` |
| 8 | 4 bytes | Unsigned little-endian metadata length |
| 12 | Metadata length | Compact ASCII JSON metadata |
| Following | Remaining bytes | Concatenated bit-packed channel streams |

`channel_lengths` in the metadata identifies each channel stream. RGB images
are transformed to signed integer YCoCg-R and stored in Y, Co, Cg order;
grayscale images contain one stream and no color transform. The metadata
includes the codec version, dimensions, sample type, predictor and rounding
identifiers, boundary policy, context thresholds, adaptive-model settings,
range precision, channel lengths, and SHA-256 digests for the payload and
reconstructed pixels.

## Research codec parameters

- Pixels and channels are traversed left-to-right, top-to-bottom.
- Missing left, above, and upper-left neighbors are zero.
- For neighbors `A` (left), `B` (above), and `C` (upper-left), the predictor is
  `floor((A * (1 + abs(A - C)) + B * (1 + abs(B - C))) / (2 + abs(A - C) + abs(B - C)))`.
  Python integer division implements the documented floor rounding, including
  negative chroma values.
- Context is selected from `abs(A - B)` using thresholds 4, 16, and 64:
  `[0,4)`, `[4,16)`, `[16,64)`, and `[64,+inf)`.
- Each channel has four independent frequency models. Every residual in the
  inclusive alphabet `[-510, 510]` starts at frequency 1.
- The selected model is used immediately for that symbol. Its frequency is
  incremented after encoding or decoding the symbol. At total frequency
  32,768, each count is replaced by `ceil(count / 2)`; the same transition is
  applied by the encoder and decoder.
- A 24-bit arithmetic range coder uses cumulative frequencies from a Fenwick
  tree. Each channel ends with the deterministic pending-bit termination and
  byte padding implemented by the writer.

The decoder validates the metadata parameters, stream lengths, payload digest,
sample bounds, and reconstructed-pixel digest. The payload digest detects
corruption; the pixel digest additionally detects a decoder/model mismatch.

## Legacy compatibility

The decoder dispatches `CAPXRC01` to the research codec and unversioned `CAPX`
files to the preserved static-model codec in `compression/legacy_engine.py`.
New compression defaults to `CAPXRC01`. The legacy encoder is retained for
compatibility experiments and is not the default.
