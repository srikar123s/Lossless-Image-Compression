# Codec benchmark methodology

Run a single isolated trial on a real image:

```powershell
python scripts/benchmark_codecs.py --image sample2.bmp --trials 1
```

The default is three trials per codec. Input is decoded to 8-bit RGB before
encoding. Each codec runs in a separate Python process so its peak working-set
measurement is not contaminated by earlier codec runs. The JSON report includes
the actual complete output size, uploaded-file and raw-pixel ratios, standard
bits per pixel, encode/decode time, pixel equality, MSE, PSNR, and process peak
working set.

The archived Streamlit baseline is loaded from the algorithm definitions in
`legacy/streamlit_app.py`; its UI module is not imported. The second CAPX
baseline is the preserved compatibility implementation in
`compression/legacy_engine.py`. Both are compared with `CAPXRC01` and Pillow
PNG. JPEG-LS uses the real `imagecodecs.jpegls_encode`/`jpegls_decode` routines
only when the optional `imagecodecs` package is installed. If unavailable, the
script records that fact rather than substituting another codec.

## Recorded sample

The expanded single-trial CPython 3.10.11 run on `sample2.bmp`
(1,920 × 1,280 RGB; 7,376,082 uploaded bytes) measured:

| Codec | Output bytes | File ratio | bpp | Encode | Decode | Peak working set | Pixel exact |
|---|---:|---:|---:|---:|---:|---:|---|
| Original archived Streamlit CAPX | 2,095,078 | 3.521× | 6.820 | 50.948 s | 72.637 s | 295.21 MiB | No |
| Corrected legacy CAPX | 2,095,078 | 3.521× | 6.820 | 32.914 s | 64.797 s | 292.20 MiB | Yes |
| Research `CAPXRC01` | 2,010,182 | 3.669× | 6.544 | 87.498 s | 128.997 s | 63.59 MiB | Yes |
| Pillow PNG, level 6 | 2,613,208 | 2.823× | 8.507 | 0.238 s | 0.052 s | 73.97 MiB | Yes |
| Genuine JPEG-LS | — | — | — | — | — | — | Unavailable: `imagecodecs` not installed |

The original archived codec did not reconstruct this image exactly (MSE
`2.712673611111111e-07`, PSNR 113.80 dB). The corrected legacy and research
streams both had MSE 0 and PSNR infinity. On this input the research stream was
4.05% smaller and measured peak working set was 78.24% lower than corrected
legacy CAPX; it was 23.08% smaller than PNG. Encode and decode were slower than
the corrected legacy codec. These figures are one local run, not generalized
performance claims. Rerun the command in the target environment for current
measurements.

The original archived Streamlit algorithm is measured directly from its saved
codec definitions, without running Streamlit. Its 8 × 9 RGB smoke fixture also
failed exact reconstruction (3,570-byte output). This confirms a historical
round-trip mismatch; the benchmark does not assume or hide a reason for it.

Install test dependencies with `python -m pip install -r requirements-dev.txt`.
To include JPEG-LS locally, install the optional package with
`python -m pip install imagecodecs`; it is not required by the app or Vercel
deployment.
