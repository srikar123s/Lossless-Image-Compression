# CAP-RC+++ — Context-Adaptive Lossless Image Compression

CAP-RC+++ is an educational lossless image-compression research demonstration.
The default codec uses the specified exact integer-rational predictor, four
online adaptive context models, a 24-bit range coder, and a versioned `CAPXRC01`
container. The Streamlit interface has been replaced with a React/Vite frontend
and a stateless FastAPI backend configured for Vercel.

The prior static-model CAPX codec is preserved in
[`compression/legacy_engine.py`](./compression/legacy_engine.py) for decoding
historical files and explicit compatibility experiments. New compression uses
the research codec; the decoder automatically dispatches by container magic.
The original Streamlit source remains in
[`legacy/streamlit_app.py`](./legacy/streamlit_app.py). See
[`compression/FORMAT.md`](./compression/FORMAT.md) for the versioned format and
codec parameters.

## Features

- Upload multiple BMP, PNG, or TIFF images up to 50,000,000 bytes each; process
  them one at a time.
- Compress and decompress CAPX files, including compatible legacy files.
- Verify exact grayscale/RGB pixel equality; report source and raw-buffer
  sizes, both compression ratios, space change, standard bits per pixel, bits
  per channel sample, MSE, PSNR, codec version, and measured encode/decode time.
- View original and reconstructed previews; download CAPX/PNG files, CSV
  metrics, or a ZIP of the batch.
- Prediction-residual heatmap, zero-error verification map, and residual
  histogram for research diagnostics.
- Interactive Recharts comparison for multi-image compression.
- Light/dark mode, responsive layout, drag-and-drop input, and accessible
  status/error feedback.
- Small files use FastAPI; larger files are processed by the original Python
  codec inside a lazy-loaded Pyodide Web Worker. Large-file processing does not
  upload image contents to the backend or a CDN.
- Files are not saved to persistent storage. JPEG-LS comparison is not exposed
  in the app; the optional local benchmark uses a genuine JPEG-LS implementation.

## Resource limits

Vercel Functions have a **4.5 MB** request and response body limit by default.
The app avoids sending large files through that limit: browser requests stay
within conservative API caps, and larger work is run locally in a Web Worker.
The browser-processing limit is separate from the upload-size limit:

| Limit | Value |
| --- | ---: |
| Per-file upload | 50,000,000 bytes |
| Aggregate selected batch | 100,000,000 bytes |
| ZIP input data | 100,000,000 bytes |
| Image area in the browser | 17,000,000 pixels |
| Image sent to FastAPI | 3 MiB |
| CAPX sent to FastAPI | 4 MiB |
| API image area | 250,000 pixels |
| API function duration | 60 seconds |

Images above the applicable pixel limit are rejected, **not resized**. Files
larger than the API thresholds stay in the browser. The browser worker downloads
the version-pinned Pyodide runtime and its `numpy`, Pillow, and `bitarray`
packages from jsDelivr only when needed. This is a static runtime download, not
a paid API or image-storage service; image contents are not sent to jsDelivr.
The initial page does not load or initialize Python, so it remains available
without waiting for a backend function to wake up. Browser memory and CPU still
limit practical workload size, and a 50 MB file is not a promise that an image
with arbitrary pixel dimensions can be processed. No paid service is required
for this hybrid design.

The codec is sequential Python. In a browser-worker test, `sample2.bmp`
(1,920 × 1,280; 2,457,600 pixels; 7,376,082 bytes) completed with the current
research codec: approximately 1.92 MiB CAPX, 58.820 s encoding,
104.665 s verified decoding, MSE 0, PSNR infinity, and exact pixel equality.
The measured file ratio was 3.67×, space saved 72.7%, and standard rate 6.54
bpp (2.18 bits per channel sample). These are actual results from a local
browser run, not a performance guarantee. The codec work took approximately
2m43s, excluding runtime startup.

Large jobs run sequentially in a Web Worker, show elapsed time, and can be
cancelled. The pixel limit is a hard safety ceiling, not a processing-time or
memory guarantee. A 17-million-pixel RGB raster can require substantial memory
and may take many minutes with the current Python implementation. Compression
results vary by image and metadata can make an output larger than its input.
Use `python scripts/benchmark_codecs.py --image <path> --trials 3` to compare
the research codec, preserved legacy codec, and PNG on a real image. The script
isolates each codec in a separate process and records file efficiency, timing,
pixel verification, and process working-set memory. Genuine JPEG-LS is also
measured only when the optional `imagecodecs` package is installed; otherwise
the report explicitly marks it unavailable. The measured multi-image matrix is
in [`BENCHMARKING.md`](./BENCHMARKING.md); `imagecodecs` is installed only in
an isolated local benchmark environment, not in production dependencies.

No genuine high-resolution image near 50 MB has been processed. The earlier
byte-size routing checks used padded small fixtures and are **not** evidence of
50 MB image processing. The largest real browser workload recorded here is
`sample2.bmp` (7,376,082 bytes, 2,457,600 pixels); it reconstructed exactly.
The advertised 50,000,000-byte limit is an upload ceiling, not a demonstrated
workload guarantee.

CAPX files that exceed the API's 250,000-pixel limit are retried in the browser
worker when they remain under the browser limit. The API and browser worker use
decoded grayscale or RGB pixels. Alpha, source metadata, and original file
bytes are not encoded. `CAPXRC01` validates payload and pixel digests; the
unversioned legacy format has no checksum and may not detect arbitrary damage
without an original image for `/api/verify`.

## Local development

Requirements: Python 3.12 recommended, Node.js 20.19+ and npm.

### Backend

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload --port 8000
```

### Frontend

In a second terminal:

```powershell
npm install
npm run dev
```

Vite runs at `http://localhost:5173`. Configure the local Vite proxy to call
FastAPI at port 8000 using the proxy in `vite.config.js`.

To run both services as a production-like Vercel setup, use the Vercel CLI:

```powershell
npm install
npm run build
python -m pip install -r requirements.txt
npx vercel dev
```

The local Vercel CLI may require a linked project for full parity. `app.py`
exports the FastAPI ASGI instance for Vercel's Python runtime.

## API

All endpoints are same-origin at `/api`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Health and active limits |
| `POST` | `/api/compress` | Multipart `file`; returns CAPX bytes and actual metrics in response headers |
| `POST` | `/api/decompress` | Multipart `file`; returns reconstructed PNG |
| `POST` | `/api/verify` | Multipart `original` image and `compressed` CAPX; returns pixel equality |
| `POST` | `/api/diagnostics` | Multipart `file`; returns predicted residual distribution and downsampled maps |

Invalid images and malformed CAPX inputs return explicit 4xx responses. The
backend does not implement a JPEG-LS comparison because that feature was
removed in the source application.

## Tests and build

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
npm install
npm test
npm run build
```

Tests cover exact rational predictor results against `Fraction`, adaptive
frequency updates and rescaling, context independence, encoder/decoder state
synchronization, grayscale/RGB lossless round trips, legacy CAPX decoding,
corruption and resource-limit handling, metrics, and API behavior. The frontend
build compiles the module Web Worker and its embedded research and legacy
codec sources.
Benchmark definitions, sample measurements, and the optional JPEG-LS setup are
documented in [`BENCHMARKING.md`](./BENCHMARKING.md).
See the [`RESEARCH_CONFORMANCE_REPORT.md`](./RESEARCH_CONFORMANCE_REPORT.md) for
algorithm verification evidence and remaining research limitations.

## Deploy to Vercel

1. Push this project to the intended GitHub repository and import it in Vercel.
2. Keep the root directory at the project root. Vercel reads `requirements.txt`
   and `.python-version` (`3.12`), runs `npm run build`, and serves the Vite
   `dist/` output via CDN. The FastAPI entrypoint is the root [`app.py`](./app.py);
   it exports `app`, while the legacy Streamlit app is archived outside
   Vercel's function bundle. The FastAPI frontend configuration promotes `dist/`
   to the CDN and excludes the static source files from the Python bundle.
3. Use the included [`vercel.json`](./vercel.json): build output is `dist` and
   the Python function's maximum duration is 60 seconds. Unneeded frontend,
   test, benchmark, local-environment, and image-fixture files are excluded
   from the Python function bundle.
4. Deploy with the Vercel Git integration or `npx vercel --prod`.
5. Check `/api/health`, then test a small PNG. Review function logs if a request
   is rejected or reaches its execution limit.

Vercel's current Python runtime documentation supports FastAPI ASGI entrypoints
and frontend assets promoted to the CDN with `app.frontend`. Standard request
and response bodies are limited to 4.5 MB; a 20 MiB request-body beta requires
Fluid Compute and a Pro/Enterprise Performance configuration, so this app does
not rely on it. The API's 3 MiB image and 4 MiB CAPX caps stay below standard
limits, with larger image inputs handled in the browser. Hobby functions have
a 300-second maximum duration and 2 GB maximum memory; this function is
configured for 60 seconds. Python function bundles have a 500 MB uncompressed
limit. No paid Vercel service is required for the configured design, but no
live Vercel deployment has been run from this workspace. See the [official Python
runtime docs](https://vercel.com/docs/functions/runtimes/python),
[FastAPI deployment guide](https://vercel.com/docs/frameworks/backend/fastapi),
and [Function limits](https://vercel.com/docs/functions/limitations) for the
latest platform details.

## Screenshots

Add current screenshots to `docs/screenshots/` and link them here after
capturing them:

- `docs/screenshots/workspace.png` — upload and mode selection.
- `docs/screenshots/results.png` — metrics, previews, and batch chart.

## Project layout

```text
api/index.py                 FastAPI endpoints
compression/engine.py        Versioned research codec and legacy dispatch
compression/legacy_engine.py Preserved static-model CAPX codec
compression/metrics.py       Shared measured compression metrics
compression/FORMAT.md        CAPXRC01 format and model parameters
scripts/benchmark_codecs.py  Isolated original/legacy/research/PNG benchmark
BENCHMARKING.md              Benchmark methodology and measured sample
RESEARCH_CONFORMANCE_REPORT.md Research conformance and test evidence
legacy/streamlit_app.py      Original Streamlit application
src/App.jsx                  React application and batch workflow
src/limits.js                Shared upload and pixel limits
src/workers/codec.worker.js  Lazy Pyodide Web Worker for larger files
src/PerformanceChart.jsx     Lazy-loaded batch chart
tests/                       Codec and API tests
app.py                       Vercel ASGI entrypoint
vercel.json                  Vercel build/function config
pyproject.toml               FastAPI static CDN bundling config
```
