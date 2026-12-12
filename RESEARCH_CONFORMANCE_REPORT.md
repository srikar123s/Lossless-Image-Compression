# Current Research-Conformance Report

**Implementation date:** 2026-12-13  
**Status:** Research codec, research visualizations, and legacy compatibility are implemented. Core tests, API tests, and the production frontend build pass.

## Current verdict

New compression uses the explicitly versioned `CAPXRC01` research codec:
integer-rational prediction, four independent online adaptive context models,
and range coding. Old `CAPX` files are dispatched to the preserved static-model
decoder in `compression/legacy_engine.py`; the original Streamlit application
remains archived in `legacy/streamlit_app.py`. Container details and parameters
are specified in [`compression/FORMAT.md`](./compression/FORMAT.md).

## Implementation and evidence

| Requirement | Implementation/source | Executed evidence |
|---|---|---|
| Exact predictor and floor rounding | [`predict_from_neighbors()`](./compression/engine.py#L51); absent neighbors are zero and signed values use Python floor division | [`tests/test_research_codec.py`](./tests/test_research_codec.py): 20,000 seeded triples plus edge cases compared with `Fraction`; zero mismatches |
| Four gradient contexts | [`_context_for_gradient()`](./compression/engine.py#L70) partitions `abs(left - above)` at 4/16/64 | Boundary tests cover each threshold; model-independence test confirms an update to one context leaves the other three unchanged |
| Online adaptive models | [`AdaptiveFrequencyModel`](./compression/engine.py#L211), [`FenwickTree`](./compression/engine.py#L156), and adaptive channel encoder/decoder | Tests assert immediate frequency updates, deterministic rescaling, and identical encoder/decoder frequency states |
| Range coder and versioned format | [`encode_rgb()`](./compression/engine.py#L669) and [`decode_capx()`](./compression/engine.py#L820) | Random, constant, extreme, grayscale, and RGB fixtures round-trip pixel-exactly; damaged/truncated containers are rejected |
| Historical CAPX compatibility | Legacy dispatch to [`legacy_engine.py`](./compression/legacy_engine.py) | Tests decode a historical fixture and round-trip current legacy output; old format has no checksum |
| Original archived-code benchmark | [`_load_original_streamlit_codec()`](./scripts/benchmark_codecs.py#L92) compiles only archived algorithm definitions, without importing Streamlit UI | A seeded 8 × 9 RGB smoke run produced a 3,570-byte CAPX stream, but the original decoder did not reconstruct that fixture exactly; a regression test records this historical mismatch |
| Real measured metrics | [`compression/metrics.py`](./compression/metrics.py) and [`api/index.py`](./api/index.py#L171) | Tests check ratios, standard bpp, channel-sample rate, MSE and PSNR; exact reconstructions report MSE 0 and PSNR `inf` |
| Research diagnostics | [`predictive_diagnostics()`](./compression/engine.py#L486), [`ResidualDiagnostics.jsx`](./src/ResidualDiagnostics.jsx#L80), and `/api/diagnostics` | API tests verify residual histogram sample counts and dimensions; codec tests verify the residual histogram matches the encoding pass and the verified reconstruction-error map is zero |
| Batch/ZIP resource limits | [`limits.js`](./src/limits.js#L1) and batch/ZIP guards in [`App.jsx`](./src/App.jsx) | Production build passes; 100 MB aggregate input and ZIP limits are explicit. Browser-specific boundary interactions were not separately automated |
| Browser Pyodide codec | [`codec.worker.js`](./src/workers/codec.worker.js) imports the shared sources under `caprc_codec` | Browser-worker run on `sample2.bmp` (1,920 × 1,280 RGB; 2,457,600 pixels) reconstructed exactly: 58.820 s encode, 104.665 s decode, MSE 0, PSNR ∞, 3.67× uploaded-file ratio, 72.7% savings, 6.54 bpp and 2.18 bits/channel sample |

These tests verify the requested predictor arithmetic and implementation model.
They do **not** independently validate every paper-specific parameter against
the paper: the 4/16/64 context thresholds and retained YCoCg transform remain
implementation choices unless independently confirmed by the research source.

The browser timings exclude loading the Pyodide runtime. The sample2 run
completed with `Pixel exact`; it predates the newest residual-visualization
pass-through, which is covered by API/unit tests but has not been rerun in that
browser session.

## Benchmark comparison

The reproducible command is:

```powershell
python scripts/benchmark_codecs.py --image sample2.bmp --trials 1
```

The harness isolates each implementation in a subprocess, records actual
encoded bytes and timing, pixel equality, and peak working-set memory, and
includes the original archived Streamlit algorithm, the corrected legacy
CAPX codec, the research codec, and PNG. JPEG-LS is measured only if the
optional `imagecodecs` dependency is available. The archived-code adapter
executes only the original algorithm definitions, avoiding Streamlit UI imports.

The expanded benchmark matrix was smoke-tested on a 32 × 48 RGB image. It
measured all four available paths: original archived CAPX 42,233 bytes
(not pixel-exact), corrected legacy CAPX 42,233 bytes (pixel-exact), research
CAPX 6,246 bytes (pixel-exact), and PNG 4,708 bytes (pixel-exact). Genuine
JPEG-LS was marked unavailable because `imagecodecs` is not installed. This
small-fixture run validates the harness, not comparative performance on large
images.

The expanded single-trial CPython 3.10.11 run on `sample2.bmp` measured:

| Codec | Bytes | File ratio | bpp | Encode | Decode | Peak working set | Pixel exact |
|---|---:|---:|---:|---:|---:|---:|---|
| Original archived Streamlit CAPX | 2,095,078 | 3.521× | 6.820 | 50.948 s | 72.637 s | 295.21 MiB | **No** |
| Corrected legacy CAPX | 2,095,078 | 3.521× | 6.820 | 32.914 s | 64.797 s | 292.20 MiB | Yes |
| Research `CAPXRC01` | 2,010,182 | 3.669× | 6.544 | 87.498 s | 128.997 s | 63.59 MiB | Yes |
| Pillow PNG, level 6 | 2,613,208 | 2.823× | 8.507 | 0.238 s | 0.052 s | 73.97 MiB | Yes |
| Genuine JPEG-LS | — | — | — | — | — | — | Not run: `imagecodecs` unavailable |

The original archived implementation reconstructed with MSE
`2.712673611111111e-07` and PSNR 113.80 dB, so it was **not lossless** on this
input. The corrected legacy and research CAPX streams both had MSE 0 and PSNR
∞. The research stream was 4.05% smaller and used 78.24% less measured peak
working set than corrected legacy CAPX; it was 23.08% smaller than PNG, but
encode/decode were slower. These single-run figures are local measurements,
not general performance claims.

## Limits and unverified items

- Browser upload size is capped at 50,000,000 bytes per file and browser pixel
  count at 17,000,000; aggregate selected input and ZIP contents are each
  capped at 100,000,000 bytes. This is not a guarantee of acceptable runtime
  or memory. No high-resolution 50 MB raster has been measured.
- The API retains its smaller 250,000-pixel, 3 MiB image, and 4 MiB CAPX limits
  for serverless request/response constraints. Larger supported jobs route to
  the browser worker.
- API compression/decompression, verification and diagnostics are covered by
  tests. Browser decompression mode, large multi-image batches, download
  events, and the 50 MB raster have not been independently demonstrated.
- No production Vercel deployment has been run. Configuration and local tests
  do not prove a hosted deployment.
- The original application removed JPEG-LS comparison. The app does not expose
  it; only the local benchmark has an optional genuine JPEG-LS path, and no
  result is reported unless it runs successfully.

## Validation status

- `python -m pytest -q`: **53 passed** after adding the archived-code benchmark regression test.
- `npm test`: **53 passed**.
- `npm run build`: **passed**, no warnings, 8.40 s.
- Browser `sample2.bmp` compression: **passed**, pixel exact, measured metrics above.
- Expanded one-trial `sample2.bmp` comparison: original archived encoder, corrected legacy, research codec and PNG measured; JPEG-LS was explicitly unavailable.

# Historical pre-research-code audit (superseded)

> This section is retained as an archival assessment of the pre-`CAPXRC01`
> implementation. Its conclusions, source line references, and unverified-item
> lists describe the earlier static CAPX codec and are not statements about the
> current research codec or UI. The current implementation and validation
> evidence are summarized above and in the latest verification section below.

**Audit date:** 2026-12-12  
**Scope:** Compare the current React/FastAPI/Pyodide application and its archived Streamlit implementation with the research requirements supplied as “Pasted text #1”. This is a read-only audit of the implementation; no codec behavior was changed for this report.

## Executive verdict

**The migrated application largely preserves the existing CAP-RC+++ implementation, but it is not a faithful implementation of the research method as specified.** In particular, its predictor quantizes reciprocal-gradient weights to 8-bit fixed-point values, and its context frequencies are built from a complete-image pass and then held fixed rather than adapted symbol-by-symbol. Both differences affect the core method, not just its UI.

The current encoder does verify exact RGB reconstruction for accepted images. The YCoCg lifting transform was exact for the tested random and extreme-color pixels. The CAPX container layout is retained, and new streams decoded with the archived decoder in the tested cases. The original encoder's missing range-coder termination bit is corrected; that correction changes some encoded payloads and means some already-corrupted legacy streams cannot be repaired by the new decoder.

| Area | Finding |
|---|---|
| Preservation of the prior implementation | **Mostly preserved**, with a range-coder termination fix and stricter malformed-file checks |
| Conformance to the supplied predictor equation | **Fail**: finite reciprocal-weight quantization changes predictions |
| Conformance to online/adaptive frequency updates | **Fail**: the model is a two-pass, fixed-per-image histogram |
| Lossless reconstruction from current encoder output | **Pass for tested cases**; the encoder performs pixel equality verification |
| Historical CAPX compatibility | **Partial**: the container is retained; valid legacy streams work, but legacy streams corrupted by the old termination defect do not necessarily decode exactly |
| Frontend and serverless architecture | **Mostly conformant by code/configuration**; no production Vercel deployment was performed in this audit |
| Research-quality benchmark evidence | **Insufficient**: recorded timings are useful runtime samples, not a reproducible comparative codec evaluation |

## 1. Algorithm and source-code findings

### 1.1 Predictor: mathematical discrepancy

The archived and current implementations both use a scale of 256 and compute integer weights with floor division. For left pixel `A`, above pixel `B`, and upper-left pixel `C`, the code effectively uses:

```text
weight_A = floor(256 / (1 + |B - C|))
weight_B = floor(256 / (1 + |A - C|))
prediction = floor((A * weight_A + B * weight_B) / (weight_A + weight_B))
```

If both quantized weights are zero, it falls back to the average of `A` and `B`. The supplied research equation uses normalized reciprocal-gradient weights; quantizing each reciprocal independently is not algebraically equivalent. The mismatch is especially consequential for chroma channels, where gradients can exceed 255 and a quantized weight can become zero.

On a seeded 64 x 64 random RGB image transformed to YCoCg, the current predictor differed from the exact-rational result for:

| Component | Compared pixels | Different from rational floor | Different from nearest integer |
|---|---:|---:|---:|
| Y | 4,096 | 2,004 (48.9%) | 2,531 (61.8%) |
| Co | 4,096 | 3,312 (80.9%) | 3,470 (84.7%) |
| Cg | 4,096 | 3,202 (78.2%) | 3,378 (82.5%) |

The nearest-integer comparison used half-up rounding. The supplied paper's exact rounding rule should be fixed in the implementation specification, but the result is not sensitive to that ambiguity: the current fixed-point predictions differ frequently under either comparison.

The source is at [compression/engine.py](./compression/engine.py#L81) and the archived equivalent is at [legacy/streamlit_app.py](./legacy/streamlit_app.py#L125). **This is the most important research-conformance gap.**

### 1.2 Context classification

The implementation assigns a pixel to one of four contexts using `abs(left - above)`: `< 4`, `< 16`, `< 64`, or the remaining values. That same rule exists in the archived and current code ([current](./compression/engine.py#L96), [archived](./legacy/streamlit_app.py#L133)).

This confirms the code's behavior, but the audit evidence available here does not establish that these exact three thresholds match the paper's context partition. Treat paper-level threshold equivalence as **unverified**, rather than assuming that a four-context classifier alone proves conformance.

### 1.3 Frequency model and coding

For each transformed channel, the encoder first predicts every pixel and collects residual symbols by context. It then builds a complete-image `Counter` for each context and uses those fixed counts in a second pass. The counts and symbol tables are stored in the CAPX stream. The decoder therefore has the whole image's model before decoding the first pixel; there are no per-symbol frequency updates or model rescaling during coding.

This is a **two-pass static per-image model**, not an online adaptive model. It retains context-conditioned range coding, but does not satisfy a requirement for changing context frequencies as symbols are processed. See [compression/engine.py](./compression/engine.py#L125) and its archived counterpart [legacy/streamlit_app.py](./legacy/streamlit_app.py#L159).

### 1.4 Color transform and lossless path

The current code retains the archived integer YCoCg lifting operations, applies chroma offsets, and reverses the transform with integer arithmetic. A direct test of 10,008 pixels (random RGB values plus black, white, and primary/secondary extremes) reconstructed every RGB triplet exactly. The observed transformed component ranges were Y `[0, 255]`, Co `[257, 767]`, and Cg `[257, 767]`. See the forward and inverse functions in [compression/engine.py](./compression/engine.py#L103) and [compression/engine.py](./compression/engine.py#L114).

Both server and browser paths normalize supported BMP, PNG, and TIFF input to RGB before encoding. Alpha and file metadata are not encoded; “lossless” means equality of these normalized RGB pixels, not preservation of the original file bytes, alpha channel, or metadata. This matches the archived app's RGB conversion behavior.

### 1.5 Range-coder termination and CAPX compatibility

The 24-bit range coder and CAPX field layout are retained. The important difference is termination: the archived `RangeEncoder.finish()` emits a bit without first incrementing the pending-bit count; the current encoder increments it before emission ([archived](./legacy/streamlit_app.py#L82), [current](./compression/engine.py#L53)). This corrects an original termination defect and changes some valid output payloads, although the `CAPX` signature and container structure remain the same.

Compatibility checks exercised the archived codec functions directly, without starting Streamlit:

| Check | Result |
|---|---|
| Current encoder output decoded by archived decoder | Exact reconstruction for 4/4 small fixtures: single black pixel, constant image, extreme colors, and seeded random RGB |
| Archived encoder output decoded by current decoder | Exact for 3/4 fixtures; the seeded random fixture was not exact |
| Archived encoder output decoded by archived decoder | The same seeded random fixture was not exact |
| Existing checked-in legacy CAPX fixture | Decodes to the expected 1 x 16 RGB image in the automated suite |

The random legacy failure is consistent with the old termination defect: the old encoder/decoder pair itself did not reproduce that fixture exactly, while the corrected current output did decode exactly with the archived decoder. This does **not** show that every historical file is compatible. It shows that the container remains recognizable and valid old streams can decode, while an already-corrupted stream cannot regain discarded pixel information.

The CAPX format has no version field or checksum. Any future change to predictor math or probability modeling should use an explicitly versioned format or a separate decoder path; silently changing the existing `CAPX` interpretation would break compatibility. The current parser's structural checks are in [compression/engine.py](./compression/engine.py#L277).

## 2. Features, metrics, and parity

### 2.1 Supported behavior

- The current UI supports batch selection, drag-and-drop, compression and decompression modes, original/reconstructed previews, per-file CAPX/PNG downloads, CSV metrics, and ZIP output. It processes files sequentially. Relevant flows are in [src/App.jsx](./src/App.jsx#L331) and [src/App.jsx](./src/App.jsx#L442).
- The browser accepts BMP, PNG, and TIFF, matching the archived uploader's supported formats. CAPX and legacy `.bin` extensions can be selected in decompression mode; the contents still need the CAPX signature.
- The archived app resized inputs above 2,000,000 pixels using Lanczos, which is not lossless relative to the submitted pixels ([legacy/streamlit_app.py](./legacy/streamlit_app.py#L17)). The current app instead rejects images over its configured limit. This avoids silently changing accepted image pixels but is a behavioral change for oversized inputs.
- The current browser limit is 5,000,000 pixels and 50,000,000 bytes per file (decimal bytes, about 47.7 MiB). The API limits are 250,000 pixels, 3 MiB per image, and 4 MiB per CAPX file. Browser limits are in [src/limits.js](./src/limits.js#L1); API limits are in [compression/engine.py](./compression/engine.py#L12). The worker uses the browser-specific overrides in [src/workers/codec.worker.js](./src/workers/codec.worker.js#L19).
- The app has no JPEG-LS comparison endpoint or UI. The archived source explicitly says that comparison was removed and sets its comparison metrics to `None` ([legacy/streamlit_app.py](./legacy/streamlit_app.py#L366)); not fabricating those results is correct.

### 2.2 Metric definitions and presentation

The API computes sizes from the uploaded file and complete CAPX container, then reports their ratio and size savings. These are actual measured byte sizes, but the ratio is not based on raw RGB buffer size and can vary with source BMP/PNG/TIFF encoding. The formulas and headers are in [api/index.py](./api/index.py#L83).

The displayed `bpp` calculation is:

```text
CAPX bytes * 8 / (width * height * 3)
```

That is bits per RGB component sample, not the conventional bits per pixel (`CAPX bits / (width * height)`). The formula is inherited from the archived app ([legacy/streamlit_app.py](./legacy/streamlit_app.py#L364)) and retained by the API and worker. Either change the denominator to pixel count or relabel the metric so comparisons are not misleading.

PSNR is calculated from RGB MSE by the API and is infinite for exact reconstruction. The browser reports `inf` after its pixel-equality verification. The UI does not expose MSE itself. Decompression-only results correctly say that verification against an original is unavailable. The UI chart is a lazy-loaded compression-ratio chart, not a full PSNR/MSE comparison dashboard ([src/PerformanceChart.jsx](./src/PerformanceChart.jsx)).

The archived processing function creates residual and chart image assets, but its Streamlit UI does not render those returned assets. The migrated UI also does not show a residual map. The current chart is a single ratio visualization; no JPEG-LS chart or performance comparison is present.

### 2.3 Resource handling

Large files above the API byte thresholds are processed in a Web Worker using Pyodide and the same Python codec source; images remain in the browser for that path. The worker releases its temporary virtual-filesystem entries, and files are processed sequentially. The first page load does not need to initialize Pyodide. See [src/workers/codec.worker.js](./src/workers/codec.worker.js#L116) and the routing in [src/App.jsx](./src/App.jsx#L331).

There is no aggregate batch byte/pixel limit. Result blobs and selected source files remain available for the result UI, and ZIP creation materializes byte arrays for all results at once. Large batches can consequently consume substantial browser memory even though each individual file is within the advertised limit.

## 3. API and Vercel deployment audit

### 3.1 API behavior

The FastAPI app exports health, compress, decompress, and verify routes. It validates image formats, file bytes, pixel dimensions, and CAPX structure; uploaded content is not persisted as an application record. The API functions are in [api/index.py](./api/index.py#L117). No `/api/compare` endpoint exists, consistent with the absence of a retained comparison implementation.

One error-handling gap was reproduced: when `encode_rgb()` raises `CapxError`, `/api/compress` does not translate it into an HTTP error. Injecting that codec exception into the route returned **500 Internal Server Error**. The browser only automatically falls back on 413 responses, so a codec-side size-limit error would not use the local worker. The route should map expected codec/resource failures to an explicit 4xx response (or a deliberate fallback status).

### 3.2 Vercel entrypoint, CDN, and payload limits

The root [app.py](./app.py) exports the FastAPI instance as top-level `app`, resolving the original entrypoint discovery failure. [vercel.json](./vercel.json) selects the Vite build output and a 60-second function duration; [pyproject.toml](./pyproject.toml) configures FastAPI static promotion/exclusion. The FastAPI app registers `app.frontend("/", directory="dist", fallback="index.html")` when the build directory exists ([api/index.py](./api/index.py#L191)).

The Vercel documentation checked on 2026-12-12 supports root `app.py` ASGI entrypoints, this FastAPI frontend/CDN pattern, and function configuration keyed by the resolved entrypoint. Standard Function request and response bodies are limited to 4.5 MB. The current compression and decompression paths keep individual API files below that limit (3 MiB input, 4 MiB CAPX output/input), and larger image files are routed to browser processing. Vercel's 20 MiB request-body beta requires additional configuration and a paid Pro/Enterprise performance tier; this app does not depend on it.

**Earlier audit caveat (resolved):** the current `/api/verify` implementation
checks the complete multipart request and limits combined file bytes to below
4 MiB, reserving space for multipart overhead
([`_check_verify_request()`](./api/index.py)). This remains below Vercel's
standard 4.5 MB request-body limit.

The configured 60-second duration is below the current Hobby maximum, but real function CPU quotas, bundle size, cold-start behavior, and live routing have not been verified by a Vercel deployment. **A local build and API tests do not prove a successful production deployment.** The configuration appears aligned with the current documented model, but deployment remains unverified.

### 3.3 Official Vercel references checked

- [Python runtime and entrypoints](https://vercel.com/docs/functions/runtimes/python) — last updated 2026-08-12.
- [FastAPI on Vercel, including frontend/CDN promotion](https://vercel.com/docs/frameworks/backend/fastapi) — last updated 2026-11-14.
- [Function limits, request/response bodies, duration, and memory](https://vercel.com/docs/functions/limitations) — last updated 2026-08-24.

## 4. Validation evidence

### Executed in this audit

- `python -m pytest -q`: **17 passed**.
- `npm run build`: **passed**; Vite produced the frontend, worker, and lazy chart chunks.
- YCoCg forward/inverse test: **10,008/10,008** tested random/extreme RGB pixels exactly restored.
- Predictor comparison: the mismatch counts in section 1.1 were measured using seeded random RGB-derived YCoCg channels.
- Legacy/current cross-decoding: the four small fixtures in section 1.5 were exercised with the archived codec functions and the current codec.
- API codec-error mapping: an injected `CapxError` escaped the compression route as HTTP 500.

### Recorded from earlier local testing; not re-run in this audit

The README records successful browser-worker processing of `sample2.bmp` (1,920 x 1,280, 2,457,600 pixels), with exact RGB equality, a 2.00 MiB CAPX result, 45.991 seconds encode time, and 117.718 seconds decode time. It also records upload-routing checks at byte sizes up to 50,000,000. The latter used padded 128 x 128 BMP fixtures; it validates the byte-size path, **not** processing a high-resolution 50 MB raster. See [README.md](./README.md#L63).

### Not demonstrated

- No live Vercel deployment, production function bundle measurement, or hosted-route test was performed.
- No automated responsive-viewport, multi-file ZIP-download, or multi-request concurrency stress test was run in this audit.
- No benchmark suite with a named image corpus, repeated trials, variance, baseline codecs, and reproducible machine/runtime details was found.
- No comparative compression results against JPEG-LS or another codec are available; JPEG-LS was removed from the original application.
- The test suite contains a small historical CAPX fixture, not a broad corpus of historical files.

## 5. Recommended actions, in priority order

1. **Do not describe the current implementation as a faithful reproduction of the supplied paper.** Document it as the project's existing CAP-RC+++ variant until the predictor equation, rounding rule, context thresholds, and frequency adaptation are reconciled.
2. **If paper conformance is required, implement it as a versioned codec change.** Preserve the current decoder for existing CAPX files; do not silently replace predictor or model semantics under the unversioned `CAPX` signature.
3. **Correct metric semantics:** expose MSE if required, and label the current `bpp` formula as bits per component sample or change it to conventional bits per pixel.
4. **Map expected encoder `CapxError` failures to an explicit response** that allows a deliberate client fallback; do not let routine codec/resource errors become HTTP 500.
5. **Bound `/api/verify` by total multipart request size**, not only per-file sizes, to remain below Vercel's request-body limit.
6. **Create a reproducible evaluation harness**: specify the image corpus, exact source revision, runtime/browser/CPU, number of trials, warm/cold-start policy, metric formulas, and comparison codecs. Keep paper comparisons separate from one-off processing-time demonstrations.
7. **Add aggregate browser-batch limits or ZIP safeguards** before advertising the individual 50,000,000-byte file limit as a safe batch workload.

## Conclusion

The migration has a functioning, pixel-verifying implementation of the project's existing codec and a Vercel-compatible FastAPI entrypoint/static-frontend configuration. The core transform and context-conditioned range-coding pipeline remain recognizable, and the original termination defect was corrected. However, the actual predictor differs materially from the supplied rational equation, and the per-context frequency model is static after a whole-image prepass. Those differences prevent a claim of research-method conformance. The appropriate next decision is whether to preserve the existing codec as a compatibility mode and add a separately versioned paper-conformant mode.
