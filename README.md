# CAP-RC+++ — Context-Adaptive Lossless Image Compression

CAP-RC+++ is a Python and Streamlit application that demonstrates custom,
context-adaptive, lossless image compression. Users can upload BMP, TIFF, and
PNG images, compress them with a custom 24-bit range coder, reconstruct them,
compare the results, and download the generated files and metrics.

**Project type:** Python | Streamlit | Image Processing | Data Compression

---

## 1. Overview

CAP-RC+++ explores how image prediction, color decorrelation, residual coding,
and range coding can be combined into a practical compression pipeline.

The application provides a browser-based interface rather than requiring users
to run individual Python functions. It processes one or many images, displays
compression statistics, visualizes reconstruction quality, and performs a
round-trip decode immediately after encoding.

The project is primarily intended for:

- Learning and demonstrating lossless image-compression concepts
- Comparing compression behavior across different images
- Inspecting prediction and reconstruction results
- Experimenting with custom entropy-coding implementations

The generated `.bin` file uses a project-specific format and is not a
standard PNG, TIFF, JPEG, or broadly compatible image format.

## 2. Problem Statement

Image files contain substantial spatial and channel redundancy. Neighboring
pixels are often similar, and RGB channels frequently contain correlated
information. Storing every pixel directly is therefore inefficient.

Standard image formats solve this problem with established codecs, but they
hide many of the steps involved. This project addresses the educational and
experimental problem of implementing a complete compression workflow:

1. Transform image data into a more compressible representation.
2. Predict each pixel using nearby pixels.
3. Encode only the prediction residual.
4. Model residual frequencies by local context.
5. Store enough metadata to decode the compressed stream.
6. Verify that decoding reproduces the processed image exactly.

## 3. Objectives

The main objectives are:

- Build a working custom lossless image-compression pipeline.
- Use YCoCg color decorrelation to reduce inter-channel redundancy.
- Use gradient-aware neighboring-pixel prediction.
- Divide residuals into multiple local contexts.
- Encode context-specific symbols with range coding.
- Implement both encoding and decoding in the same application.
- Provide measurable output such as file size, compression ratio, PSNR, and
  processing time.
- Make the algorithm accessible through a simple Streamlit UI.
- Support batch processing and downloadable result summaries.

## 4. Key Features

### Input and processing

- Upload one or more BMP, TIFF, or PNG files.
- Convert inputs to RGB before processing.
- Resize images above 2,000,000 pixels to keep hosted processing practical.
- Process each image independently.
- Continue processing other files if one uploaded file fails.

### Compression and reconstruction

- Convert RGB data to YCoCg-like components.
- Predict pixels using left, upper, and upper-left neighbors.
- Select one of four contexts based on local gradients.
- Build context-specific symbol and frequency tables.
- Encode residuals with a custom 24-bit range encoder.
- Decode the generated stream immediately.
- Reconstruct the RGB image and save it as PNG.

### Results and downloads

- Original and compressed sizes
- Compression ratio
- Space saved percentage
- Resolution
- Compression time
- Decompression time
- PSNR
- Original/reconstructed image comparison
- Residual visualization
- Per-image `.bin` and reconstructed `.png` downloads
- CSV results download
- ZIP archive containing generated output files
- Batch compression-ratio and PSNR charts

## 5. Screenshots & Demo

The application is interactive and runs in a browser through Streamlit.

### Main workflow

1. Start the Streamlit application.
2. Open the **Upload Images** control.
3. Select one or more supported files.
4. Select **Start Compression**.
5. Review the metrics and reconstruction result.
6. Download the compressed and reconstructed files.

### Expected UI areas

- **Upload area:** Select supported images.
- **Compression results:** View file-size and quality metrics.
- **Image comparison:** Compare original and reconstructed images.
- **Processing details:** Inspect dimensions and timing.
- **Downloads:** Save compressed binary and reconstructed PNG files.
- **Batch results:** Review a table and charts when multiple images are used.

No hosted demo URL or committed screenshot assets are currently included.
Screenshots can be added later under a `docs/` or `screenshots/` directory.

## 6. System Architecture

The system is a single-process Streamlit application:

```text
User browser
    |
    v
Streamlit interface (app.py)
    |
    v
Input validation and Pillow image loading
    |
    v
RGB -> YCoCg decorrelation
    |
    v
Contextual pixel prediction
    |
    v
Residual collection and frequency tables
    |
    v
24-bit range encoding
    |
    v
CAPX binary container (.bin)
    |
    v
Range decoding and residual reconstruction
    |
    v
YCoCg -> RGB conversion
    |
    v
PNG output, metrics, visualizations, and downloads
```

### Main components

| Component | Responsibility |
| --- | --- |
| Streamlit UI | Upload controls, progress state, metrics, images, and downloads |
| Pillow | Read input images and write reconstructed PNGs |
| NumPy | Store and transform image arrays |
| Predictor | Estimate pixel values from neighboring pixels |
| Context model | Select one of four local gradient contexts |
| Range encoder | Convert residual symbols into a compact bit stream |
| Range decoder | Reconstruct symbols from the compressed stream |
| CAPX writer/reader | Store and recover dimensions, tables, offsets, and data |
| Matplotlib/Pandas | Create charts, tables, CSV output, and residual visuals |

## 7. Technology Stack

| Technology | Use |
| --- | --- |
| Python 3.11 | Application runtime |
| Streamlit | Interactive web interface |
| NumPy | Image arrays and numerical calculations |
| Pillow | Image decoding and PNG encoding |
| bitarray | Bit-level range-coded data storage |
| Pandas | Result tables and CSV generation |
| Matplotlib | Comparison images and batch charts |
| Plotly | Included visualization dependency |
| GitHub Codespaces/Dev Containers | Optional development environment |

Dependencies are declared in [`requirements.txt`](./requirements.txt), and
the runtime version is declared in [`runtime.txt`](./runtime.txt).

## 8. Project Structure

```text
.
├── app.py
├── requirements.txt
├── runtime.txt
├── README.md
├── .devcontainer/
│   └── devcontainer.json
├── sample1 (1).bmp
├── sample2.bmp
├── convertico-coffee-bean-24-bit-bmp.bmp
└── file_example_TIFF_1MB.tiff
```

### Important files

- [`app.py`](./app.py): Streamlit UI, codec implementation, decoder, metrics,
  charts, and download generation.
- [`requirements.txt`](./requirements.txt): Python package dependencies.
- [`runtime.txt`](./runtime.txt): Python runtime declaration.
- [`.devcontainer/devcontainer.json`](./.devcontainer/devcontainer.json):
  Python development-container and port-forwarding configuration.
- Sample image files: Example inputs for manual testing.

## 9. Installation & Setup

### Prerequisites

- Python 3.11 recommended
- `pip`
- A supported operating system
- Enough memory for the image being processed

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents script activation, activate the environment using its
Python executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS/Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 10. Environment Configuration

The application does not currently require API keys, database credentials, or
a `.env` file.

### Processing limit

The maximum working-image size is defined in `app.py`:

```python
MAX_UPLOAD_PIXELS = 2_000_000
```

Images above this limit are resized before compression. If you change this
value, consider the available CPU and memory of the deployment environment.

### Streamlit configuration

The app can be configured through normal Streamlit command-line options. For
example:

```bash
streamlit run app.py --server.port 8502
```

The included Dev Container forwards port `8501` and starts the app with:

```text
streamlit run app.py --server.enableCORS false --server.enableXsrfProtection false
```

The CORS and XSRF options should be evaluated carefully before using the
development-container command in a public production deployment.

## 11. Running the Application

From the repository root, activate the virtual environment and run:

```bash
streamlit run app.py
```

Then open the URL shown by Streamlit, normally:

```text
http://localhost:8501
```

### Running with a specific port

```bash
streamlit run app.py --server.port 8502
```

### Running in Codespaces or a Dev Container

The repository includes a Python 3.11 Dev Container. Open the project in
VS Code or GitHub Codespaces, wait for dependencies to install, and open the
forwarded **Application** port.

### Typical user flow

1. Upload a supported image.
2. Select **Start Compression**.
3. Wait for compression and decompression to complete.
4. Inspect the displayed metrics.
5. Confirm the lossless verification result.
6. Download the desired files.

## 12. API Documentation

CAP-RC+++ does not currently expose a REST API or FastAPI service. Its public
interface is the Streamlit web UI.

The main internal processing function is:

```python
process_images(files)
```

It accepts Streamlit-style uploaded file objects and returns a dictionary
containing result data used by the UI:

| Key | Purpose |
| --- | --- |
| `df` | Pandas summary table |
| `visuals` | Generated comparison visualizations |
| `csv_bytes` | CSV results as bytes |
| `zip_bytes` | ZIP archive as bytes |
| `per_items` | Per-image download and display data |
| `charts` | Generated chart paths |

Important codec functions include:

- `prepare_image_for_processing`
- `rgb_to_ycocg_uint16`
- `ycocg_to_rgb_uint8`
- `predict_pixel_weighted`
- `context_for_pixel`
- `compress_channel_contextual`
- `decompress_channel_contextual`

These are internal Python functions and may change without API compatibility
guarantees.

## 13. Dataset & Data Sources

The project does not download or depend on an external dataset. Input data is
provided by the user through the Streamlit uploader.

The repository contains sample image assets for manual experiments, including:

- BMP images
- A TIFF image
- A coffee-bean BMP image

### Supported formats

- `.bmp`
- `.tif`
- `.tiff`
- `.png`

Images are loaded with Pillow and converted to RGB. The uploaded file size is
used for the original-size metric. The working image may be resized when it
exceeds the pixel limit.

Do not upload confidential images to a hosted or shared deployment unless the
deployment's storage and privacy behavior has been reviewed.

## 14. Methodology & Implementation

### Step 1: Load and normalize the image

The uploaded bytes are opened with Pillow and converted to an RGB NumPy array.
Images above 2,000,000 pixels are resized with Lanczos resampling.

### Step 2: Apply YCoCg transformation

For each pixel, the application derives luminance and chrominance-like
components:

- `Co = R - B`
- `Cg = G - (B + (Co >> 1))`
- `Y = (B + (Co >> 1)) + (Cg >> 1)`

`Co` and `Cg` are offset by 512 before being stored as unsigned 16-bit values.

### Step 3: Predict pixels

For every channel, the predictor reads:

- `A`: left neighbor
- `B`: upper neighbor
- `C`: upper-left neighbor

It calculates horizontal and vertical gradient differences and assigns larger
weights to smoother neighbors. The predicted value is subtracted from the
actual value to produce a residual.

### Step 4: Select a context

The absolute difference `abs(A - B)` selects one of four contexts:

| Context | Condition |
| --- | --- |
| 0 | Difference `< 4` |
| 1 | Difference `4–15` |
| 2 | Difference `16–63` |
| 3 | Difference `>= 64` |

Each context maintains its own residual symbol distribution.

### Step 5: Build frequency tables

Residuals are offset by `2048` so they can be stored as non-negative symbols.
The encoder counts symbols in each context, sorts the symbols, and creates
cumulative frequency tables.

### Step 6: Range encode

The custom range encoder uses a 24-bit state with renormalization at the
half, quarter, and three-quarter boundaries. The encoded bits are padded to a
byte boundary and written to the CAPX container.

### Step 7: Write the CAPX container

The binary file contains:

1. The `CAPX` signature
2. Channel height, width, and residual offset
3. Symbol counts and frequencies for four contexts per channel
4. Encoded byte-stream length
5. Encoded range-coded data

### Step 8: Decode and verify

The decoder reads the metadata, reconstructs cumulative frequencies, decodes
the residual stream, applies the predictor, converts YCoCg back to RGB, and
writes a reconstructed PNG.

The application calculates mean squared error and PSNR. A zero mean squared
error produces infinite PSNR and indicates an exact reconstruction of the
working image.

## 15. Results & Evaluation

The application reports the following metrics for each image:

### Compression ratio

```text
Compression ratio = original uploaded size / CAPX compressed size
```

A ratio above `1.0x` means the CAPX file is smaller than the uploaded file.
Already-compressed PNG or TIFF files may not become smaller because CAPX also
stores context metadata and frequency tables.

### Space saved

```text
Space saved = (1 - compressed size / original size) * 100
```

### PSNR

PSNR is calculated from the mean squared error between the working RGB image
and reconstructed RGB image:

```text
PSNR = 20 * log10(255 / sqrt(MSE))
```

When `MSE = 0`, PSNR is displayed as `inf`, representing exact reconstruction.

### Visual evaluation

The app displays:

- Original image
- Reconstructed image
- Residual map

For multiple images, it also generates compression-ratio and PSNR bar charts.

### Important evaluation condition

For images resized due to the 2,000,000-pixel limit, the lossless check is
against the resized working image, not the original full-resolution file.

The repository currently has no automated test suite or published benchmark
dataset. Evaluation should therefore use representative BMP, TIFF, and PNG
inputs and record the displayed metrics.

## 16. Limitations

- The custom binary format is not a standard image format.
- A standalone command-line decoder is not currently provided.
- The format has no version-negotiation mechanism.
- Large images can require significant CPU time and memory.
- Images above 2,000,000 pixels are resized before processing.
- Resizing means the result is not lossless relative to the original
  full-resolution upload.
- Already-compressed source files may produce a larger CAPX file.
- Compression is implemented in Python and may be slower than optimized native
  codecs.
- Temporary files are created during processing.
- Errors are reported in the Streamlit interface rather than a persistent
  logging system.
- No automated unit, integration, or regression tests are currently included.
- No authentication or access-control layer is included.
- No external dataset, database, or API service is used.

## 17. Future Scope

Potential improvements include:

- Add a standalone CAPX command-line encoder and decoder.
- Define and version the CAPX file specification.
- Add file-header validation and corruption detection.
- Add checksums to detect damaged compressed streams.
- Add automated unit tests for the encoder and decoder.
- Add property-based round-trip tests for random image arrays.
- Add benchmark scripts for compression speed and memory usage.
- Compare CAP-RC+++ with PNG, TIFF, JPEG-LS, WebP lossless, and other codecs.
- Add configurable pixel limits and processing settings.
- Add optional parallel processing for batches.
- Improve metadata compression to reduce overhead on small images.
- Add a persistent results history or experiment export format.
- Add a command-line or REST interface for automated workflows.
- Add deployment documentation for Streamlit Community Cloud or containers.
- Add screenshots and a hosted demo link.
- Add a project license and contribution guidelines.

## 18. Contributing

Contributions are welcome once project contribution rules are formalized.

### Recommended contribution workflow

1. Fork or clone the repository.
2. Create a focused branch for your change.
3. Create and activate a Python 3.11 virtual environment.
4. Install dependencies from `requirements.txt`.
5. Make a small, focused change.
6. Run the application and test representative images manually.
7. Confirm that the working image reconstructs exactly where expected.
8. Run `git diff --check`.
9. Update this README when behavior, dependencies, or setup changes.
10. Submit a pull request describing the change and validation performed.

### Codec-change guidance

When modifying prediction, color conversion, range coding, or the container:

- Test both encoding and decoding together.
- Test uniform-color, high-contrast, photographic, and small images.
- Check dimensions and channel ordering.
- Check zero-error reconstruction.
- Check behavior for unsupported or corrupted inputs.
- Document any format-compatibility change.

## 19. License

No license file is currently included in this repository. Until a license is
added, users should not assume that the code may be redistributed, modified,
or included in another project.

Project maintainers should add a license file, such as MIT, Apache-2.0, or
another license appropriate to the project, before public redistribution.

## 20. Authors & Acknowledgements

### Authors

The repository does not currently include a formal author list or maintainer
metadata. Contributors should be credited through repository history and
future project documentation.

### Acknowledgements

This project builds on concepts from:

- Predictive image coding
- YCoCg color transformation
- Context modeling
- Entropy coding
- Arithmetic and range coding
- Python scientific-computing libraries
- Streamlit's interactive application framework

The application uses open-source packages listed in
[`requirements.txt`](./requirements.txt). Their respective licenses and
notices should be reviewed before redistribution.
