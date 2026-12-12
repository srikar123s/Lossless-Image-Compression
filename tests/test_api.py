import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.index import app
from compression.engine import CapxError, ResourceLimitError, VERSIONED_MAGIC

client = TestClient(app)


def png_upload(rgb, name="source.png"):
    output = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(output, format="PNG")
    return (name, output.getvalue(), "image/png")


def gray_png_upload(pixels, name="gray.png"):
    output = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(output, format="PNG")
    return (name, output.getvalue(), "image/png")


def test_health_endpoint_reports_limits():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["algorithm"] == "CAP-RC+++"
    assert response.json()["max_image_pixels"] == 250_000
    assert response.json()["codec_version"] == "research-1"


def test_compress_decompress_and_verify_are_pixel_exact():
    rgb = np.random.default_rng(7).integers(0, 256, (11, 13, 3), dtype=np.uint8)
    source = png_upload(rgb)
    compressed = client.post("/api/compress", files={"file": source})

    assert compressed.status_code == 200
    assert compressed.content.startswith(VERSIONED_MAGIC)
    assert compressed.headers["x-lossless-verified"] == "true"
    assert compressed.headers["x-psnr"] == "inf"
    assert compressed.headers["x-mse"] == "0.00000000"
    assert compressed.headers["x-codec-version"] == "research-1"
    assert float(compressed.headers["x-standard-bits-per-pixel"]) == pytest.approx(
        len(compressed.content) * 8 / (11 * 13)
    )
    assert float(compressed.headers["x-bits-per-channel-sample"]) == pytest.approx(
        len(compressed.content) * 8 / (11 * 13 * 3)
    )

    reconstructed = client.post(
        "/api/decompress",
        files={"file": ("sample.capx", compressed.content, "application/octet-stream")},
    )
    assert reconstructed.status_code == 200
    assert "x-lossless-verified" not in reconstructed.headers
    decoded = np.asarray(Image.open(io.BytesIO(reconstructed.content)).convert("RGB"))
    assert np.array_equal(decoded, rgb)

    verified = client.post(
        "/api/verify",
        files={
            "original": source,
            "compressed": ("sample.capx", compressed.content, "application/octet-stream"),
        },
    )
    assert verified.status_code == 200
    assert verified.json()["lossless"] is True
    assert verified.json()["mse"] == 0
    assert verified.json()["psnr"] == "inf"
    assert verified.json()["codec_version"] == "research-1"


def test_verify_detects_pixel_mismatch():
    original = np.zeros((3, 4, 3), dtype=np.uint8)
    other = np.full((3, 4, 3), 255, dtype=np.uint8)
    compressed = client.post(
        "/api/compress", files={"file": png_upload(other, "other.png")}
    )
    verified = client.post(
        "/api/verify",
        files={
            "original": png_upload(original),
            "compressed": ("other.capx", compressed.content, "application/octet-stream"),
        },
    )

    assert compressed.status_code == 200
    assert verified.status_code == 200
    assert verified.json()["lossless"] is False


def test_serves_built_frontend_when_dist_exists():
    if not Path("dist").is_dir():
        pytest.skip("Build the Vite frontend to enable the static-frontend assertion.")
    response = client.get("/")

    assert response.status_code == 200
    assert "CAP-RC+++" in response.text


def test_multiple_compressions_do_not_share_request_state():
    images = [
        np.full((4, 5, 3), 0, dtype=np.uint8),
        np.full((7, 3, 3), 200, dtype=np.uint8),
    ]

    responses = [
        client.post("/api/compress", files={"file": png_upload(rgb, f"{index}.png")})
        for index, rgb in enumerate(images)
    ]

    assert all(response.status_code == 200 for response in responses)
    assert [response.headers["x-image-width"] for response in responses] == ["5", "3"]
    assert [response.headers["x-image-height"] for response in responses] == ["4", "7"]


def test_rejects_corrupt_images_and_capx():
    bad_image = client.post(
        "/api/compress", files={"file": ("broken.png", b"not an image", "image/png")}
    )
    bad_capx = client.post(
        "/api/decompress",
        files={"file": ("broken.capx", b"not CAPX", "application/octet-stream")},
    )

    assert bad_image.status_code == 422
    assert bad_capx.status_code == 422


def test_rejects_images_over_pixel_limit():
    rgb = np.zeros((501, 500, 3), dtype=np.uint8)
    response = client.post("/api/compress", files={"file": png_upload(rgb)})

    assert response.status_code == 413


def test_rejects_oversized_upload():
    response = client.post(
        "/api/compress",
        files={"file": ("large.png", b"x" * (3 * 1024 * 1024 + 1), "image/png")},
    )

    assert response.status_code == 413


def test_compresses_grayscale_without_expanding_channels():
    gray = np.arange(63, dtype=np.uint8).reshape(7, 9)
    compressed = client.post("/api/compress", files={"file": gray_png_upload(gray)})

    assert compressed.status_code == 200
    assert compressed.headers["x-channel-count"] == "1"
    assert compressed.headers["x-raw-image-size"] == str(gray.size)
    assert compressed.headers["x-lossless-verified"] == "true"

    reconstructed = client.post(
        "/api/decompress",
        files={"file": ("gray.capx", compressed.content, "application/octet-stream")},
    )
    assert reconstructed.status_code == 200
    decoded = np.asarray(Image.open(io.BytesIO(reconstructed.content)))
    assert decoded.ndim == 2
    assert np.array_equal(decoded, gray)


def test_diagnostics_return_prediction_residuals_and_distribution():
    rgb = np.full((5, 7, 3), 127, dtype=np.uint8)
    response = client.post("/api/diagnostics", files={"file": png_upload(rgb)})

    assert response.status_code == 200
    diagnostics = response.json()
    assert diagnostics["residual_sample_count"] == rgb.size
    assert len(diagnostics["residual_histogram"]) == 1021
    assert sum(diagnostics["residual_histogram"]) == rgb.size
    assert diagnostics["residual_map"]["width"] == 7
    assert diagnostics["residual_map"]["height"] == 5


def test_rejects_transparent_images_instead_of_dropping_alpha():
    output = io.BytesIO()
    Image.fromarray(np.zeros((3, 4, 4), dtype=np.uint8), mode="RGBA").save(
        output, format="PNG"
    )

    response = client.post(
        "/api/compress",
        files={"file": ("alpha.png", output.getvalue(), "image/png")},
    )

    assert response.status_code == 415
    assert "Alpha/transparency" in response.json()["detail"]


@pytest.mark.parametrize(
    ("exception", "status"),
    [(ResourceLimitError("output too large"), 413), (CapxError("invalid codec data"), 422)],
)
def test_compression_maps_expected_codec_errors(exception, status):
    source = png_upload(np.zeros((1, 1, 3), dtype=np.uint8))
    with patch("api.index.encode_rgb", side_effect=exception):
        response = client.post("/api/compress", files={"file": source})

    assert response.status_code == status


def test_verify_rejects_excessive_aggregate_request_size(monkeypatch):
    monkeypatch.setattr("api.index.MAX_VERIFY_REQUEST_BYTES", 1)
    response = client.post(
        "/api/verify",
        files={
            "original": ("source.png", b"not reached", "image/png"),
            "compressed": ("source.capx", b"not reached", "application/octet-stream"),
        },
    )

    assert response.status_code == 413
