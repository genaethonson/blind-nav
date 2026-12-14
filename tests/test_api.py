"""Functional, integration, error-handling and performance tests for the API.

The real YOLO model is replaced by a stub so these run anywhere (CI, no GPU, no weights).
"""
import time

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app, get_detector  # noqa: E402
from blindnav.detector import Detection  # noqa: E402


class StubDetector:
    model_path = "stub.pt"

    def detect(self, image, hfov_deg=None, **_):
        h, w = image.shape[:2]
        return [Detection("dining table", 0.91, [w * 0.1, h * 0.4, w * 0.4, h * 0.9], -30.0, "on your left"),
                Detection("person", 0.88, [w * 0.6, h * 0.1, w * 0.8, h * 0.9], 20.0, "on your right")]


class BrokenDetector(StubDetector):
    def detect(self, image, **_):
        raise RuntimeError("model exploded")


def jpeg_bytes(w=320, h=240) -> bytes:
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), 127, np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def client():
    app.dependency_overrides[get_detector] = lambda: StubDetector()
    yield TestClient(app)
    app.dependency_overrides.clear()


def post(client, data, name="img.jpg", **params):
    return client.post("/predict", files={"file": (name, data, "image/jpeg")}, params=params)


# --- functional / integration ------------------------------------------------------------
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_expected_schema(client):
    r = post(client, jpeg_bytes())
    assert r.status_code == 200
    body = r.json()
    assert body["image_width"] == 320 and body["image_height"] == 240
    assert body["model"] == "stub.pt" and body["latency_ms"] >= 0
    labels = [d["spoken_label"] for d in body["detections"]]
    assert labels == ["table", "person"]          # COCO name mapped to a spoken name
    assert body["detections"][0]["direction"] == "on your left"


def test_predict_is_deterministic(client):
    a, b = post(client, jpeg_bytes()).json(), post(client, jpeg_bytes()).json()
    a.pop("latency_ms"), b.pop("latency_ms")
    assert a == b


# --- error handling -------------------------------------------------------------------------
def test_empty_file_rejected(client):
    assert post(client, b"").status_code == 400


def test_non_image_rejected(client):
    assert post(client, b"this is not an image").status_code == 400


def test_missing_file_is_422(client):
    assert client.post("/predict").status_code == 422


def test_oversize_rejected(client):
    assert post(client, b"0" * (10 * 1024 * 1024 + 1)).status_code == 413


@pytest.mark.parametrize("fov", [0, 5, 180, 500])
def test_bad_fov_rejected(client, fov):
    assert post(client, jpeg_bytes(), hfov_deg=fov).status_code == 422


def test_inference_failure_returns_500_with_message():
    app.dependency_overrides[get_detector] = lambda: BrokenDetector()
    try:
        r = post(TestClient(app), jpeg_bytes())
    finally:
        app.dependency_overrides.clear()
    assert r.status_code == 500 and "Inference failed" in r.json()["detail"]


# --- performance (API overhead only; model speed is measured by scripts/benchmark.py) -------
def test_api_overhead_is_small(client):
    data = jpeg_bytes(1280, 720)
    start = time.perf_counter()
    for _ in range(20):
        assert post(client, data).status_code == 200
    assert (time.perf_counter() - start) / 20 < 0.25   # < 250 ms per request incl. image decode
