"""FastAPI service exposing the detector to the Streamlit front-end (and anything else).

Run:  uvicorn api.main:app --reload
Docs: http://localhost:8000/docs
"""
import time
from functools import lru_cache
from typing import List

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from blindnav import __version__, config
from blindnav.detector import Detector

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="BlindNav API", version=__version__)


class DetectionOut(BaseModel):
    label: str
    spoken_label: str
    confidence: float
    box: List[float]
    bearing_deg: float
    direction: str


class PredictResponse(BaseModel):
    detections: List[DetectionOut]
    latency_ms: float
    model: str
    image_width: int
    image_height: int


@lru_cache(maxsize=1)
def get_detector() -> Detector:
    """Created on first use so /health works even before the model is available."""
    return Detector()


@app.get("/health")
def health():
    return {"status": "ok", "model": config.MODEL_PATH, "version": __version__}


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    hfov_deg: float = Query(config.DEFAULT_HFOV_DEG, gt=10, lt=180,
                            description="Horizontal field of view of the camera, in degrees"),
    detector: Detector = Depends(get_detector),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="File is not a valid image")

    start = time.perf_counter()
    try:
        detections = detector.detect(image, hfov_deg=hfov_deg)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    latency_ms = (time.perf_counter() - start) * 1000

    return PredictResponse(
        detections=[
            DetectionOut(
                label=d.label,
                spoken_label=config.SPOKEN_NAMES.get(d.label, d.label),
                confidence=round(d.confidence, 4),
                box=[round(v, 1) for v in d.box],
                bearing_deg=round(d.bearing_deg, 2),
                direction=d.direction,
            )
            for d in detections
        ],
        latency_ms=round(latency_ms, 2),
        model=detector.model_path,
        image_width=image.shape[1],
        image_height=image.shape[0],
    )
