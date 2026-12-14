"""YOLO wrapper shared by the live pipeline and the API.

ultralytics is imported lazily so unit tests and CI run without PyTorch installed.
"""
from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np

from . import config
from .spatial import bearing_deg, box_depth, direction_word, focal_from_hfov


@dataclass
class Detection:
    label: str
    confidence: float
    box: List[float]                  # x1, y1, x2, y2 in pixels
    bearing_deg: float
    direction: str
    distance_m: Optional[float] = None
    track_id: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)


class Detector:
    def __init__(self, model_path: Optional[str] = None, conf: Optional[float] = None,
                 allowed: Optional[Iterable[str]] = None):
        self.model_path = model_path or config.MODEL_PATH
        self.conf = config.CONF_THRESHOLD if conf is None else conf
        self.allowed = set(config.HAZARD_CLASSES if allowed is None else allowed)
        self._model = None

    def load(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
        return self._model

    def detect(
        self,
        bgr: np.ndarray,
        track: bool = False,
        depth: Optional[np.ndarray] = None,
        intrinsics: Optional[Tuple[float, float]] = None,   # (fx, tx) in pixels
        hfov_deg: Optional[float] = None,
    ) -> List[Detection]:
        h, w = bgr.shape[:2]
        if intrinsics is not None:
            fx, tx = intrinsics
        else:
            fx, tx = focal_from_hfov(w, hfov_deg or config.DEFAULT_HFOV_DEG), w / 2.0

        model = self.load()
        if track:
            result = model.track(bgr, persist=True, conf=self.conf, verbose=False)[0]
        else:
            result = model.predict(bgr, conf=self.conf, verbose=False)[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(classes)

        out: List[Detection] = []
        for box, c, cf, tid in zip(xyxy, classes, confs, ids):
            label = result.names[c]
            if label not in self.allowed:
                continue
            ang = bearing_deg((box[0] + box[2]) / 2.0, fx, tx)
            dist = box_depth(depth, box, bgr.shape) if depth is not None else None
            out.append(Detection(label, float(cf), [float(v) for v in box], ang,
                                 direction_word(ang), dist, tid))
        return out
