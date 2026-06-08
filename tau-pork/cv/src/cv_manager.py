"""CV manager — single-model (v9) inference for the TIL-AI Advanced CV task.

The local scorer (test_cv.py) overwrites every detection's score with 1.0 before
COCOeval, so confidence is NOT transmitted to the evaluator — the conf thresholds
below are the ONLY lever for precision. Emit confident boxes; don't flood with
low-confidence false positives. The whole optimization surface is these constants.
"""

import io
import logging
import os
from typing import Any

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ── Tunables (edit + rebuild, or override per-run with `docker run -e CV_*`) ──
MODEL_PATH = os.getenv("CV_MODEL", "models/1024.pt")  # == v9 (best, val mAP50-95 0.9395)
IMGSZ      = int(os.getenv("CV_IMGSZ", "1024"))       # match v9 training resolution
USE_TTA    = os.getenv("CV_TTA",  "0") == "1"         # ultralytics augment= (slower, sometimes +mAP)
USE_BLUR   = os.getenv("CV_BLUR", "0") == "1"         # test-time median blur (anti-noise)
NMS_IOU    = float(os.getenv("CV_NMS_IOU", "0.6"))
BASE_CONF  = float(os.getenv("CV_CONF", "0.25"))      # global confidence floor
MIN_AREA   = 4.0                                      # drop sub-pixel noise boxes

# Per-class overrides of BASE_CONF. Re-tune from the confusion matrix on the real
# advanced val (til test cv). Empty = uniform BASE_CONF.
CLASS_CONF: dict[int, float] = {}


class CVManager:
    def __init__(self) -> None:
        self.device = 0 if torch.cuda.is_available() else "cpu"
        log.info(
            "CV init: model=%s imgsz=%d tta=%s blur=%s conf=%.2f iou=%.2f",
            MODEL_PATH, IMGSZ, USE_TTA, USE_BLUR, BASE_CONF, NMS_IOU,
        )
        self.model = YOLO(MODEL_PATH)
        if self.device == 0:
            self.model.to("cuda:0")

    def cv(self, image_bytes: bytes) -> list[dict[str, Any]]:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        if USE_BLUR:
            import cv2
            img = Image.fromarray(cv2.medianBlur(np.array(img), 3))

        res = self.model.predict(
            img,
            imgsz=IMGSZ,
            device=self.device,
            conf=BASE_CONF,
            iou=NMS_IOU,
            augment=USE_TTA,
            verbose=False,
        )[0]

        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy().astype(int)

        out: list[dict[str, Any]] = []
        for i in np.argsort(-conf):  # highest-confidence first (maxDet cap)
            c = int(cls[i])
            if float(conf[i]) < CLASS_CONF.get(c, BASE_CONF):
                continue
            x1, y1, x2, y2 = xyxy[i]
            w, h = float(x2 - x1), float(y2 - y1)
            if w * h < MIN_AREA:
                continue
            out.append({"bbox": [float(x1), float(y1), w, h], "category_id": c})
        return out
