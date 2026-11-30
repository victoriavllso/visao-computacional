"""Locate the "ALTO EM" warning panels on the front photo with a YOLO
detector, exported to ONNX so it runs on ONNX Runtime (already used by the
OCR): ultralytics and torch are only needed to train it
(src/training/front_detector.py, pixi environment `detector`).

One class: the warning panel (the black box with the magnifier, "ALTO EM"
and up to three nutrients), as boxed in the front labels.
"""

from utils.constants import DATA_DIR, PROJECT_ROOT
from vision.common.detector import Box, Detector

MODEL_PATH = PROJECT_ROOT / "models" / "front_detector.onnx"
# Training data, runs and the cross-validation models.
DETECTOR_DIR = DATA_DIR / "detector"
# Low on purpose: the OCR of the crop decides, so a doubtful box costs one
# OCR call, a missed one a missed warning. All three right on dev
# (cross-validation): 0.05 / 0.1 / 0.25 / 0.5 → 97.8 / 97.6 / 97.6 / 97.6%;
# at 0.05, 14% of the boxes are false (an OCR call each) for 1 photo.
MIN_SCORE = 0.1

_detectors = {}


def detect_panels(image, model=MODEL_PATH, min_score=MIN_SCORE) -> list[Box]:
    """Warning panels on the photo, best first (one model per process)."""
    model = str(model)
    if model not in _detectors:
        _detectors[model] = Detector(model)
    return _detectors[model](image, min_score)
