"""The back-ml models on ONNX Runtime: the field detector (YOLO, through the
front's Detector) and the photo-type classifier (YOLO-cls). Trained by
src/training/back_detector.py and back_classifier.py.

Class names come from the ONNX file's metadata (ultralytics writes them),
so a model trained with other classes fails loudly instead of mislabeling.
"""

import ast
import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from utils.constants import DATA_DIR, PROJECT_ROOT
from vision.back_ml.fields import BACK_DETECTOR_DIR, CLASSES
from vision.common.detector import Detector, fold_of

DETECTOR_PATH = PROJECT_ROOT / "models" / "back_detector.onnx"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "back_classifier.onnx"
# Cross-validation models: data/detector/back/<tag>/fold<k>.onnx and
# data/detector/back_cls/<tag>/fold<k>.onnx.
CLASSIFIER_DIR = DATA_DIR / "detector" / "back_cls"
# Photo types the classifier tells apart (folder names when training).
TYPES = ("readable", "old_format", "no_table")


def names_of(session):
    meta = session.get_modelmeta().custom_metadata_map
    names = ast.literal_eval(meta["names"]) if "names" in meta else {}
    return [names[i] for i in sorted(names)]


@dataclass
class Field:
    cls: str
    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def box(self):
        return [self.x, self.y, self.w, self.h]

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def cx(self):
        return self.x + self.w / 2


class FieldDetector:
    def __init__(self, path=DETECTOR_PATH):
        self.detector = Detector(path)
        names = names_of(self.detector.session)
        if names and tuple(names) != CLASSES:
            raise ValueError(f"{path}: classes {names}, expected {list(CLASSES)}")

    def __call__(self, image, min_score) -> list[Field]:
        return [
            Field(CLASSES[b.cls], b.x, b.y, b.w, b.h, b.score)
            for b in self.detector(image, min_score)
        ]


class TypeClassifier:
    """Probabilities of TYPES for a photo. The training images are letter-
    boxed squares (back_classifier.py), so ultralytics' resize and center
    crop keep the whole photo; the same letterbox is applied here."""

    def __init__(self, path=CLASSIFIER_PATH):
        import onnxruntime

        if not Path(path).exists():
            raise FileNotFoundError(f"{path}: train the classifier first")
        options = onnxruntime.SessionOptions()
        threads = int(os.environ.get("ORT_THREADS", 0))
        if threads:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        self.size = self.input.shape[2]
        self.names = names_of(self.session) or sorted(TYPES)
        if set(self.names) != set(TYPES):
            raise ValueError(f"{path}: classes {self.names}, expected {TYPES}")

    def __call__(self, image) -> dict:
        canvas = letterbox(image, self.size)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        output = self.session.run(None, {self.input.name: blob})[0][0]
        if not np.isclose(output.sum(), 1.0, atol=1e-3) or (output < 0).any():
            output = np.exp(output - output.max())
            output = output / output.sum()
        return {name: float(p) for name, p in zip(self.names, output)}


def letterbox(image, size, color=114):
    """Resize keeping the aspect ratio and pad to a centered square."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interpolation)
    canvas = np.full((size, size, 3), color, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


@lru_cache(maxsize=None)
def model_key(path):
    """Short id of a model file's contents, for cache keys."""
    digest = hashlib.sha1(Path(path).read_bytes()).hexdigest()[:10]
    return f"{Path(path).stem}_{digest}"


_loaded = {}


def detector(path):
    key = ("detector", str(path))
    if key not in _loaded:
        _loaded[key] = FieldDetector(path)
    return _loaded[key]


def classifier(path):
    key = ("classifier", str(path))
    if key not in _loaded:
        _loaded[key] = TypeClassifier(path)
    return _loaded[key]


def fold_models(code, tag, classifier_tag=None):
    """The cross-validation models that didn't train on this product."""
    k = fold_of(code)
    # 'tagA+tagB': an ensemble of both tags' fold models.
    detector_path = tuple(
        BACK_DETECTOR_DIR / t / f"fold{k}.onnx" for t in tag.split("+")
    )
    if len(detector_path) == 1:
        detector_path = detector_path[0]
    classifier_path = (
        CLASSIFIER_DIR / classifier_tag / f"fold{k}.onnx" if classifier_tag else None
    )
    return detector_path, classifier_path
