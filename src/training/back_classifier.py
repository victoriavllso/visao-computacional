"""Train the back photo-type classifier (YOLO-cls, ultralytics) on the
`status` of the dev back hand labels, and export it to ONNX for
vision/back_ml/models.py.

Classes (vision.back_ml.models.TYPES): readable (ok, partial, linear),
old_format, no_table. It needs no boxes: every hand-labeled photo is a
training example. Same protocol as the detectors: 5 folds by barcode for
out-of-fold scores on dev, a final model on all of dev for val, fixed
epochs, last weights.

Photos are letterboxed to squares before training, so ultralytics' resize
and center crop keep the whole photo (inference letterboxes the same way).
The rare classes (old format: 51 dev photos, no table: 49, against ~850
readable) are repeated in training, up to MAX_REPEAT times, to balance.

    pixi run -e detector train-back-classifier [--folds 0 1 2 3 4 all]
        [--model yolo26n-cls.pt] [--imgsz 640] [--epochs 60] [--device 0]
        [--tag yolo26n_cls_640] [--install] [--limit N]

Writes data/detector/back_cls/<tag>/<fold<k> | all>.onnx, each with a JSON
of its held-out accuracy and confusion matrix.
"""

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import cv2
import pandas as pd

from labeling.labels import load_labels
from training.processes import run_folds_apart, spawn_workers
from utils.constants import FILTER_PAIRS_OUTPUT_FILE, IMAGES_OUTPUT_DIR
from utils.logger import Logger
from vision.back_ml.models import CLASSIFIER_DIR, CLASSIFIER_PATH, TYPES, letterbox
from vision.common.detector import FOLDS, fold_of

log = Logger("train back classifier")

SQUARES_DIR = CLASSIFIER_DIR / "squares"
SPLITS_DIR = CLASSIFIER_DIR / "splits"
RUNS_DIR = CLASSIFIER_DIR / "runs"
# Side of the letterboxed training images (enough for imgsz up to 1024).
SQUARE = 1024
STATUS_TYPE = {
    "ok": "readable",
    "partial": "readable",
    "linear": "readable",
    "old_format": "old_format",
    "no_table": "no_table",
}
MAX_REPEAT = 8
FINAL_VAL_PHOTOS = 64
SEED = 0


def dev_photos(limit=None):
    """{code: type} of the hand-labeled dev back photos."""
    products = pd.read_parquet(FILTER_PAIRS_OUTPUT_FILE)
    dev = set(products[products.split == "dev"].code)
    photos = {
        code: STATUS_TYPE[label["status"]]
        for code, label in load_labels().items()
        if code in dev and label.get("status") in STATUS_TYPE
    }
    if limit:
        # Keep every class in a smoke test.
        by_type = {t: sorted(c for c, k in photos.items() if k == t) for t in TYPES}
        photos = {c: t for t in TYPES for c in by_type[t][: max(2, limit // 3)]}
    return photos


def write_squares(photos):
    SQUARES_DIR.mkdir(parents=True, exist_ok=True)
    for code in photos:
        target = SQUARES_DIR / f"{code}.jpg"
        if not target.exists():
            image = cv2.imread(str(IMAGES_OUTPUT_DIR / "nutrition" / f"{code}.jpg"))
            cv2.imwrite(
                str(target), letterbox(image, SQUARE), [cv2.IMWRITE_JPEG_QUALITY, 92]
            )


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.symlink(source, target)


def write_split(name, photos, train, held_out):
    """ImageFolder layout: <split>/{train,val}/<type>/<code>.jpg (links)."""
    split_dir = SPLITS_DIR / name
    shutil.rmtree(split_dir, ignore_errors=True)
    counts = Counter(photos[c] for c in train)
    largest = max(counts.values())
    for code in train:
        kind = photos[code]
        repeat = min(MAX_REPEAT, max(1, round(largest / counts[kind])))
        for r in range(repeat):
            suffix = f"_{r}" if r else ""
            link(
                SQUARES_DIR / f"{code}.jpg",
                split_dir / "train" / kind / f"{code}{suffix}.jpg",
            )
    # ultralytics always validates after training. The final model has no
    # held-out photos: a few training photos stand in (its numbers mean
    # nothing). All of dev there kept ~2.5 GB of prefetched batches and ran
    # a 15 GB machine out of memory.
    for code in held_out or train[:FINAL_VAL_PHOTOS]:
        link(
            SQUARES_DIR / f"{code}.jpg",
            split_dir / "val" / photos[code] / f"{code}.jpg",
        )
    # Every class folder exists in both parts (ultralytics reads the names
    # from the folders).
    for part in ("train", "val"):
        for kind in TYPES:
            (split_dir / part / kind).mkdir(parents=True, exist_ok=True)
    return split_dir


def train(name, split_dir, args):
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(split_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=SEED,
        deterministic=True,
        project=str(RUNS_DIR / args.tag),
        name=name,
        exist_ok=True,
        val=False,  # no model selection: the last weights are kept
        fliplr=0.0,
        # Random crops keep most of the photo: a crop without the table
        # would still be labeled with its type. No erasing, for the same
        # reason.
        scale=0.2,
        erasing=0.0,
        plots=False,
        verbose=False,
    )
    weights = RUNS_DIR / args.tag / name / "weights" / "last.pt"
    model = YOLO(str(weights))
    onnx = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True))
    target = CLASSIFIER_DIR / args.tag / f"{name}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, target)
    return target


def held_out_scores(target, photos, codes):
    """Accuracy and confusion of the exported model on the held-out photos,
    run as the pipeline runs it (ONNX Runtime, letterbox)."""
    from vision.back_ml.models import TypeClassifier

    classifier = TypeClassifier(target)
    confusion = Counter()
    for code in codes:
        image = cv2.imread(str(IMAGES_OUTPUT_DIR / "nutrition" / f"{code}.jpg"))
        probabilities = classifier(image)
        predicted = max(probabilities, key=probabilities.get)
        confusion[f"{photos[code]} -> {predicted}"] += 1
    right = sum(
        n for k, n in confusion.items() if k.split(" -> ")[0] == k.split(" -> ")[1]
    )
    return {
        "photos": len(codes),
        "accuracy": right / len(codes) if codes else None,
        "confusion": dict(sorted(confusion.items())),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folds", nargs="+", default=[*map(str, range(FOLDS)), "all"])
    parser.add_argument("--model", default="yolo26n-cls.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tag", default="yolo26n_cls_640")
    parser.add_argument("--limit", type=int, default=None, help="smoke test")
    parser.add_argument(
        "--install",
        action="store_true",
        help=f"copy the final model to {CLASSIFIER_PATH}",
    )
    return parser.parse_args()


def install(args):
    if args.install:
        CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CLASSIFIER_DIR / args.tag / "all.onnx", CLASSIFIER_PATH)
        log.info(f"Final model: {CLASSIFIER_PATH}")


def main():
    args = parse_args()
    if len(args.folds) > 1:
        run_folds_apart(args.folds)
        install(args)
        return
    spawn_workers()
    photos = dev_photos(args.limit)
    write_squares(photos)
    log.info(f"{len(photos)} dev photos: {dict(Counter(photos.values()))}")

    run_dir = CLASSIFIER_DIR / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    codes = list(photos)
    for name in args.folds:
        if name == "all":
            held_out, train_codes = [], codes
        else:
            k = int(name)
            name = f"fold{k}"
            held_out = [c for c in codes if fold_of(c) == k]
            train_codes = [c for c in codes if fold_of(c) != k]
        split_dir = write_split(name, photos, train_codes, held_out)
        log.info(f"Training {name}")
        target = train(name, split_dir, args)
        # The final model has no held-out photos: scored on its training
        # photos (a sanity check, not an estimate).
        scores = {
            "args": vars(args),
            "onnx": str(target),
            **held_out_scores(target, photos, held_out or train_codes),
        }
        log.info(f"{name}: {scores}")
        (run_dir / f"{name}.json").write_text(json.dumps(scores, indent=2))

    install(args)


if __name__ == "__main__":
    main()
