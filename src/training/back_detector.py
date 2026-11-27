"""Train the back field detector (YOLO, ultralytics) on the back boxes
(vision/back_ml/fields.py: checked by hand, else complete automatic ones),
and export it to ONNX for vision/back_ml.

Same protocol as the front detector (front_detector.py): only dev photos
train it; dev is split into FOLDS folds by barcode (vision.common.detector
.fold_of), the model of fold k trains on the other folds and is scored on
fold k, so every dev photo gets a prediction from a model that didn't see
it; the final model ("all") trains on all of dev and is the one used on
val. No model selection on held-out photos: fixed epochs, last weights.

Each photo gives two training images: the photo (turned upright) and the
crop of its table, as the pipeline reads both (a second pass on the crop,
where small cells have more pixels). Both images of a product are in the
same fold. Photos of old-format tables or without a table are negatives.

    pixi run -e detector train-back-detector [--folds 0 1 2 3 4 all]
        [--model yolo26n.pt] [--imgsz 1280] [--epochs 150] [--device 0]
        [--tag yolo26n_1280] [--install] [--limit N]

Writes the dataset and runs to data/detector/back/, each model to
data/detector/back/<tag>/<fold<k> | all>.onnx with its held-out scores in a
JSON next to it; --install copies the final model to models/back_detector.onnx.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import cv2
import pandas as pd

from training.processes import run_folds_apart, spawn_workers
from utils.constants import FILTER_PAIRS_OUTPUT_FILE, IMAGES_OUTPUT_DIR
from utils.logger import Logger
from vision.back_ml.fields import BACK_DETECTOR_DIR, CLASSES, training_boxes
from vision.back_ml.models import DETECTOR_PATH
from vision.common.detector import FOLDS, fold_of
from vision.common.image import rotate

log = Logger("train back detector")

# Per tag, so that trainings of different tags can run at the same time.
DATA_DIR = BACK_DETECTOR_DIR / "data"
RUNS_DIR = BACK_DETECTOR_DIR / "runs"
# Training images are re-encoded at most this size (enough for imgsz 1280).
MAX_SIDE = 1600
# Margin around the table for its crop (as vision/back_ml/pipeline.py).
CROP_MARGIN = 0.05
# A box cut by the crop is kept if this much of it is inside.
MIN_INSIDE = 0.6
SEED = 0
FINAL_VAL_PHOTOS = 64


def dev_entries(limit=None, ambiguous=False):
    products = pd.read_parquet(FILTER_PAIRS_OUTPUT_FILE)
    dev = set(products[products.split == "dev"].code)
    boxes = training_boxes(ambiguous=ambiguous)
    entries = {c: e for c, e in boxes.items() if c in dev}
    if limit:
        codes = sorted(entries)[:limit]
        entries = {c: entries[c] for c in codes}
    return entries


def yolo_lines(boxes, width, height):
    lines = []
    for b in boxes:
        x, y, w, h = b["box"]
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, width), min(y + h, height)
        if x1 <= x0 or y1 <= y0:
            continue
        lines.append(
            f"{CLASSES.index(b['cls'])} {(x0 + x1) / 2 / width:.6f} "
            f"{(y0 + y1) / 2 / height:.6f} {(x1 - x0) / width:.6f} "
            f"{(y1 - y0) / height:.6f}"
        )
    return lines


def crop_boxes(boxes, x0, y0, x1, y1):
    """The boxes inside the crop, in its coordinates (the table itself
    becomes the whole crop, less the margin)."""
    out = []
    for b in boxes:
        x, y, w, h = b["box"]
        ix0, iy0 = max(x, x0), max(y, y0)
        ix1, iy1 = min(x + w, x1), min(y + h, y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if (ix1 - ix0) * (iy1 - iy0) < MIN_INSIDE * w * h:
            continue
        out.append({"cls": b["cls"], "box": [ix0 - x0, iy0 - y0, ix1 - ix0, iy1 - iy0]})
    return out


def write_image(dataset, name, image, boxes):
    """images/<name>.jpg (at most MAX_SIDE) and labels/<name>.txt."""
    height, width = image.shape[:2]
    target = dataset / "images" / f"{name}.jpg"
    scale = min(MAX_SIDE / max(height, width), 1.0)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(target), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (dataset / "labels" / f"{name}.txt").write_text(
        "\n".join(yolo_lines(boxes, width, height))
    )
    return target


def write_dataset(dataset, entries):
    """{code: [image paths]}: the photo and, with a table box, its crop."""
    (dataset / "images").mkdir(parents=True, exist_ok=True)
    (dataset / "labels").mkdir(parents=True, exist_ok=True)
    images = {}
    for code, entry in entries.items():
        photo = cv2.imread(str(IMAGES_OUTPUT_DIR / "nutrition" / f"{code}.jpg"))
        photo = rotate(photo, entry["rotation"])
        if photo.shape[:2] != (entry["height"], entry["width"]):
            log.error(f"{code}: photo size changed since its boxes, skipped")
            continue
        boxes = entry["boxes"]
        paths = [write_image(dataset, code, photo, boxes)]
        tables = [b for b in boxes if b["cls"] == "table"]
        if tables:
            x, y, w, h = tables[0]["box"]
            mx, my = int(CROP_MARGIN * w), int(CROP_MARGIN * h)
            x0, y0 = max(0, x - mx), max(0, y - my)
            x1, y1 = min(photo.shape[1], x + w + mx), min(photo.shape[0], y + h + my)
            crop = photo[y0:y1, x0:x1]
            if crop.size:
                inner = crop_boxes(boxes, x0, y0, x1, y1)
                paths.append(write_image(dataset, f"{code}_table", crop, inner))
        images[code] = paths
    return images


def write_split(splits, name, images, train, held_out):
    split_dir = splits / name
    split_dir.mkdir(parents=True, exist_ok=True)
    # ultralytics always validates after training. The final model has no
    # held-out photos: a few training photos stand in (its numbers mean
    # nothing); all of dev would hold GBs of prefetched batches on a 15 GB
    # machine.
    val = held_out or sorted(train)[:FINAL_VAL_PHOTOS]
    for part, codes in (("train", train), ("val", val)):
        paths = [str(p) for c in sorted(codes) for p in images[c]]
        (split_dir / f"{part}.txt").write_text("\n".join(paths) + "\n")
    names = "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    config = split_dir / "data.yaml"
    config.write_text(
        f"path: {split_dir}\ntrain: train.txt\nval: val.txt\nnames:\n{names}"
    )
    return config


def train(name, config, args):
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(config),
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
        # Mirrored text doesn't occur; tables are a little tilted.
        fliplr=0.0,
        degrees=5.0,
        # A cell's class depends on the label left of it: mosaic tiles cut
        # that context, so they are fewer and stop before the end.
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        plots=False,
        verbose=False,
        cache=args.cache,
    )
    weights = RUNS_DIR / args.tag / name / "weights" / "last.pt"
    model = YOLO(str(weights))
    scores = model.val(
        data=str(config), imgsz=args.imgsz, device=args.device, plots=False
    )
    onnx = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True))
    target = BACK_DETECTOR_DIR / args.tag / f"{name}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, target)
    per_class = {
        CLASSES[int(c)]: float(ap)
        for c, ap in zip(scores.box.ap_class_index, scores.box.ap50)
    }
    return {
        "map50": float(scores.box.map50),
        "map50_95": float(scores.box.map),
        "precision": float(scores.box.mp),
        "recall": float(scores.box.mr),
        "ap50_per_class": per_class,
        "onnx": str(target),
        "onnx_mb": round(target.stat().st_size / 2**20, 1),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folds", nargs="+", default=[*map(str, range(FOLDS)), "all"])
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=30)
    parser.add_argument("--cache", default="ram", help="ram, disk or none")
    parser.add_argument("--tag", default="yolo26n_1280")
    parser.add_argument(
        "--ambiguous",
        action="store_true",
        help="also train on automatic entries with ambiguous boxes",
    )
    parser.add_argument("--limit", type=int, default=None, help="smoke test")
    parser.add_argument(
        "--install",
        action="store_true",
        help=f"copy the final model to {DETECTOR_PATH}",
    )
    args = parser.parse_args()
    args.cache = False if args.cache == "none" else args.cache
    return args


def install(args):
    if args.install:
        DETECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(BACK_DETECTOR_DIR / args.tag / "all.onnx", DETECTOR_PATH)
        log.info(f"Final model: {DETECTOR_PATH}")


def main():
    args = parse_args()
    if len(args.folds) > 1:
        run_folds_apart(args.folds)
        install(args)
        return
    spawn_workers()
    entries = dev_entries(args.limit, args.ambiguous)
    images = write_dataset(DATA_DIR / args.tag / "dataset", entries)
    splits = DATA_DIR / args.tag / "splits"
    positives = sum(bool(e["boxes"]) for c, e in entries.items() if c in images)
    log.info(
        f"{len(images)} dev photos ({positives} with boxes), "
        f"{sum(map(len, images.values()))} training images"
    )

    run_dir = BACK_DETECTOR_DIR / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    codes = list(images)
    for name in args.folds:
        if name == "all":
            config = write_split(splits, "all", images, codes, [])
        else:
            k = int(name)
            name = f"fold{k}"
            held_out = [c for c in codes if fold_of(c) == k]
            train_codes = [c for c in codes if fold_of(c) != k]
            config = write_split(splits, name, images, train_codes, held_out)
        log.info(f"Training {name}")
        scores = {"args": vars(args), **train(name, config, args)}
        log.info(f"{name}: {scores}")
        (run_dir / f"{name}.json").write_text(json.dumps(scores, indent=2))

    install(args)


if __name__ == "__main__":
    main()
