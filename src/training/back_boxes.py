"""Make the back detector's training boxes automatically: RapidOCR reads
each dev back photo whole, with a box per word, and the hand-labeled values
are matched with the words (training/autobox.py).

    pixi run back-boxes [--split dev] [--limit N] [--workers 32]
        [--model medium] [--codes 789... ...] [--draw data/debug/back_boxes]

Photos the labels call old format or no table get an entry without boxes
(negatives). Photos on their side or upside down: the photo is read turned
(90, 270, 180) when the upright reading doesn't place every labeled value,
and the turn that places most is kept (ties: as it is).

Writes labels/back_boxes_auto/auto_boxes.jsonl (the whole file, or the entries
of --codes / --limit merged into it) and prints the coverage. The OCR is
cached in data/cache/back_boxes_ocr/, so changes to the matching rerun in
seconds. Entries left incomplete or ambiguous are for a person to check in
the labeling tool (/back-boxes); --draw saves each photo with its boxes.
"""

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("ORT_THREADS", "1")

sys.path.append(str(Path(__file__).parent.parent))

import cv2
import pandas as pd
from tqdm import tqdm

from labeling.labels import USABLE_STATUSES, load_labels
from utils.constants import DATA_DIR, FILTER_PAIRS_OUTPUT_FILE, IMAGES_OUTPUT_DIR
from utils.logger import Logger
from training.autobox import auto_boxes, no_boxes
from vision.back_ml.fields import AUTO_BOXES_FILE, CLASSES, load_auto_boxes
from vision.common.cache import OcrCache
from vision.common.image import rotate
from vision.common.ocr import fetch_models, rapidocr_engine

log = Logger("back boxes")

CACHE_DIR = DATA_DIR / "cache" / "back_boxes_ocr"
# Turns tried, in order, when the photo as it is doesn't place every value.
TURNS = (90, 270, 180)
COLORS = {
    "table": (128, 128, 128),
    "basis_header": (255, 128, 0),
    "added_sugars_value": (0, 160, 255),
    "saturated_fat_value": (0, 0, 255),
    "sodium_value": (0, 200, 0),
    "not_significant_sentence": (200, 0, 200),
}


def word_lines(image, model):
    """RapidOCR's lines with their word boxes, as plain lists (cacheable):
    [[quad, text, score, [[word, score, quad], ...]], ...]."""
    output = rapidocr_engine(model)(image, return_word_box=True)
    if output.boxes is None:
        return []
    words = output.word_results or [()] * len(output.txts)
    if len(words) != len(output.txts):
        words = [()] * len(output.txts)
    return [
        [
            [[float(x), float(y)] for x, y in box],
            text,
            float(score),
            [
                [w[0], float(w[1]), [[float(x), float(y)] for x, y in w[2]]]
                for w in line_words
                if w and len(w) == 3
            ],
        ]
        for box, text, score, line_words in zip(
            output.boxes, output.txts, output.scores, words
        )
    ]


def box_photo(task):
    code, label, model = task
    if label["status"] not in USABLE_STATUSES:
        return {"code": code, "rotation": 0, **size(code, 0), **no_boxes()}

    image = cv2.imread(str(IMAGES_OUTPUT_DIR / "nutrition" / f"{code}.jpg"))
    cache = OcrCache(code, CACHE_DIR)
    best = None
    try:
        for degrees in (0, *TURNS):
            turned = rotate(image, degrees)
            lines = cache.get(
                f"r{degrees}_{model}_words", turned, lambda: word_lines(turned, model)
            )
            entry = auto_boxes(lines, label)
            entry.update(
                code=code,
                rotation=degrees,
                height=turned.shape[0],
                width=turned.shape[1],
            )
            # Most non-zero values placed (zeros match by chance on text read
            # sideways), then the most nutrition words read (text upright),
            # then values placed and fewest doubts; ties keep the earlier turn.
            key = (
                entry["found_nonzero"],
                entry["nutrition_lines"],
                entry["found"],
                -len(entry["ambiguous"]),
            )
            if best is None or key > best[0]:
                best = (key, entry)
            if not entry["missing"]:
                break
    finally:
        cache.save()
    return best[1]


def size(code, degrees):
    image = cv2.imread(str(IMAGES_OUTPUT_DIR / "nutrition" / f"{code}.jpg"))
    height, width = rotate(image, degrees).shape[:2]
    return {"width": width, "height": height}


def draw(entry, directory):
    image = cv2.imread(str(IMAGES_OUTPUT_DIR / "nutrition" / f"{entry['code']}.jpg"))
    image = rotate(image, entry["rotation"])
    thickness = max(2, max(image.shape[:2]) // 500)
    for b in entry["boxes"]:
        x, y, w, h = b["box"]
        color = COLORS[b["cls"]]
        cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(
            image,
            b["cls"],
            (x, max(y - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            thickness / 3,
            color,
            max(1, thickness // 2),
        )
    flag = "ok" if entry["complete"] and not entry["ambiguous"] else "check"
    cv2.imwrite(str(directory / f"{flag}_{entry['code']}.jpg"), image)


def report(entries):
    readable = [e for e in entries if e["found"] or e["missing"] or e.get("unboxed")]
    complete = [e for e in readable if e["complete"]]
    clean = [e for e in complete if not e["ambiguous"]]
    classes = Counter(b["cls"] for e in entries for b in e["boxes"])
    missing = Counter(m for e in entries for m in e["missing"])
    unboxed = Counter(u for e in entries for u in e.get("unboxed", []))
    ambiguous = Counter(a for e in entries for a in e["ambiguous"])
    log.info(f"{len(entries)} photos: {len(entries) - len(readable)} negatives")
    if readable:
        log.info(
            f"Readable: {len(readable)}; complete {len(complete)}"
            f" ({len(complete) / len(readable):.1%}), complete and unambiguous"
            f" {len(clean)} ({len(clean) / len(readable):.1%})"
        )
    log.info(f"Boxes: {dict((c, classes[c]) for c in CLASSES)}")
    log.info(
        f"Missing: {dict(missing)}; unboxed: {dict(unboxed)};"
        f" ambiguous: {dict(ambiguous)}"
    )
    turned = Counter(e["rotation"] for e in entries if e["rotation"])
    if turned:
        log.info(f"Turned: {dict(turned)}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", default="dev", choices=["dev"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--codes", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--model", default="medium", choices=["small", "medium"])
    parser.add_argument("--draw", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    products = pd.read_parquet(FILTER_PAIRS_OUTPUT_FILE)
    codes = set(products[products.split == args.split].code)
    labels = {c: l for c, l in load_labels().items() if c in codes}
    selected = sorted(labels)
    if args.codes:
        selected = [c for c in args.codes if c in labels]
    elif args.limit:
        selected = list(pd.Series(selected).sample(args.limit, random_state=0))
    log.info(f"{len(selected)} {args.split} photos with a back label")

    with ProcessPoolExecutor(1) as pool:
        pool.submit(fetch_models, args.model).result()
    tasks = [(c, labels[c], args.model) for c in selected]
    with ProcessPoolExecutor(args.workers) as pool:
        entries = list(
            tqdm(
                pool.map(box_photo, tasks, chunksize=2), total=len(tasks), unit="photo"
            )
        )
    report(entries)

    # A partial run updates its entries and keeps the others.
    merged = {} if len(selected) == len(labels) else load_auto_boxes()
    merged.update({e["code"]: e for e in entries})
    AUTO_BOXES_FILE.parent.mkdir(parents=True, exist_ok=True)
    AUTO_BOXES_FILE.write_text(
        "".join(json.dumps(merged[c]) + "\n" for c in sorted(merged))
    )
    log.info(f"{len(merged)} entries in {AUTO_BOXES_FILE}")

    if args.draw:
        args.draw.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            if entry["boxes"]:
                draw(entry, args.draw)
        log.info(f"Drawings in {args.draw}")


if __name__ == "__main__":
    main()
