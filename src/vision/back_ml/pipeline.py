"""Read the nutrition table of a back photo with the learned models.

    photo ─► classifier: old format / no table? ─► abstain
          ─► detector on the photo (turned when nothing is found upright)
          ─► detector again on the table's crop (small cells, more pixels)
          ─► each value cell: RapidOCR recognition → number
             (the row's label, left of the cell, must be the nutrient's)
          ─► '100 g' / '100 ml' header → basis; "não contém" sentence → 0
          ─► BackResult, as the classical read_back returns

    read_back_ml(image, detector_path=None, classifier_path=None, cache=None)

`cache`: an OcrCache (vision/common/cache.py) of data/cache/back_ml/, keyed by
model, so rule changes rerun without the models.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from rules.anvisa import Basis, Nutrient, NutritionFacts
from utils.constants import DATA_DIR
from vision.back_ml import models
from vision.back_ml.fields import VALUE_CLASSES
from vision.back_ml.models import Field
from vision.common.image import rotate
from vision.common.nutrition import (
    NOT_SIGNIFICANT_KEYS,
    find_label,
    not_significant,
    plausible,
)
from vision.common.ocr import limit_onnx_threads, rapidocr_lines
from vision.common.result import BackResult, Features, PhotoType, Reading
from vision.common.text import TOKEN, Word, normalize, parse_number, similarity

CACHE_DIR = DATA_DIR / "cache" / "back_ml"
# Boxes below this score are ignored. Low on purpose: the reading and the
# label check decide; a missed cell is an unknown value.
MIN_SCORE = 0.2
# Detections are computed (and cached) down to this score; each use filters.
DETECT_FLOOR = 0.01
# A field class the table-crop pass lacks is taken from the full photo.
FILL = True
# A value class still without a cell takes its best candidate down to this
# score (None: off), from the full photo and crop passes (no extra detector
# run), then from FALLBACK_PASSES run only for it: "tables" (a crop on every
# table box) and "tiles" (2x2 overlapping tiles of the photo). The "não
# contém" sentence wins over these weak cells. On val the passes take the
# back from 87.2% to 90.1% (app verdicts 80.4% -> 82.4%) for about one more
# detector run a photo (2.2 -> 3.3 on average); () turns them off.
FALLBACK_SCORE = 0.01
FALLBACK_PASSES = ("tables", "tiles")
TILE_OVERLAP = 0.15
# Several detectors (an ensemble): class-wise NMS of their boxes at this IoU.
ENSEMBLE_IOU = 0.5
# Turn the photo every way and keep the best, instead of stopping at the
# first turn with a strong value cell.
TURN_ALL = True
# The sentence box holds the sentence: its nutrients count without the exact
# 'signific' anchor (OCR: 'sinificativas', 'signicativas') when a looser
# anchor is read.
SENTENCE_LOOSE = False
# The sentence's zero beats every cell of a nutrient it lists, as in the
# classical pipeline (otherwise only the weak FILL / fallback cells).
SENTENCE_WINS = True
LOOSE_ANCHOR = re.compile(r"contem|quantidad|ficativ|signif|nificat")
# Photo turned when no value cell scores this much upright.
TURN_SCORE = 0.5
TURNS = (90, 270, 180)
# Second pass on the table's crop, with this margin (share of its size).
CROP_PASS = True
CROP_MARGIN = 0.05
# Photo type: the classifier's old format / no table wins at this
# probability. Without a classifier, a photo with no field is "no table".
OLD_FORMAT_MIN = 0.9
NO_TABLE_MIN = 0.5
# Cells are padded and scaled before recognition (RapidOCR's recognizer
# reads lines 48 px tall).
CELL_PAD = 0.25
CELL_HEIGHT = 48
# Check the row's label left of a value cell (reading it with the
# recognizer on a strip as tall as the cell). Off: on dev (out-of-fold,
# 2026-11-28) the check threw away more right values than wrong rows it
# stopped, often reading the row above (a sodium cell's label as "Fibras");
# off, the back's all-three-right went 73.8% -> 79.7% and the app's verdict
# 70.2% -> 73.2% (violations caught 49 -> 52 of 54, false accusations 7 -> 11).
LABEL_CHECK = False
# How far left of a cell its label is looked for without a table box, in
# cell heights.
LABEL_REACH = 15
# Words of the other rows: a cell whose nearest label is one of these
# belongs to another row (normalized; matched with SequenceMatcher ≥ 0.8).
OTHER_ROWS = (
    "totais",
    "trans",
    "insaturadas",
    "monoinsaturadas",
    "poliinsaturadas",
    "fibras",
    "alimentares",
    "proteinas",
    "carboidratos",
    "energetico",
    "colesterol",
    "lactose",
    "galactose",
)
OTHER_ROW_SIMILARITY = 0.8
RECOGNIZER = "small"
_recognizer = None


def recognizer():
    """A RapidOCR engine of its own for recognition-only calls: a call with
    use_det=False changes the engine's defaults, and the classical pipeline
    (hybrid mode, same process) would then get no detection."""
    global _recognizer
    if _recognizer is None:
        import logging

        from rapidocr import RapidOCR

        limit_onnx_threads()
        _recognizer = RapidOCR()
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return _recognizer


@dataclass
class MlBackResult(BackResult):
    fields: list = field(default_factory=list, repr=False)
    type_probabilities: dict = field(default_factory=dict)
    # Detector score of each value's cell (hybrid mode).
    scores: dict = field(default_factory=dict)


class ReadMemo:
    """Results kept for one read when no OcrCache is given: the fallback
    asks again for detections the first passes already made (lower score)."""

    def __init__(self):
        self.entries = {}

    def get(self, key, image, compute):
        if key not in self.entries:
            self.entries[key] = compute()
        return self.entries[key]


def _cached(cache, key, image, compute):
    return compute() if cache is None else cache.get(key, image, compute)


def iou(a, b):
    x0, y0 = max(a.x, b.x), max(a.y, b.y)
    x1, y1 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def merge(fields):
    """Class-wise NMS: the best box of each overlapping group."""
    kept = []
    for f in sorted(fields, key=lambda f: -f.score):
        if all(k.cls != f.cls or iou(k, f) < ENSEMBLE_IOU for k in kept):
            kept.append(f)
    return kept


def detect(image, path, cache, key, min_score=None):
    """Fields of at least `min_score` (MIN_SCORE); `path` may be a list of
    detectors (an ensemble)."""
    min_score = MIN_SCORE if min_score is None else min_score
    paths = path if isinstance(path, (list, tuple)) else [path]
    found = []
    for one in paths:
        raw = _cached(
            cache,
            f"{key}_{models.model_key(one)}_f{DETECT_FLOOR}",
            image,
            lambda: [
                [f.cls, f.x, f.y, f.w, f.h, f.score]
                for f in models.detector(one)(image, DETECT_FLOOR)
            ],
        )
        found += [Field(*f) for f in raw]
    if len(paths) > 1:
        found = merge(found)
    return [f for f in found if f.score >= min_score]


def value_strength(fields):
    best = {}
    for f in fields:
        if f.cls in VALUE_CLASSES.values():
            best[f.cls] = max(best.get(f.cls, 0), f.score)
    return sum(best.values()), max(best.values(), default=0)


def turn_and_detect(image, path, cache):
    """(degrees, turned photo, fields): upright unless a turn finds the
    value cells with a better total score."""
    fields = detect(image, path, cache, "r0_det")
    best = (value_strength(fields)[0], 0, image, fields)
    if value_strength(fields)[1] >= TURN_SCORE:
        return 0, image, fields
    for degrees in TURNS:
        turned = rotate(image, degrees)
        found = detect(turned, path, cache, f"r{degrees}_det")
        total, top = value_strength(found)
        if total > best[0]:
            best = (total, degrees, turned, found)
        if top >= TURN_SCORE and not TURN_ALL:
            break
    return best[1], best[2], best[3]


def crop_box(image, t):
    height, width = image.shape[:2]
    mx, my = int(CROP_MARGIN * t.w), int(CROP_MARGIN * t.h)
    x0, y0 = max(0, t.x - mx), max(0, t.y - my)
    x1, y1 = min(width, t.x + t.w + mx), min(height, t.y + t.h + my)
    return x0, y0, x1, y1


def detect_in(image, region, path, cache, key, min_score):
    """Fields found in a region of the image, in the image's coordinates."""
    x0, y0, x1, y1 = region
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    found = detect(crop, path, cache, f"{key}{x0}-{y0}-{x1}-{y1}", min_score)
    return [Field(f.cls, f.x + x0, f.y + y0, f.w, f.h, f.score) for f in found]


def tiles(image):
    height, width = image.shape[:2]
    h, w = int(height * (0.5 + TILE_OVERLAP / 2)), int(width * (0.5 + TILE_OVERLAP / 2))
    return [(x0, y0, x0 + w, y0 + h) for y0 in (0, height - h) for x0 in (0, width - w)]


def fill_and_fallback(image, full, fields, path, cache, degrees):
    """(fields, extra classes): FILL and FALLBACK_SCORE above."""
    have = {f.cls for f in fields}
    extra = set()
    if FILL:
        for cls in {f.cls for f in full} - have - {"table"}:
            best = max((f for f in full if f.cls == cls), key=lambda f: f.score)
            fields = [*fields, best]
            extra.add(cls)
        have = {f.cls for f in fields}
    if FALLBACK_SCORE is None:
        return fields, extra
    missing = [c for c in VALUE_CLASSES.values() if c not in have]
    if not missing:
        return fields, extra
    weak = detect(image, path, cache, f"r{degrees}_det", FALLBACK_SCORE)
    tables = sorted((f for f in fields if f.cls == "table"), key=lambda f: -f.score)
    if tables:
        weak += detect_in(
            image,
            crop_box(image, tables[0]),
            path,
            cache,
            f"r{degrees}_crop",
            FALLBACK_SCORE,
        )
    passes = [weak]
    if "tables" in FALLBACK_PASSES:
        others = [
            f
            for f in detect(image, path, cache, f"r{degrees}_det", FALLBACK_SCORE)
            if f.cls == "table"
        ]
        passes.append(
            [
                g
                for t in others[:4]
                for g in detect_in(
                    image,
                    crop_box(image, t),
                    path,
                    cache,
                    f"r{degrees}_crop",
                    FALLBACK_SCORE,
                )
            ]
        )
    if "tiles" in FALLBACK_PASSES:
        passes.append(
            [
                g
                for region in tiles(image)
                for g in detect_in(
                    image, region, path, cache, f"r{degrees}_tile", FALLBACK_SCORE
                )
            ]
        )
    for candidates in passes:
        for cls in list(missing):
            found = [f for f in candidates if f.cls == cls]
            if found:
                fields = [*fields, max(found, key=lambda f: f.score)]
                extra.add(cls)
                missing.remove(cls)
        if not missing:
            break
    return fields, extra


def crop_pass(image, fields, path, cache, degrees):
    """Detect again on the best table box's crop; boxes back in the photo's
    coordinates. The photo's fields when there's no table or nothing is
    found in it."""
    tables = sorted((f for f in fields if f.cls == "table"), key=lambda f: -f.score)
    if not tables:
        return fields
    t = tables[0]
    inner = [
        f
        for f in detect_in(
            image, crop_box(image, t), path, cache, f"r{degrees}_crop", MIN_SCORE
        )
        if f.cls != "table"
    ]
    if not any(f.cls in VALUE_CLASSES.values() for f in inner):
        return fields
    return [t, *inner]


def cut(image, box, pad=CELL_PAD, height=CELL_HEIGHT):
    """The box, padded, scaled to `height` px (never shrunk below)."""
    x, y, w, h = box
    px, py = int(pad * h), int(pad * h)
    H, W = image.shape[:2]
    x0, y0 = max(0, int(x - px)), max(0, int(y - py))
    x1, y1 = min(W, int(x + w + px)), min(H, int(y + h + py))
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    scale = height / crop.shape[0]
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop


def recognize(image, box, cache, key):
    """(text, score) of a one-line box, by RapidOCR's recognizer alone."""
    crop = cut(image, box)
    if crop is None:
        return "", 0.0

    def run():
        output = recognizer()(crop, use_det=False, use_cls=False, use_rec=True)
        if not output.txts:
            return ["", 0.0]
        return [output.txts[0], float(output.scores[0])]

    text, score = _cached(cache, f"rec_{key}", crop, run)
    return text, score


# Letters the recognizer reads for digits ('O,5 g', '1O mg', 'l5 g'). TOKEN
# cuts a letter off the digits next to it ('O' | ',5'), so they are fixed
# before tokenizing: in a run that holds a real digit, and a lone 'O' just
# before its unit ('Og', 'O mg'). Letters alone ('lo', 'll') aren't numbers.
DIGIT_RUN = re.compile(r"[\dOolI][\dOolI.,]*")
LONE_ZERO = re.compile(r"(?<![^\W\d_])[Oo](?=\s*m?g\b)")
# A decimal comma with a space after it: '0, 5 g'.
SPACED_DECIMAL = re.compile(r"(\d[.,])\s+(?=\d)")
# A decimal separator read twice: '1,.8', '0.,29'.
DOUBLE_SEPARATOR = re.compile(r"(?<=\d)[.,]{2,}(?=\d)")
LETTER_DIGITS = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"})


def fix_digits(text):
    text = DIGIT_RUN.sub(
        lambda m: (
            m.group().translate(LETTER_DIGITS)
            if any(c.isdigit() for c in m.group())
            else m.group()
        ),
        text,
    )
    text = DOUBLE_SEPARATOR.sub(",", text)
    return SPACED_DECIMAL.sub(r"\1", LONE_ZERO.sub("0", text))


# Linear text 'Sódio 41 mg': the crop of the value often starts on the name's
# last letter, read as a digit ('041m', '0589m'), which would parse as 0.41
# (a decimal separator lost). Sodium is printed in whole mg or one decimal,
# never as '0,41' without the comma, so its leading zero there is the letter.
GLUED_ZERO = re.compile(r"(?<![\d.,])0(?=\d{2,}(?![\d.,]))")


def first_number(text, nutrient=None):
    text = fix_digits(text)
    if nutrient is Nutrient.SODIUM:
        text = GLUED_ZERO.sub("", text)
    for match in TOKEN.finditer(text):
        token = match.group()
        if token.startswith(("(", "[")):  # per portion, %VD
            continue
        if not any(c.isdigit() for c in token):
            continue
        value = parse_number(token)
        if value is not None:
            return value
    return None


def label_agrees(text, nutrient):
    """Whether the label nearest a cell (the end of `text`, read left of
    it) is the nutrient's: True, False (another row's), or None (no label
    read)."""
    tokens = [m.group() for m in TOKEN.finditer(text)]
    for token in reversed(tokens):
        word = normalize(token)
        if len(word) < 4 or not word.isalpha():
            continue
        for other in Nutrient:
            if find_label([Word(token, 0, 0, 1, 1)], other) is not None:
                return other is nutrient
        if any(similarity(word, w) >= OTHER_ROW_SIMILARITY for w in OTHER_ROWS):
            return False
    return None


def label_box(cell, table):
    """The strip left of a cell, on its row: from the table's left edge
    (or LABEL_REACH cell heights) to the cell."""
    x0 = (
        table.x
        if table is not None and table.x < cell.x
        else cell.x - LABEL_REACH * cell.h
    )
    x0 = max(0, int(x0))
    return [x0, cell.y, max(1, cell.x - x0), cell.h]


def read_value(image, nutrient, fields, table, cache, degrees):
    """(value, source, score) of the nutrient from its best readable cell."""
    cells = sorted(
        (f for f in fields if f.cls == VALUE_CLASSES[nutrient]), key=lambda f: -f.score
    )
    for cell in cells[:2]:
        key = f"r{degrees}_{cell.x}-{cell.y}-{cell.w}-{cell.h}"
        text, _ = recognize(image, cell.box, cache, key)
        value = first_number(text, nutrient)
        if value is None or not plausible(nutrient, value):
            continue
        if LABEL_CHECK and cell.x > 0:
            strip = label_box(cell, table)
            label_text, _ = recognize(image, strip, cache, f"{key}_label")
            if label_agrees(label_text, nutrient) is False:
                return None, "ml:label_mismatch", cell.score
        return value, "ml:cell", cell.score
    return None, None, 0.0


def read_basis(image, fields, cache, degrees):
    headers = sorted(
        (f for f in fields if f.cls == "basis_header"), key=lambda f: -f.score
    )
    for header in headers[:2]:
        key = f"r{degrees}_{header.x}-{header.y}-{header.w}-{header.h}"
        text = normalize(recognize(image, header.box, cache, key)[0])
        if re.search(r"100m[l1i]", text):
            return Basis.LIQUID
        if re.search(r"100[g9]", text):
            return Basis.SOLID
    return None


def read_sentence(image, fields, cache, degrees):
    """Nutrients the "não contém quantidades significativas" sentence lists
    (RapidOCR detection + recognition on its box: several lines)."""
    sentences = [f for f in fields if f.cls == "not_significant_sentence"]
    if not sentences:
        return set()
    best = max(sentences, key=lambda f: f.score)
    crop = cut(image, best.box, pad=0.05, height=0)
    if crop is None:
        return set()
    key = f"sentence_r{degrees}_{best.x}-{best.y}-{best.w}-{best.h}"
    lines = _cached(cache, key, crop, lambda: rapidocr_lines(crop, RECOGNIZER))
    rows = [[Word(text, 0, 0, 1, 1)] for _, text, _ in lines]
    found = not_significant(rows)
    if found or not SENTENCE_LOOSE:
        return found
    text = normalize(" ".join(text for _, text, _ in lines))
    if not LOOSE_ANCHOR.search(text):
        return set()
    text = text.split("percentual")[0]
    return {
        n for n, keys in NOT_SIGNIFICANT_KEYS.items() if any(k in text for k in keys)
    }


def photo_type(probabilities, fields):
    found = any(f.cls in VALUE_CLASSES.values() for f in fields)
    if probabilities.get("old_format", 0) >= OLD_FORMAT_MIN:
        return PhotoType.OLD_FORMAT
    if probabilities.get("no_table", 0) >= NO_TABLE_MIN and not found:
        return PhotoType.NO_TABLE
    if found or any(
        f.cls in ("basis_header", "not_significant_sentence") for f in fields
    ):
        return PhotoType.TABLE
    return PhotoType.NO_TABLE


def read_back_ml(
    image, detector_path=None, classifier_path=None, cache=None
) -> MlBackResult:
    if isinstance(image, (str, Path)):
        path, image = image, cv2.imread(str(image))
        if image is None:
            raise FileNotFoundError(path)
    detector_path = detector_path or models.DETECTOR_PATH
    cache = ReadMemo() if cache is None else cache
    # None: the installed classifier, if there is one; False: none.
    if classifier_path is None and models.CLASSIFIER_PATH.exists():
        classifier_path = models.CLASSIFIER_PATH
    classifier_path = classifier_path or None

    probabilities = {}
    if classifier_path is not None:
        probabilities = _cached(
            cache,
            f"type_{models.model_key(classifier_path)}",
            image,
            lambda: models.classifier(classifier_path)(image),
        )

    degrees, turned, fields = turn_and_detect(image, detector_path, cache)
    full = fields
    if CROP_PASS:
        fields = crop_pass(turned, fields, detector_path, cache, degrees)
    fields, extra = fill_and_fallback(
        turned, full, fields, detector_path, cache, degrees
    )
    kind = photo_type(probabilities, fields)

    values, sources, scores, matches = {}, {}, {}, {}
    if kind.readable:
        tables = [f for f in fields if f.cls == "table"]
        table = max(tables, key=lambda f: f.score) if tables else None
        listed = read_sentence(turned, fields, cache, degrees)
        for nutrient in Nutrient:
            if nutrient in listed and (
                SENTENCE_WINS or VALUE_CLASSES[nutrient] in extra
            ):
                continue  # the sentence wins over a weak cell
            value, source, score = read_value(
                turned, nutrient, fields, table, cache, degrees
            )
            if source:
                sources[nutrient] = source
                scores[nutrient] = score
            if value is not None:
                values[nutrient] = value
                matches[nutrient] = ("cell", value)
        for nutrient in listed:
            if nutrient not in values:
                values[nutrient] = 0.0
                sources[nutrient] = "ml:not_significant"
                matches[nutrient] = ("não contém quantidades significativas", 0.0)
        basis = read_basis(turned, fields, cache, degrees)
    else:
        basis = None

    facts = NutritionFacts(
        basis=basis,
        added_sugars_g=values.get(Nutrient.ADDED_SUGARS),
        saturated_fat_g=values.get(Nutrient.SATURATED_FAT),
        sodium_mg=values.get(Nutrient.SODIUM),
    )
    labels = {n for n, c in VALUE_CLASSES.items() if any(f.cls == c for f in fields)}
    reading = Reading(facts=facts, matches=matches, labels=labels, sources=sources)
    features = Features(
        ruled_rows=0,
        nutrition_words=0,
        has_100_header=any(f.cls == "basis_header" for f in fields),
        has_added_sugars=Nutrient.ADDED_SUGARS in labels,
        has_per_100_text=False,
        has_explicit_linear=False,
        has_new_format_text=False,
        has_old_format_text=False,
    )
    return MlBackResult(
        reading=reading,
        table=None,
        photo_type=kind,
        features=features,
        rotation=degrees,
        fields=fields,
        type_probabilities=probabilities,
        scores=scores,
    )
