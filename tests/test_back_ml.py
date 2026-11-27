"""The learned back pipeline's logic without models: automatic boxes, the
reading rules, the hybrid rules, the detector's decoding and the training
dataset helpers."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from rules.anvisa import Nutrient
from training import autobox
from vision.back_ml import hybrid
from vision.back_ml.fields import training_boxes, valid_box_entry
from vision.back_ml.models import Field
from vision.back_ml.pipeline import first_number, label_agrees, photo_type
from vision.common.result import PhotoType
from vision.common.detector import Detector

sys.path.append(str(Path(__file__).parent.parent / "src" / "training"))


def quad(x, y, w, h, angle=0.0):
    """Four corners of a box turned by `angle` degrees around (x, y)."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    points = [(0, 0), (w, 0), (w, h), (0, h)]
    return [[x + px * c - py * s, y + px * s + py * c] for px, py in points]


def line(text, x, y, w, h, angle=0.0):
    """A RapidOCR line with one word box per space-separated word."""
    words, cursor = [], 0
    per_char = w / len(text)
    for word in text.split(" "):
        words.append(
            [word, 0.99, quad(x + cursor * per_char, y, len(word) * per_char, h)]
        )
        cursor += len(word) + 1
    return [quad(x, y, w, h, angle), text, 0.99, words]


# A table: label column on the left, '100 g' column at x≈300, portion at 400.
TABLE = [
    line("100 g", 290, 0, 60, 20),
    line("30 g", 390, 0, 50, 20),
    line("Açúcares totais (g)", 10, 40, 200, 20),
    line("12", 300, 40, 25, 20),
    line("3,6", 400, 40, 30, 20),
    line("Açúcares adicionados (g)", 10, 70, 240, 20),
    line("10", 300, 70, 25, 20),
    line("3", 400, 70, 12, 20),
    line("Gorduras saturadas (g)", 10, 100, 220, 20),
    line("2,4", 300, 100, 30, 20),
    line("0,7", 400, 100, 30, 20),
    line("Sódio (mg)", 10, 130, 100, 20),
    line("273", 300, 130, 35, 20),
    line("82", 400, 130, 25, 20),
]
LABEL = {
    "added_sugars": 10,
    "saturated_fat": 2.4,
    "sodium": 273,
    "basis": "100g",
    "status": "ok",
}


def boxes_of(entry, cls):
    return [b["box"] for b in entry["boxes"] if b["cls"] == cls]


def test_auto_boxes_place_each_value_in_the_first_column():
    entry = autobox.auto_boxes(TABLE, LABEL)

    assert entry["complete"] and not entry["ambiguous"]
    for cls in ("added_sugars_value", "saturated_fat_value", "sodium_value"):
        (box,) = boxes_of(entry, cls)
        assert 295 <= box[0] <= 305  # the 100 g column, not the portion's
    (header,) = boxes_of(entry, "basis_header")
    assert header[0] == 290
    (table,) = boxes_of(entry, "table")
    assert table[0] <= 10 and table[0] + table[2] >= 425


def test_auto_boxes_report_values_not_found():
    entry = autobox.auto_boxes(TABLE, {**LABEL, "sodium": 999})

    assert not entry["complete"]
    assert entry["missing"] == ["sodium"]


def test_auto_boxes_follow_a_tilted_line():
    # The value is 30 px lower than the label's top, at 6 degrees: on the
    # label's own line, not the next row's.
    angle = 6.0
    drop = math.tan(math.radians(angle)) * 290
    lines = [
        line("Sódio (mg)", 10, 100, 100, 20, angle),
        line("273", 300, 100 + drop, 35, 20, angle),
        line("0", 300, 100 + drop + 30, 15, 20, angle),
    ]
    entry = autobox.auto_boxes(lines, {"sodium": 273, "basis": None, "status": "ok"})

    assert entry["complete"]
    assert len(boxes_of(entry, "sodium_value")) == 1


def test_auto_boxes_mark_a_shifted_row_ambiguous():
    # The bottom row's number sits above its label (curved package).
    lines = [
        line("Fibras alimentares (g)", 10, 100, 200, 20),
        line("0", 300, 100, 15, 20),
        line("Sódio (mg)", 10, 160, 100, 20),
        line("336", 300, 133, 35, 20),
    ]
    entry = autobox.auto_boxes(lines, {"sodium": 336, "basis": None, "status": "ok"})

    assert entry["ambiguous"] == ["sodium"]
    assert len(boxes_of(entry, "sodium_value")) == 1


def test_auto_boxes_zero_from_the_sentence():
    lines = [
        line("Gorduras saturadas (g)", 10, 100, 220, 20),
        line("2,4", 300, 100, 30, 20),
        line("Não contém quantidades significativas de", 10, 140, 400, 20),
        line("açúcares adicionados e sódio.", 10, 162, 300, 20),
    ]
    label = {
        "added_sugars": 0,
        "saturated_fat": 2.4,
        "sodium": 0,
        "basis": None,
        "status": "ok",
    }
    entry = autobox.auto_boxes(lines, label)

    assert entry["complete"]
    (sentence,) = boxes_of(entry, "not_significant_sentence")
    assert sentence[1] == 140 and sentence[1] + sentence[3] >= 180


def test_glued_value_gets_its_own_token():
    tokens = autobox.tokens_of([line("Sódio14mg", 0, 0, 90, 20)])

    assert [t.text for t in tokens] == ["Sódio", "14mg"]
    assert tokens[1].box[0] == pytest.approx(50)


def test_side_by_side_tables_get_a_header_per_half():
    lines = [
        line("100 g", 290, 0, 60, 20),
        line("100 g", 790, 0, 60, 20),
        line("Açúcares adicionados (g)", 10, 40, 240, 20),
        line("10", 300, 40, 25, 20),
        line("Sódio (mg)", 510, 40, 100, 20),
        line("273", 800, 40, 35, 20),
    ]
    label = {"added_sugars": 10, "sodium": 273, "basis": "100g", "status": "ok"}
    entry = autobox.auto_boxes(lines, label)

    assert sorted(b[0] for b in boxes_of(entry, "basis_header")) == [290, 790]


def test_first_number_skips_the_portion_in_parentheses():
    assert first_number("4,4 g") == 4.4
    assert first_number("(0,5 g, 3%) 2") == 2
    assert first_number("1.239mg") == 1239
    assert first_number("Og") == 0
    assert first_number("—") is None


def test_label_check_takes_the_label_nearest_the_cell():
    assert label_agrees("Gorduras saturadas (g)", Nutrient.SATURATED_FAT) is True
    assert label_agrees("Gorduras trans (g)", Nutrient.SATURATED_FAT) is False
    assert label_agrees("Açúcares totais (g)", Nutrient.ADDED_SUGARS) is False
    # Linear text: the last label before the value decides.
    text = "Gorduras saturadas 4,4 g (0,5 g, 3%) Sódio"
    assert label_agrees(text, Nutrient.SODIUM) is True
    assert label_agrees(text, Nutrient.SATURATED_FAT) is False
    assert label_agrees("", Nutrient.SODIUM) is None


def test_photo_type_rules():
    cell = Field("sodium_value", 0, 0, 10, 10, 0.9)
    assert photo_type({}, [cell]) is PhotoType.TABLE
    assert photo_type({}, []) is PhotoType.NO_TABLE
    assert (
        photo_type({"old_format": 0.8, "readable": 0.2}, [cell]) is PhotoType.OLD_FORMAT
    )
    # "No table" doesn't overrule cells that were found.
    assert photo_type({"no_table": 0.9}, [cell]) is PhotoType.TABLE
    assert photo_type({"no_table": 0.9}, []) is PhotoType.NO_TABLE


def test_hybrid_values():
    sodium = Nutrient.SODIUM
    assert hybrid.combine_value(sodium, 273, 275, 0.9) == (273, "both")
    assert hybrid.combine_value(sodium, None, 275, 0.9) == (275, "ml")
    assert hybrid.combine_value(sodium, 273, None, 0.9) == (273, "classical")
    assert hybrid.combine_value(sodium, 0, 736, 0.9, "unknown") == (None, "disagree")
    assert hybrid.combine_value(sodium, 0, 736, 0.9, "confident")[0] == 736
    assert hybrid.combine_value(sodium, 0, 736, 0.5, "confident")[0] == 0
    assert hybrid.combine_value(sodium, None, None, 0.0) == (None, None)


def test_hybrid_photo_type():
    table, old, none = PhotoType.TABLE, PhotoType.OLD_FORMAT, PhotoType.NO_TABLE
    assert hybrid.combine_type(table, old, "either_old") is old
    assert hybrid.combine_type(none, table, "either_old") is table
    assert hybrid.combine_type(none, none, "either_old") is none
    assert hybrid.combine_type(table, old, "classical") is table


def test_detector_decodes_classes_of_a_classic_head():
    # (4 + 3 classes, 3 anchors): cx, cy, w, h, then the class scores.
    output = np.array(
        [
            [100, 300, 100],
            [100, 300, 102],
            [40, 40, 40],
            [20, 20, 20],
            [0.9, 0.0, 0.0],
            [0.0, 0.0, 0.8],
            [0.0, 0.6, 0.0],
        ],
        dtype=np.float32,
    )
    boxes = Detector.decode(output, 1.0, 0, 0, (640, 640), 0.5)

    # Same place, different classes: both kept (NMS per class).
    assert sorted((b.cls, b.x) for b in boxes) == [(0, 80), (1, 80), (2, 280)]


def test_box_entries():
    entry = {
        "code": "789",
        "status": "ok",
        "rotation": 90,
        "width": 100,
        "height": 200,
        "boxes": [{"cls": "sodium_value", "box": [1, 2, 3, 4]}],
    }
    assert valid_box_entry(entry)
    assert not valid_box_entry({**entry, "rotation": 45})
    assert not valid_box_entry({**entry, "rotation": False})
    assert not valid_box_entry({**entry, "width": True})
    assert not valid_box_entry({**entry, "boxes": [{"cls": "x", "box": [1, 2, 3, 4]}]})
    assert not valid_box_entry(
        {**entry, "boxes": [{"cls": "table", "box": [1, 2, 0, 4]}]}
    )


def test_training_boxes_prefer_checked_entries():
    auto = {
        "1": {"complete": True, "boxes": ["auto"]},
        "2": {"complete": False, "boxes": ["auto"]},
        "3": {"complete": True, "boxes": ["auto"]},
    }
    checked = {"2": {"status": "ok", "boxes": ["hand"]}, "3": {"status": "skip"}}

    usable = training_boxes(auto, checked)

    assert usable == {"1": auto["1"], "2": checked["2"]}


def test_training_crops_keep_the_boxes_inside():
    from back_detector import crop_boxes, yolo_lines

    boxes = [
        {"cls": "table", "box": [10, 10, 100, 100]},
        {"cls": "sodium_value", "box": [50, 50, 10, 10]},
        {"cls": "basis_header", "box": [200, 200, 10, 10]},  # outside
    ]
    inner = crop_boxes(boxes, 5, 5, 115, 115)

    assert [b["cls"] for b in inner] == ["table", "sodium_value"]
    assert inner[1]["box"] == [45, 45, 10, 10]
    assert yolo_lines(inner[1:], 110, 110) == ["4 0.454545 0.454545 0.090909 0.090909"]
