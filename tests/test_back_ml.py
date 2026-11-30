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
from vision.common.detector import Detector
from vision.common.result import PhotoType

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


def test_auto_boxes_unlabeled_value_of_a_partial_photo_is_unboxed():
    # Fully readable: an empty value is a row that isn't printed.
    entry = autobox.auto_boxes(TABLE, {**LABEL, "added_sugars": None})
    assert entry["complete"] and not boxes_of(entry, "added_sugars_value")
    # Partly readable: the cell may be there, unread.
    partial = {**LABEL, "added_sugars": None, "status": "partial"}
    entry = autobox.auto_boxes(TABLE, partial)
    assert not entry["complete"]
    assert entry["unboxed"] == ["added_sugars"] and entry["missing"] == []


def test_auto_boxes_a_table_nothing_anchors_is_unboxed():
    # Every value zero by the sentence, or empty: no box to grow the table from.
    empty = {**LABEL, "added_sugars": None, "saturated_fat": None, "sodium": None}
    entry = autobox.auto_boxes(TABLE, {**empty, "basis": None})
    assert not entry["complete"] and entry["unboxed"] == ["table"]
    assert entry["missing"] == []  # nothing for the OCR matching to retry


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


@pytest.mark.parametrize(
    "text, value",
    [
        # Letters read for digits, inside a number.
        ("O,5 g", 0.5),
        ("o,8", 0.8),
        ("1O mg", 10),
        ("2O0 mg", 200),
        ("l5 g", 15),
        ("I,2g", 1.2),
        ("0, 5 g", 0.5),
        # A lone 'O' is 0 only before its unit.
        ("O mg", 0),
        ("O", None),
        # Letters alone are not numbers.
        ("lo", None),
        ("ll mg", None),
        ("Sódio", None),
        # Unchanged.
        ("120 mg 6%", 120),
        ("<0,5 g", 0.5),
        ("100ml", 100),
    ],
)
def test_first_number_reads_letters_mistaken_for_digits(text, value):
    assert first_number(text) == value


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
        photo_type({"old_format": 0.95, "readable": 0.05}, [cell])
        is PhotoType.OLD_FORMAT
    )
    # Below OLD_FORMAT_MIN the found cells are read.
    assert photo_type({"old_format": 0.8, "readable": 0.2}, [cell]) is PhotoType.TABLE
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


def test_first_number_reads_a_doubled_decimal_separator():
    assert first_number("1,.8") == 1.8
    assert first_number("0.,29") == 0.29


def test_auto_boxes_skip_a_neighbouring_rows_zero():
    # Skewed table: the Lactose row's 0 is within the band of the added
    # sugars label, and comes first; it belongs to Lactose.
    lines = [
        line("Açúcares adicionados (g)", 10, 100, 240, 20),
        line("Lactose (g)", 10, 125, 110, 20),
        line("0", 290, 114, 12, 20),
        line("0", 300, 100, 12, 20),
    ]
    entry = autobox.auto_boxes(
        lines, {"added_sugars": 0, "basis": None, "status": "ok"}
    )

    (box,) = boxes_of(entry, "added_sugars_value")
    assert box[1] == 100


def test_auto_boxes_skip_the_portion_column():
    # The 100 ml cell is misread as a letter: the first 0 on the row is the
    # portion's, under the '20 g' header.
    lines = [
        line("100 ml", 290, 0, 60, 20),
        line("20 g", 390, 0, 50, 20),
        line("Gorduras saturadas (g)", 10, 40, 220, 20),
        line("u", 300, 40, 12, 20),
        line("0", 400, 40, 12, 20),
    ]
    entry = autobox.auto_boxes(
        lines, {"saturated_fat": 0, "basis": "100ml", "status": "ok"}
    )

    assert not boxes_of(entry, "saturated_fat_value")
    assert entry["missing"] == ["saturated_fat"]


def test_value_boxes_get_a_margin():
    entry = autobox.auto_boxes(TABLE, LABEL)

    (box,) = boxes_of(entry, "sodium_value")
    assert box[0] == pytest.approx(300 - autobox.VALUE_MARGIN * 20)
    assert box[2] == pytest.approx(35 + 2 * autobox.VALUE_MARGIN * 20)


def test_sentence_box_stops_at_its_period_before_the_footnote():
    lines = [
        line("Gorduras saturadas (g)", 10, 100, 220, 20),
        line("2,4", 300, 100, 30, 20),
        line("Não contém quantidades significativas de", 10, 140, 400, 20),
        line("açúcares adicionados e sódio.", 10, 162, 300, 20),
        line(
            "*Percentual de valores diários fornecidos pela porção.", 10, 184, 500, 20
        ),
    ]
    label = {
        "added_sugars": 0,
        "saturated_fat": 2.4,
        "sodium": 0,
        "basis": None,
        "status": "ok",
    }
    entry = autobox.auto_boxes(lines, label)

    (sentence,) = boxes_of(entry, "not_significant_sentence")
    assert sentence[1] == 140 and sentence[1] + sentence[3] == 182


def test_sentence_box_starts_on_the_line_before_signific():
    lines = [
        line("Sódio (mg)", 10, 100, 100, 20),
        line("273", 300, 100, 35, 20),
        line("Não contém quantidades", 10, 140, 250, 20),
        line("significativas de açúcares adicionados.", 10, 162, 400, 20),
    ]
    entry = autobox.auto_boxes(
        lines, {"added_sugars": 0, "sodium": 273, "basis": None, "status": "ok"}
    )

    (sentence,) = boxes_of(entry, "not_significant_sentence")
    assert sentence[1] == 140 and sentence[1] + sentence[3] == 182


def test_training_boxes_leave_out_ambiguous_entries():
    auto = {
        "1": {"complete": True, "ambiguous": ["sodium"]},
        "2": {"complete": True, "ambiguous": []},
    }

    assert list(training_boxes(auto, {})) == ["2"]


def test_auto_boxes_skip_the_vd_column():
    # The 100 g sodium cell is hidden by glare; the 0 under '%VD*' is the %VD.
    lines = [
        line("100 g", 290, 0, 60, 20),
        line("%VD*", 490, 0, 50, 20),
        line("Sódio (mg)", 10, 40, 100, 20),
        line("0", 500, 40, 12, 20),
    ]
    entry = autobox.auto_boxes(lines, {"sodium": 0, "basis": "100g", "status": "ok"})

    assert not boxes_of(entry, "sodium_value")


# Linear text: 'Por 100 ml (200 ml, %VD*): ...', values after each name.
LINEAR = [
    line("Porção: 200 ml (1 copo)", 10, 0, 230, 20),
    line(
        "Por 100 ml (200 ml, %VD*): Valor energético 44 kcal (88 kcal, 4%)",
        10,
        30,
        640,
        20,
    ),
    line(
        "Açúcares adicionados 11 g (22 g, 44%) Gorduras saturadas 0 g (0 g, 0%)",
        10,
        60,
        720,
        20,
    ),
    line("Sódio 41 mg (82 mg, 4%)", 10, 90, 230, 20),
]
LINEAR_LABEL = {
    "added_sugars": 11,
    "saturated_fat": 0,
    "sodium": 41,
    "basis": "100ml",
    "status": "linear",
}


def test_linear_text_gets_the_header_after_por():
    entry = autobox.auto_boxes(LINEAR, LINEAR_LABEL)

    assert entry["complete"], entry
    (header,) = boxes_of(entry, "basis_header")
    assert header[1] == 30  # 'Por 100 ml', not 'Porção: 200 ml' nor '(200 ml'
    assert 40 <= header[0] <= 50


def test_linear_text_without_its_header_is_incomplete():
    lines = [LINEAR[0], *LINEAR[2:]]
    entry = autobox.auto_boxes(lines, LINEAR_LABEL)

    assert not entry["complete"] and entry["missing"] == ["basis_header"]


@pytest.mark.parametrize(
    "text, value",
    [
        ("0589m", 589),  # 'Sódio 589 mg' cut on the name's last letter
        ("041m", 41),
        ("016m", 16),
        ("0", 0),
        ("0,16", 0.16),
        ("0.5 mg", 0.5),
        ("105 mg", 105),
        ("1050", 1050),
    ],
)
def test_sodium_drops_the_names_last_letter_read_as_zero(text, value):
    assert first_number(text, Nutrient.SODIUM) == pytest.approx(value)


def test_other_nutrients_keep_a_lost_decimal_separator():
    assert first_number("016g", Nutrient.SATURATED_FAT) == pytest.approx(0.16)


def test_ensemble_keeps_the_best_box_of_each_overlap():
    from vision.back_ml.pipeline import merge

    fields = [
        Field("sodium_value", 100, 100, 50, 20, 0.6),
        Field("sodium_value", 102, 101, 50, 20, 0.9),
        Field("saturated_fat_value", 100, 100, 50, 20, 0.5),
        Field("sodium_value", 300, 100, 50, 20, 0.3),
    ]
    kept = merge(fields)
    assert sorted((f.cls, f.score) for f in kept) == [
        ("saturated_fat_value", 0.5),
        ("sodium_value", 0.3),
        ("sodium_value", 0.9),
    ]


def test_fill_takes_a_class_the_crop_lacks_from_the_full_photo(monkeypatch):
    from vision.back_ml import pipeline

    monkeypatch.setattr(pipeline, "FALLBACK_SCORE", None)
    table = Field("table", 0, 0, 500, 500, 0.9)
    full = [table, Field("sodium_value", 300, 400, 40, 20, 0.7)]
    crop = [table, Field("added_sugars_value", 300, 200, 40, 20, 0.8)]
    fields, extra = pipeline.fill_and_fallback(None, full, crop, None, None, 0)
    assert {f.cls for f in fields} == {"table", "added_sugars_value", "sodium_value"}
    assert extra == {"sodium_value"}


def test_fallback_takes_a_weak_cell_only_for_a_missing_class(monkeypatch):
    from vision.back_ml import pipeline

    monkeypatch.setattr(pipeline, "FALLBACK_PASSES", ())
    weak = [
        Field("added_sugars_value", 10, 10, 20, 10, 0.05),  # class already read
        Field("sodium_value", 10, 50, 20, 10, 0.04),
        Field("sodium_value", 10, 80, 20, 10, 0.02),
    ]
    monkeypatch.setattr(pipeline, "detect", lambda *a, **k: list(weak))
    strong = [
        Field("added_sugars_value", 10, 30, 20, 10, 0.9),
        Field("saturated_fat_value", 10, 40, 20, 10, 0.9),
    ]
    fields, extra = pipeline.fill_and_fallback(None, strong, strong, None, None, 0)
    assert extra == {"sodium_value"}
    assert [f.score for f in fields if f.cls == "sodium_value"] == [0.04]
    assert [f.score for f in fields if f.cls == "added_sugars_value"] == [0.9]


def test_tiles_cover_the_photo():
    from vision.back_ml.pipeline import tiles

    image = np.zeros((1000, 800, 3), np.uint8)
    regions = tiles(image)
    assert len(regions) == 4
    assert min(r[0] for r in regions) == 0 and max(r[2] for r in regions) == 800
    assert min(r[1] for r in regions) == 0 and max(r[3] for r in regions) == 1000
