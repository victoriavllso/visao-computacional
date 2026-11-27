"""Boxes of the back fields made automatically, to train the detector
without drawing them all: the photo's words, read by RapidOCR with a box per
word, are matched with the hand-labeled values.

A value's box is a word (or a token of a word: '4,4g(0,5g,3%)') whose
number is the labeled value, on the label's own line: to the right of the
nutrient's label word, within LINE_BAND line heights of the line through it
(the label's own direction, so tilted photos work). Of several, the first to
the right (RDC 429/2020 puts the 100 g/ml column first). The box is marked
ambiguous when another number sits before it on the line, closer to the
line, or when two labels of the nutrient each have a candidate: a person
checks those (labeling tool, /back-boxes).

The '100 g' header is the header token above the value column; the table is
the box around the labels, values and header, grown by the text lines that
overlap it; the "não contém quantidades significativas" sentence is its
line and the next ones below it.

Pure logic on plain data, so it is tested without OCR (tests/test_back_ml.py).
"""

import math
from dataclasses import dataclass

from rules.anvisa import Nutrient
from vision.back.classify import NUTRITION_WORDS
from vision.back.parse import is_unit, split_glued
from vision.back_ml.fields import VALUE_CLASSES
from vision.common.nutrition import NOT_SIGNIFICANT, find_label, not_significant
from vision.common.text import TOKEN, Word, normalize, parse_number

# A value is on its label's line when its center is within this many line
# heights of the line through the label (curved packages sag).
LINE_BAND = 0.75
# Second try, wider: the bottom row's numbers often sit above its label on
# curved packages (1.3 line heights on dev). Boxes found only this way are
# marked ambiguous, for a person to check.
WIDE_BAND = 1.6
# How far right of its label a value can be, in line heights.
MAX_REACH = 40
HEADER_SOLID = {"100g", "1009"}
HEADER_LIQUID = {"100ml", "100mi", "100m1"}
# Lines added to the table around its core (labels, values, headers), in
# line heights: the title and portion lines above, the footnote below, the
# portion and %VD columns sideways. One step, not repeated: text printed
# next to the table (ingredients, recipes) is often a line away.
TABLE_ABOVE = 3.5
TABLE_BELOW = 2.0
TABLE_SIDEWAYS = 4.0
# Lines below the sentence's first that still belong to it.
SENTENCE_LINES = 3


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


@dataclass
class Token:
    text: str
    quad: tuple  # four corners, clockwise from the top left
    line: int  # index of its text line

    @property
    def center(self):
        return (sum(p[0] for p in self.quad) / 4, sum(p[1] for p in self.quad) / 4)

    @property
    def height(self):
        (x0, y0), _, _, (x3, y3) = self.quad
        return max(math.hypot(x3 - x0, y3 - y0), 1.0)

    @property
    def direction(self):
        (x0, y0), (x1, y1) = self.quad[0], self.quad[1]
        length = math.hypot(x1 - x0, y1 - y0)
        return ((x1 - x0) / length, (y1 - y0) / length) if length else (1.0, 0.0)

    @property
    def box(self):
        xs, ys = [p[0] for p in self.quad], [p[1] for p in self.quad]
        return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]

    def word(self):
        x, y, w, h = self.box
        return Word(self.text, int(x), int(y), max(1, int(w)), max(1, int(h)))


def split_quad(text, quad, line):
    """Tokens of a word (text.TOKEN, then a label with its value glued on),
    each on its share of the word's box by character count (RapidOCR gives
    word boxes, not character boxes)."""
    p0, p1, p2, p3 = quad
    n = max(len(text), 1)
    tokens = []
    for match in TOKEN.finditer(text):
        pieces = split_glued(Word(match.group(), 0, 0, len(match.group()), 1))
        offset = match.start()
        for piece in pieces:
            a, b = (offset + piece.x) / n, (offset + piece.x + piece.w) / n
            tokens.append(
                Token(
                    piece.text,
                    (
                        lerp(p0, p1, a),
                        lerp(p0, p1, b),
                        lerp(p3, p2, b),
                        lerp(p3, p2, a),
                    ),
                    line,
                )
            )
    return tokens or [Token(text, tuple(map(tuple, quad)), line)]


def tokens_of(lines):
    """`lines`: RapidOCR's output with word boxes, as plain lists:
    [[line_quad, text, score, [[word_text, word_score, word_quad], ...]], ...].
    Lines without word boxes are split over the line's box."""
    tokens = []
    for index, (quad, text, _, words) in enumerate(lines):
        if not words:
            words = [[text, None, quad]]
        for word_text, _, word_quad in words:
            tokens += split_quad(word_text, [tuple(p) for p in word_quad], index)
    return tokens


def frame(token, other):
    """(along, across) position of `other`'s center from `token`'s, along
    `token`'s text direction, in `token`'s line heights."""
    (cx, cy), (ox, oy) = token.center, other.center
    ux, uy = token.direction
    dx, dy = ox - cx, oy - cy
    return (dx * ux + dy * uy) / token.height, (-dx * uy + dy * ux) / token.height


def same_value(read, true):
    return read is not None and abs(read - true) <= 1e-6 * max(1.0, abs(true))


def by_line(tokens):
    lines = {}
    for token in tokens:
        lines.setdefault(token.line, []).append(token)
    return lines


def label_tokens(tokens, nutrient):
    """The nutrient's label word on each text line that has one (not in the
    "não contém" sentence, which names the nutrients)."""
    found = []
    for line in by_line(tokens).values():
        if NOT_SIGNIFICANT in normalize(" ".join(t.text for t in line)):
            continue
        index = find_label([t.word() for t in line], nutrient)
        if index is not None:
            found.append(line[index])
    return found


def numbers_right_of(label, tokens, band=LINE_BAND):
    """Number tokens right of the label on its line: (along, |across|,
    token, value), nearest first."""
    out = []
    for token in tokens:
        # A digit, not a letter read as one: 'o' (a Portuguese word) parses
        # as 0, and zeros are everywhere.
        if (
            token is label
            or is_unit(token.word())
            or not any(c.isdigit() for c in token.text)
        ):
            continue
        value = parse_number(token.text)
        if value is None:
            continue
        along, across = frame(label, token)
        if 0 < along <= MAX_REACH and abs(across) <= band:
            out.append((along, abs(across), token, value))
    return sorted(out, key=lambda c: c[0])


def match_value(tokens, nutrient, value):
    """(token, ambiguous) of the labeled value's cell; (None, False) when no
    label has the value on its line."""
    token, doubtful = match_in_band(tokens, nutrient, value, LINE_BAND)
    if token is None:
        token, _ = match_in_band(tokens, nutrient, value, WIDE_BAND)
        doubtful = token is not None
    return token, doubtful


def match_in_band(tokens, nutrient, value, band):
    options = []
    for label in label_tokens(tokens, nutrient):
        numbers = numbers_right_of(label, tokens, band)
        for position, (along, across, token, read) in enumerate(numbers):
            if not same_value(read, value):
                continue
            # Another number before it on the line, closer to the line:
            # maybe the true first column, misread or mislabeled.
            doubtful = any(c[1] < across for c in numbers[:position])
            options.append((across + 0.01 * along, token, doubtful))
            break
    if not options:
        return None, False
    options.sort(key=lambda o: o[0])
    best = options[0]
    rivals = [o for o in options[1:] if o[1] is not best[1]]
    return best[1], best[2] or bool(rivals)


def header_tokens(tokens):
    """'100 g' / '100 ml' headers as (box, basis value), one token or two."""
    headers = []
    for line in by_line(tokens).values():
        texts = [normalize(t.text) for t in line]
        for i, text in enumerate(texts):
            following = texts[i + 1] if i + 1 < len(texts) else ""
            if text in HEADER_LIQUID or (text == "100" and following in ("ml", "mi")):
                basis = "100ml"
            elif text in HEADER_SOLID or (text == "100" and following in ("g", "9")):
                basis = "100g"
            else:
                continue
            parts = line[i : i + 1] if text != "100" else line[i : i + 2]
            headers.append((union([p.box for p in parts]), basis))
    return headers


def union(boxes):
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def column_headers(headers, value_boxes, basis):
    """The header above each value's column (side-by-side tables have one
    per half), of the labeled basis when there is one."""
    found = []
    for value in value_boxes:
        header = column_header(headers, value, basis)
        if header is not None and header not in found:
            found.append(header)
    return found


def column_header(headers, value, basis):
    """The header above the value (nearest in x; of the labeled basis
    first: the class doesn't tell the basis, but a header of the other one
    may be a misreading of another column's)."""
    column_x, top = value[0] + value[2] / 2, value[1]
    above = [
        (box, b)
        for box, b in headers
        if box[1] + box[3] <= top + 0.5 * box[3]
        and abs(box[0] + box[2] / 2 - column_x) <= 1.5 * max(box[2], 1)
    ]
    if not above:
        return None
    return min(
        above,
        key=lambda h: (
            basis is not None and h[1] != basis,
            abs(h[0][0] + h[0][2] / 2 - column_x),
        ),
    )[0]


def overlaps(a, b):
    return (
        a[0] < b[0] + b[2]
        and b[0] < a[0] + a[2]
        and a[1] < b[1] + b[3]
        and b[1] < a[1] + a[3]
    )


def grow(box, margin):
    return [box[0] - margin, box[1] - margin, box[2] + 2 * margin, box[3] + 2 * margin]


def table_box(core, line_boxes, line_height):
    """The core's box with the lines whose center falls in it, grown by
    TABLE_ABOVE / TABLE_BELOW / TABLE_SIDEWAYS line heights."""
    x0, y0, w, h = union(core)
    reach = [
        x0 - TABLE_SIDEWAYS * line_height,
        y0 - TABLE_ABOVE * line_height,
        x0 + w + TABLE_SIDEWAYS * line_height,
        y0 + h + TABLE_BELOW * line_height,
    ]
    inside = [
        b
        for b in line_boxes
        if reach[0] <= b[0] + b[2] / 2 <= reach[2]
        and reach[1] <= b[1] + b[3] / 2 <= reach[3]
    ]
    return union([*core, *inside])


def sentence_box(lines, tokens):
    """The "não contém quantidades significativas" sentence: its first line
    and up to SENTENCE_LINES - 1 lines right below it."""
    line_boxes = {i: union([t.box for t in ts]) for i, ts in by_line(tokens).items()}
    for index, (_, text, _, _) in enumerate(lines):
        if NOT_SIGNIFICANT not in normalize(text) or index not in line_boxes:
            continue
        first = line_boxes[index]
        boxes, bottom = [first], first[1] + first[3]
        below = sorted(
            (b for i, b in line_boxes.items() if i != index and b[1] >= first[1]),
            key=lambda b: b[1],
        )
        for b in below:
            if len(boxes) >= SENTENCE_LINES:
                break
            if (
                b[1] - bottom <= first[3]
                and b[0] < first[0] + first[2]
                and first[0] < b[0] + b[2]
            ):
                boxes.append(b)
                bottom = b[1] + b[3]
        return union(boxes)
    return None


def sentence_nutrients(lines):
    rows = [[Word(text, 0, 0, 1, 1)] for _, text, _, _ in lines]
    return not_significant(rows)


def auto_boxes(lines, label):
    """Boxes for one photo's OCR `lines` (see tokens_of) and its back hand
    label: {"boxes", "complete", "missing", "ambiguous", "found"}."""
    tokens = tokens_of(lines)
    boxes, missing, ambiguous, values = [], [], [], []
    listed = sentence_nutrients(lines)
    for nutrient in Nutrient:
        value = label.get(nutrient.value)
        if value is None:
            continue
        token, doubtful = match_value(tokens, nutrient, float(value))
        if token is not None:
            boxes.append({"cls": VALUE_CLASSES[nutrient], "box": token.box})
            values.append(token.box)
            if doubtful:
                ambiguous.append(nutrient.value)
        elif not (value == 0 and nutrient in listed):
            missing.append(nutrient.value)

    found_headers = column_headers(header_tokens(tokens), values, label.get("basis"))
    for header in found_headers:
        boxes.append({"cls": "basis_header", "box": header})
    if (
        not found_headers
        and values
        and label.get("basis")
        and label.get("status") != "linear"
    ):
        missing.append("basis_header")

    # Boxed whatever it lists: an unboxed sentence would teach "no sentence".
    sentence = sentence_box(lines, tokens)
    if sentence is not None:
        boxes.append({"cls": "not_significant_sentence", "box": sentence})

    labels = [t.box for n in Nutrient for t in label_tokens(tokens, n)[:1]]
    core = values + found_headers + (labels if values else [])
    if core:
        line_boxes = [union([t.box for t in ts]) for ts in by_line(tokens).values()]
        heights = sorted(b[3] for b in line_boxes)
        table = table_box(core, line_boxes, heights[len(heights) // 2])
        if sentence is not None and overlaps(
            grow(table, heights[len(heights) // 2]), sentence
        ):
            table = union([table, sentence])
        boxes.insert(0, {"cls": "table", "box": table})

    for b in boxes:
        b["box"] = [int(round(v)) for v in b["box"]]
    return {
        "boxes": boxes,
        "complete": not missing,
        "missing": missing,
        "ambiguous": ambiguous,
        "found": len(values),
        "found_nonzero": sum(
            1 for n in Nutrient if label.get(n.value) and n.value not in missing
        ),
        "nutrition_lines": nutrition_lines(lines),
    }


def nutrition_lines(lines):
    """Text lines with a nutrition word: many when the photo is read upright,
    few when it is read on its side (a cue to choose the turn)."""
    return sum(
        1
        for _, text, _, _ in lines
        if any(w in normalize(text) for w in NUTRITION_WORDS)
    )


def no_boxes():
    """Photos without a new-format table (old format, no table): negatives,
    every field absent."""
    return {
        "boxes": [],
        "complete": True,
        "missing": [],
        "ambiguous": [],
        "found": 0,
        "found_nonzero": 0,
        "nutrition_lines": 0,
    }
