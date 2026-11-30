"""What a back pipeline returns, the same for the classical and the
learned one (and their hybrid), so that the evaluation and the app
read either.
"""

from dataclasses import dataclass, field
from enum import Enum

from rules.anvisa import NutritionFacts


@dataclass
class Reading:
    facts: NutritionFacts
    # Row text and value read per nutrient, for debugging.
    matches: dict = field(default_factory=dict)
    # Nutrients whose label was found, with or without a value.
    labels: set = field(default_factory=set)
    # Where each found label's values start: (x, row center y, text height).
    value_spans: dict = field(default_factory=dict)
    headers: list = field(default_factory=list)
    # Which rule gave each value: "column" ('100 g' column on its row),
    # "first_right", "column_rows" (column, nearby rows), "near",
    # "not_significant", "refine"; after combining engines, prefixed with
    # the engine ("rapidocr:column").
    sources: dict = field(default_factory=dict)
    # Amounts of the rows that bound the nutrients' (TOTALS), when read.
    totals: dict = field(default_factory=dict)


class PhotoType(Enum):
    TABLE = "table"
    LINEAR = "linear"
    OLD_FORMAT = "old_format"
    NO_TABLE = "no_table"
    # Nutrition text without format evidence; resolved with more OCR text.
    UNCERTAIN = "uncertain"

    @property
    def readable(self):
        return self in (PhotoType.TABLE, PhotoType.LINEAR)


# Nutrition words needed for a '100 g' header to count.
MIN_HEADER_CONTEXT = 1


@dataclass(frozen=True)
class Features:
    ruled_rows: int
    nutrition_words: int
    has_100_header: bool
    has_added_sugars: bool
    has_per_100_text: bool
    has_explicit_linear: bool
    has_new_format_text: bool
    has_old_format_text: bool

    @property
    def new_format_evidence(self):
        # A lone '100 g' is often the net weight printed on the package.
        header = self.has_100_header and self.nutrition_words >= MIN_HEADER_CONTEXT
        return (
            header
            or self.has_added_sugars
            or self.has_per_100_text
            or self.has_new_format_text
        )


@dataclass
class BackResult:
    reading: Reading
    # The located table (classical pipeline: vision.back.locate.Table), or None.
    table: object | None
    photo_type: PhotoType
    features: Features
    # Clockwise degrees the photo was turned before reading it.
    rotation: int = 0
    # Lines read by the learned OCR, when it ran (orientation cue).
    lines: list = field(default_factory=list, repr=False)

    @property
    def readable(self):
        """Only readings of new-format tables or linear text can be checked
        against RDC 429/2020."""
        return self.photo_type.readable
