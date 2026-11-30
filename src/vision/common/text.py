"""OCR words and text: positions, normalization, numbers and tokens.

Independent of the OCR engine and of any pipeline.
"""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher


@dataclass(frozen=True)
class Word:
    text: str
    x: int
    y: int
    w: int
    h: int
    conf: float = 100.0

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def right(self):
        return self.x + self.w


# Letters OCR confuses with digits inside numbers.
DIGIT_FIXES = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"})
# Punctuation OCR attaches to numbers: quotes, bars, stars from dirt or lines.
NUMBER_JUNK = "()[]{}|:;*.,'\"“”‘’`´~^_-–—!¡"
NUMBER = re.compile(r"^[<≤]?(\d+(?:[.,]\d+)?)(mg|g|ml)?$")
# Brazilian tables write decimals with a comma and may group thousands with
# a dot: "1.180 mg" is 1180 (dev: two sodium values read as 1.18 and 1.047).
THOUSANDS = re.compile(r"^[1-9]\d{0,2}\.\d{3}$")
# An integer is never printed with a leading zero: '06' is '0,6' with the
# comma lost (RapidOCR drops small commas; dev: 0,6 g of saturated fat read
# as 6).
LEADING_ZERO = re.compile(r"^0\d+$")


def normalize(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", text)


def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


def parse_number(text):
    """'8,7' → 8.7, '367mg' → 367, 'O' → 0; None if not a number."""
    text = text.replace(" ", "").strip(NUMBER_JUNK)
    if not text:
        return None

    match = NUMBER.match(text) or NUMBER.match(text.translate(DIGIT_FIXES))
    if not match:
        return None
    number = match.group(1)
    if THOUSANDS.match(number):
        number = number.replace(".", "")
    elif LEADING_ZERO.match(number):
        number = "0." + number[1:]
    return float(number.replace(",", "."))


# Tokens of an OCR text line: a parenthesized group, a run of letters, a
# number with what is glued after it, or other punctuation. Linear text is
# often read without spaces: 'saturadas4,4g(0,5g,3%)·Sódio 99mg' →
# 'saturadas', '4,4g', '(0,5g,3%)', 'Sódio', '99mg'.
TOKEN = re.compile(
    r"\([^\s()\[\]·•]*\)?"  # '(0,5g,3%)', '(mg)', '(odio' (accent read as '(')
    r"|\[[^\s()\[\]·•]*\]?"
    r"|\d[\d.,]*(?:mg|ml|kcal|kj|g|%)?"  # a number and its unit, not the next word
    r"|[^\W\d_]+"  # letters
    r"|[^\s\w(\[·•]+",  # other punctuation
    re.IGNORECASE,
)
