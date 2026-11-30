"""Nutrition-table text rules both back pipelines read values with: the
nutrients' labels, the physical limits of a value, and the "não contém
quantidades significativas" sentence.

Relies on the RDC 429/2020 wording. Changing these rules changes both
pipelines.
"""

import re

from rules.anvisa import Nutrient
from vision.common.text import normalize, similarity

# Distinctive words of each label (full and abbreviated: 'Aç. adic.',
# 'Gord. sat.'), and words that look similar but belong to other rows.
LABELS = {
    Nutrient.ADDED_SUGARS: (("adicionados", "adic"), ()),
    # 'Saturated': English tables printed next to the Brazilian one are per
    # serving (dev: 'Saturated fat' matched at 0.78, its row's number taken).
    Nutrient.SATURATED_FAT: (
        ("saturadas",),
        ("insaturadas", "monoinsaturadas", "saturated"),
    ),
    # 'Sodium': imported products with an English table next to the Portuguese.
    Nutrient.SODIUM: (("sodio", "sodium"), ()),
}
MIN_SIMILARITY = 0.75
# A unit in parentheses at the end of a label word: 'Sódio(mg)', '(g)' read
# as '(9)'. Only these are cut: RapidOCR reads the accent of 'Só' as a
# parenthesis ('S(odio', '(odi (mg)'), and cutting from any '(' left 's'
# (dev: 17 sodium rows lost, their values on the same row).
UNIT_SUFFIX = re.compile(
    r"\(\s*(?:m?g|ml|mi|kcal|kj|ng|mq|µg|mcg|9|6|o|a)?\s*\)?\s*$", re.IGNORECASE
)


# Physical limits per 100 g/ml: no nutrient weighs more than the food, and
# pure salt has ~39,000 mg of sodium per 100 g. A larger reading is an OCR
# error (digits merged, the %VD column), not a value: on dev, 6 of the 21
# products wrongly called non-compliant came from readings like 477 g of
# saturated fat or 411,415 mg of sodium.
MAX_PER_100 = {
    Nutrient.ADDED_SUGARS: 100.0,
    Nutrient.SATURATED_FAT: 100.0,
    Nutrient.SODIUM: 40000.0,
}


def plausible(nutrient, value):
    return 0 <= value <= MAX_PER_100[nutrient]


def find_label(row, nutrient):
    """Index of the label's distinctive word in the row, or None."""
    keys, excluded = LABELS[nutrient]

    for i, word in enumerate(row):
        # Drop a unit glued to the label, e.g. 'Sódio(mg)'.
        token = normalize(UNIT_SUFFIX.sub("", word.text))
        if len(token) < 3:
            continue
        # Learned OCR returns whole phrases without spaces:
        # 'Acucaresadicionados', 'Gordurassaturadas'.
        if any(e in token for e in excluded):
            continue
        if any(len(key) >= 5 and key in token for key in keys):
            return i
        # Abbreviations ('adic') only as a prefix: fuzzy, they match short
        # ingredient words ('dico', dev: total sugars read as added).
        if any(len(key) < 5 and token.startswith(key) for key in keys):
            return i
        score = max(similarity(token, key) for key in keys if len(key) >= 5)
        if any(similarity(token, e) > score for e in excluded):
            continue
        if score >= MIN_SIMILARITY:
            return i

    return None


# RDC 429/2020 allows leaving out nutrients in non-significant amounts and
# declaring them in a sentence: "Não contém quantidades significativas de
# açúcares adicionados, gorduras saturadas e sódio". Those amounts count as
# zero. Normalized text (no spaces or accents), as OCR often drops spaces.
# 'signific', not 'significativ': the word is often cut ('signific
# adicionados', dev: 1 product). 250 characters of list: the full list of a
# simplified table ('... carboidratos, açúcares totais, açúcares adicionados,
# proteínas, gorduras totais, gorduras saturadas, gorduras trans, fibras
# alimentares e sódio') is ~140 without spaces, and two-column labels mix in
# other text (dev: 2 products lost sodium at 120); it still ends at
# '*Percentual'.
NOT_SIGNIFICANT = "signific"
NOT_SIGNIFICANT_SPAN = 250  # characters of the nutrient list after it
NOT_SIGNIFICANT_KEYS = {
    # 'açúcares' alone covers total and added sugars.
    Nutrient.ADDED_SUGARS: ("adicionad", "acucar"),
    # Saturated fat is part of total fat.
    Nutrient.SATURATED_FAT: ("saturad", "gordurastotais"),
    Nutrient.SODIUM: ("sodio",),
}


def row_text(row):
    return normalize(" ".join(word.text for word in row))


def not_significant(rows):
    """Nutrients declared as 'não contém quantidades significativas'."""
    text = "".join(row_text(row) for row in rows)
    found = set()
    start = text.find(NOT_SIGNIFICANT)
    while start >= 0:
        listed = text[start : start + NOT_SIGNIFICANT_SPAN]
        # The list ends at the next sentence, e.g. '*Percentual de valores'.
        listed = listed.split("percentual")[0]
        for nutrient, keys in NOT_SIGNIFICANT_KEYS.items():
            if any(key in listed for key in keys):
                found.add(nutrient)
        start = text.find(NOT_SIGNIFICANT, start + 1)
    return found
