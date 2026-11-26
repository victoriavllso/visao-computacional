"""Both back pipelines on one photo, and one answer from the two.

Two readings of the same value that agree are much more often right than
either alone (the OCR engines did: 71-85% when Tesseract and RapidOCR
agreed), and where they disagree one of them is wrong: abstaining there
trades an inconclusive answer for a false accusation.

Rules, per nutrient (VALUE_RULE when they disagree, chosen on dev
cross-validation):

    both read the same value (within TOLERANCE)   → that value
    only one read it                               → its value
    they disagree   "unknown"    → no value (inconclusive)
                    "classical"  → the classical pipeline's
                    "ml"         → the learned pipeline's
                    "confident"  → the learned one's when its cell scored
                                   ≥ CONFIDENT, else the classical one's

Photo type (TYPE_RULE): "either_old" abstains (old format) when either
says old format, and reads when either reads; "classical" / "ml" take one
pipeline's.
"""

from dataclasses import replace

from rules.anvisa import Nutrient, NutritionFacts
from vision.back.classify import PhotoType
from vision.back.parse import Reading

VALUE_RULE = "unknown"
TYPE_RULE = "either_old"
CONFIDENT = 0.7
# Same tolerance as the evaluation (evaluation/back.py): 5% or this amount.
TOLERANCE = {
    Nutrient.ADDED_SUGARS: 0.1,
    Nutrient.SATURATED_FAT: 0.1,
    Nutrient.SODIUM: 5.0,
}


def agree(a, b, nutrient):
    return abs(a - b) <= max(0.05 * max(abs(a), abs(b)), TOLERANCE[nutrient])


def combine_type(classical, ml, rule=TYPE_RULE):
    if rule == "classical":
        return classical
    if rule == "ml":
        return ml
    if PhotoType.OLD_FORMAT in (classical, ml):
        return PhotoType.OLD_FORMAT
    if classical.readable:
        return classical
    if ml.readable:
        return ml
    return classical


def combine_value(nutrient, classical, ml, ml_score, rule=VALUE_RULE):
    """(value, source)."""
    if classical is None and ml is None:
        return None, None
    if ml is None:
        return classical, "classical"
    if classical is None:
        return ml, "ml"
    if agree(classical, ml, nutrient):
        return classical, "both"
    if rule == "classical":
        return classical, "classical:disagree"
    if rule == "ml":
        return ml, "ml:disagree"
    if rule == "confident":
        if ml_score >= CONFIDENT:
            return ml, "ml:disagree"
        return classical, "classical:disagree"
    return None, "disagree"


def combine(classical, ml, value_rule=VALUE_RULE, type_rule=TYPE_RULE):
    """One BackResult from the classical and the learned pipeline's."""
    kind = combine_type(classical.photo_type, ml.photo_type, type_rule)
    if not kind.readable:
        return replace(classical, photo_type=kind)

    read_c = (
        classical.reading.facts
        if classical.readable
        else NutritionFacts(None, None, None, None)
    )
    read_m = ml.reading.facts if ml.readable else NutritionFacts(None, None, None, None)
    values, sources = {}, {}
    for nutrient in Nutrient:
        value, source = combine_value(
            nutrient,
            read_c.amount(nutrient),
            read_m.amount(nutrient),
            ml.scores.get(nutrient, 0.0),
            value_rule,
        )
        values[nutrient] = value
        if source:
            sources[nutrient] = source
    facts = NutritionFacts(
        basis=read_c.basis or read_m.basis,
        added_sugars_g=values[Nutrient.ADDED_SUGARS],
        saturated_fat_g=values[Nutrient.SATURATED_FAT],
        sodium_mg=values[Nutrient.SODIUM],
    )
    reading = Reading(
        facts=facts,
        labels=classical.reading.labels | ml.reading.labels,
        sources=sources,
    )
    return replace(classical, reading=reading, photo_type=kind)
