"""What the back pipelines (classical, vision/back; learned, vision/back_ml)
and the front pipeline share, so that each pipeline depends on this package
and never on another pipeline. Only vision/back_ml/hybrid.py combines two.

    ocr.py        RapidOCR: engines, text lines, words
    text.py       OCR words and text: Word, normalize, numbers, tokens
    nutrition.py  nutrition-table text rules: labels, limits, "não contém"
    result.py     what a back pipeline returns: BackResult, PhotoType, ...
    image.py      rotation
    cache.py      OCR results stored per product
"""
