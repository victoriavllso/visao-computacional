"""The learned back pipeline ("back-ml"), a second way to read the nutrition
table next to the classical one (vision/back). See ML_PIPELINE_PLAN.md.

    photo ─► photo-type classifier (YOLO-cls) ─► old format / no table: abstain
          ─► field detector (YOLO): the table, its '100 g' header and the
             cell of each value, on the photo and again on the table crop
          ─► RapidOCR recognition of each cell ─► number
          ─► the row's own label checked ─► BackResult

Trained on the dev hand labels only (src/training/back_*.py, pixi
environment `detector`); runs on ONNX Runtime, like the front detector.
"""
