# Back speed sweep, classical statistics and the learned pipelines (2026-11-28)

Dev split, run on the UFSC server without OCR cache unless noted. Back: 949 hand-labeled photos (`pixi run eval --split dev --hand-only`). End to end: 493 products with both photos labeled (`pixi run eval-e2e --split dev`). Learned models are scored out of fold (5 folds by barcode): every photo is read by a model that didn't train on it.

## Summary

- **The classical back is ~2× faster with no loss on the app's verdict.** The medium-model fallback took ~68% of the back's time for ~25 values. It's now off by default (commit `8855519`). Back all-three-right goes 76.9% → 75.8% (abstaining counted wrong); the app's verdict goes 80.3% → 80.5%, with the same false accusations (22) and violations caught (50/54). Median time per product goes 17.9 → 11.8 s.
- **Capping RapidOCR's detector size doesn't pay.** At 960 px and below it loses 1–4 points and turns right decisions into wrong ones (saturated fat), not just into unknowns.
- **The learned (ML) pipeline is behind the classical one:** 73.2% vs 80.5% same verdict. When it decides it's slightly more accurate (84.2% vs 82.4%), it makes half the false accusations (11 vs 22) and it's ~4× faster, but it answers "inconclusive" for 72 compliant products (classical: 20).
- **Its first score was 69.6%.** Two code fixes got it to 73.2% (commit `ac662ba`): a label check that threw away right values, and a parser gap.
- **A bigger detector doesn't help.** YOLO26s and YOLO26m score within ~1 point of YOLO26n and are 1.6–4× slower. Nano stays.
- **The ML back's remaining misses are mostly cells the detector never finds.** About half of those are on photos excluded from its training: their automatic boxes came out incomplete. Boxes for those 168 dev photos are the next lever.

## 1. Classical back: speed sweep

What was varied:

- **detN** (`--rapidocr-model small_detN`): RapidOCR's text detector runs on the image shrunk to N px on the long side; recognition still crops from the full image. By default the detector enlarges the short side to ≥ 736 px, and detection dominates RapidOCR's time.
- **fallback** (`--fallback-model`): the medium-model second pass on rows still unread.
- `ORIENT=False` turns off the orientation check (Tesseract OSD); `ORIENT_GATE` skips it when the upright reading is complete.
- `FULL_PHOTO_FALLBACK=False` turns off the whole-photo fallback.
- `ENGINE` = `rapidocr` or `tesseract` uses one OCR engine instead of both.

"Total photo time" adds up each photo's own reading time: the time one process would take, independent of the worker count. Wall time is the run with 16 workers (8 where marked). The server was shared (load 400–780 on 224 cores, with trainings running), so differences under ~10% are noise.

| Setting | All three right (abstain = wrong) | Of known | s/photo median | mean | max | Total photo time | Wall time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fallback on (old default) | **76.9%** | 92.4% | 11.9 | 26.8 | 449 | 7.06 h | 31.7 min |
| det1280 | 76.5% | 91.9% | 9.8 | 26.4 | 471 | 6.96 h | 31.0 min |
| det1280 + fallback 1280 | 76.4% | 91.8% | 10.3 | 24.0 | 502 | 6.32 h | 29.6 min |
| det960 + fallback 960 | 75.9% | 91.1% | 7.9 | 20.6 | 387 | 5.43 h | 24.7 min |
| det960 + fallback 960 + orientation gate | 75.9% | 91.1% | 6.6 | 21.1 | 441 | 5.57 h | 26.0 min |
| det800 | 75.9% | 91.1% | 8.3 | 26.2 | 518 | 6.90 h | 31.8 min |
| medium model as main OCR, det960, no fallback | 75.9% | 91.1% | 116.7 | 135.4 | 837 | 35.69 h | 140.6 min |
| **no fallback (new default)** | 75.8% | 91.0% | 11.2 | **12.8** | **59** | **3.37 h** | **13.3 min** |
| det960 | 75.7% | 90.9% | 8.5 | 27.4 | 514 | 7.21 h | 32.5 min |
| det960, no orientation check | 75.7% | 90.9% | 9.0 | 28.6 | 524 | 7.54 h | 60.5 min (8 workers) |
| det960, orientation gate | 75.7% | 90.9% | 6.8 | 27.6 | 547 | 7.26 h | 59.1 min (8 workers) |
| det960 + fallback 640 | 75.6% | 90.8% | 9.8 | 23.1 | 466 | 6.09 h | 28.2 min |
| det1280, no fallback | 74.8% | 89.9% | 8.6 | 9.3 | 41 | 2.45 h | 9.7 min |
| det640 | 74.5% | 89.5% | 7.0 | 23.8 | 454 | 6.28 h | 28.3 min |
| det960, no fallback | 74.1% | 89.0% | 7.6 | 8.5 | 35 | 2.23 h | 8.8 min |
| det480 | 72.8% | 87.5% | 7.6 | 27.0 | 517 | 7.11 h | 32.4 min |
| det960, no whole-photo fallback | 71.0% | 85.3% | 9.5 | 29.3 | 586 | 7.74 h | 35.4 min |
| det960, RapidOCR only | 64.8% | 77.7% | 6.7 | 7.1 | 25 | 1.86 h | 7.3 min |
| Tesseract only | 37.6% | 46.3% | 3.7 | 4.5 | 29 | 1.20 h | 4.8 min |

### The medium-model fallback

It runs when a readable table still has one of the three values unread after Tesseract and the small RapidOCR model. It reads a strip around each missing row, or the whole crop when a missing label wasn't found or the "não contém" sentence is on the photo, and fills only the missing values.

On dev it ran on ~180 photos (19%), 32 of them without a new-format table. It supplied a value on 37 photos; in the run with it on, its 25 values gave 23 right decisions and 2 wrong. It took ~17,700 s of the ~26,000 s total: up to ~200 s per photo, ~13,100 s of it on photos where it found nothing.

Off, the back loses ~1 point, and the lost values mostly become unknown (inconclusive) rather than wrong. The app's verdict doesn't change (section 2).

### Why not cap the detector

Decisions changed against the old default, per labeled nutrient value (2,300):

| | Right → unknown | Right → wrong | Wrong/unknown → right | Wrong in total |
| :--- | ---: | ---: | ---: | ---: |
| det960 | 15 | 14 | 13 | 30 |
| det960 + fallback 960 | 15 | 13 | 14 | 29 |
| det960, no fallback | 36 | 13 | 12 | 28 |
| (old default) | – | – | – | 19 |

Dropping the fallback adds unknowns, which the app answers as "inconclusive". The 960 cap adds *wrong* values (9 saturated-fat decisions flip right → wrong), which become false accusations or missed violations. 1280 without the fallback still costs 1 point.

### Other findings

- **The orientation check changes no decision on dev:** det960 with it off or gated scores the same as det960. The gate saves ~2 s at the median. It's a candidate to turn on, but not measured on val.
- **The whole-photo fallback is worth ~5 points**, and combining Tesseract with RapidOCR ~11 points over RapidOCR alone. Both stay.

## 2. Classical pipeline statistics (current defaults)

The back has no medium fallback. The front uses the locator, with 2 crops read at 1/3 size (`small_native`).

### Back (949 photos)

Photo type, 90.7% right:

| True type | Count | Recall | Precision | Mostly confused with |
| :--- | ---: | ---: | ---: | :--- |
| New-format table | 821 | 98.4% | 92.2% | 6 → old format, 4 → no table |
| Old format (per portion) | 51 | 78.4% | 80.0% | 9 → table |
| No table | 49 | 24.5% | 63.2% | 33 → table |
| Linear text | 28 | 3.6% | 25.0% | 26 → table (read correctly anyway on 75%) |

Per nutrient (all photos, unread = wrong):

| Nutrient | Value found | Value right | Decision right | Wrong decisions | Unknown |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Added sugars | 96.6% | 92.8% | 95.8% | 5 | 27 |
| Saturated fat | 96.5% | 91.7% | 95.8% | 7 | 27 |
| Sodium | 94.3% | 84.5% | 93.7% | 4 | 42 |

- **All three decisions right:** 91.0% of the 790 products with all three known.
- **Basis (100 g / 100 ml):** 96.7% right (17 per-100 g tables read as 100 ml).
- **Median absolute error** is 0 for all three nutrients.

Where values come from, on true tables:

| Source | Share | Decision right |
| :--- | ---: | ---: |
| The value under the "100 g" column | ~72% | 99–100% |
| The first number right of the label | ~14% | 96–100% |
| The whole-photo fallback | 4–6% | 91–100% |
| The "não contém" sentence | 3–5% | 100% |
| Tesseract | ~1% | 78–100% |

Time per photo: median 11.2 s, mean 12.8 s, max 59 s.

### Front (489 readable fronts)

All three warnings right: **94.9%**. Median 0.45 s per photo, of which locating takes 0.12 s.

| Warning | TP | FP | FN | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Added sugars | 70 | 1 | 13 | 98.6% | 84.3% |
| Saturated fat | 59 | 0 | 9 | 100% | 86.8% |
| Sodium | 18 | 1 | 5 | 94.7% | 78.3% |
| Any | 109 | 2 | 21 | 98.2% | 83.8% |

- **It almost never invents a warning, but misses ~1 in 6.** The locator's box recall is 77% at IoU 0.5; the YOLO detector's is 95%.
- **Same photos, other methods:** whole-photo OCR at full size gets 96.7% (~9 s), and YOLO + OCR 97.6%.

### End to end (493 products), 80.5% same verdict

| Labels \ App | compliant | inconclusive | non-compliant |
| :--- | ---: | ---: | ---: |
| **compliant** (339) | 297 | 20 | 22 |
| **inconclusive** (100) | 40 | 50 | 10 |
| **non-compliant** (54) | 2 | 2 | 50 |

Which half caused each wrong verdict:

| Error | Count | Back | Front | Both | Labels |
| :--- | ---: | ---: | ---: | ---: | ---: |
| False accusation | 22 | 4 | **15** | 3 | – |
| Compliant → inconclusive | 20 | **17** | 1 | 1 | 1 |
| Inconclusive → compliant | 40 | – | – | – | **40** |
| Violation missed | 4 | **4** | – | – | – |

1. **False accusations come mostly from the front:** the back requires a warning and the locator misses the printed one. Its recall is the lever for the worst error.
2. **Wrong "inconclusive" verdicts come from back values left unread** (sodium 9 of 20).
3. **"Inconclusive → compliant" are hand labels that can't decide** (a value or basis missing) while the app reads the table. 30 are readable tables, 10 are no-table or old-format photos read as tables.

Time per product: median 11.8 s, mean 13.0 s, p90 20.4 s, max 55 s.

## 3. The learned (ML) pipeline

The back is a YOLO-cls photo-type classifier, then a YOLO field detector (table, "100 g" header, a value cell per nutrient, the "não contém" sentence), then RapidOCR *recognition only* on each value cell. The front is the YOLO panel detector, then RapidOCR on each panel. Models: back detector `yolo26n_1280`, classifier `yolo26n_cls_640`, front detector `yolo26n_1024`; all retrained on 2026-11-27/28, 5 folds + a final model.

### First score and why

| | ML (first run) | Classical |
| :--- | ---: | ---: |
| Back all three right (of known) | 72.5% | 92.4% |
| App same verdict | 69.6% | 80.3% |
| App right when deciding | 86.2% | 82.1% |
| False accusations | 7 | 22 |
| Compliant → inconclusive | 100 | 22 |

The values the ML back read were as accurate as the classical ones (lower mean error), but it found a value for only 83–88% of nutrients (classical 95–97%).

Each of the 272 missing values on readable tables was traced through the pipeline (`reports/scripts/ml_miss_diag.py`):

| Where the value was lost | Count |
| :--- | ---: |
| No cell detected | **165** |
| Label check: the label left of the cell read as another row's | **88** (52 of them had the right value) |
| Cell text not parsed ("1,.8" style) | 16 |
| Implausible number | 3 |

- **The label check mostly read the wrong row.** It read a strip as tall as the cell, which often caught the row above: a sodium cell's label read as "Fibras alimentares" 39 times.
- **Half the detector misses are untrained layouts.** 55 of the 126 photos with an undetected cell are among the 168 dev photos whose automatic training boxes came out incomplete. Those photos never trained the detector (none were checked by hand). The folds' mAP is measured only on complete photos, so it overstates.
- **The photo-type classifier is weaker than the classical rules:** 87% vs 91%. It calls 28 real tables old format or no table.

### Fixes (commit `ac662ba`)

| ML back variant | All three right (of known) | Wrong-side decisions | App same verdict | False acc. | Caught | Compliant → inc. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 72.5% | 14 | 69.6% | 7 | 49/54 | 100 |
| + parser ("1,.8" → 1.8) | 73.8% | 14 | 70.2% | 7 | 49/54 | 95 |
| Label read by RapidOCR lines, centered on the row | 74.6% | 16 | – | – | – | – |
| Label read by RapidOCR lines, by the right end | 73.4% | 18 | 69.6% | 7 | 49/54 | 94 |
| **+ parser, no label check (new default)** | **79.7%** | 30 | **73.2%** | 11 | **52/54** | **72** |

Each label reader fixed some layouts and broke others (curved text, tight rows) and was slower. Without the check, the app gains 3 points and 3 violations caught, at 4 more false accusations, still half of classical's.

### Detector size

Same protocol and code, 5 folds each, 150 epochs, 1280 px:

| ML pipeline | YOLO26n | YOLO26s | YOLO26m |
| :--- | ---: | ---: | ---: |
| Back all three right (of known) | **79.7%** | 78.8% | 79.5% |
| App same verdict | 73.2% | 72.4% | **73.8%** |
| App right when deciding | 84.2% | 84.1% | 84.2% |
| False accusations | **11** | 12 | 12 |
| Violations caught | **52/54** | 50/54 | 51/54 |
| Compliant → inconclusive | 72 | 75 | **68** |
| Back time per photo (dev run) | **0.34 s** | 0.55 s | 1.38 s |
| App median per product | **2.7 s** | 4.4 s | 10.4 s |

All within ~1 point (noise at this size), and the larger models are slower. Out-of-fold detection mAP@0.5 on the value cells was also the same (0.88–0.96). The missing cells are a training-data problem, not a capacity one. Nano stays (`models/back_detector.onnx`, commit `5f42aa6`).

### ML vs classical now

| | ML (nano, fixed) | Classical (no fallback) |
| :--- | ---: | ---: |
| App same verdict | 73.2% | **80.5%** |
| App right when deciding | **84.2%** | 82.4% |
| False accusations | **11** | 22 |
| Violations caught | **52/54** | 50/54 |
| Compliant → inconclusive | 72 | **20** |
| Median per product | **2.7 s** | 11.8 s |

## 4. Next steps

1. **Boxes for the 168 dev photos excluded from the back detector's training.** Check them by hand in `/back-boxes`, or train with partial labels. This is the main lever for the ML back.
2. **Front locator recall** (77% box recall) causes 15–18 of the classical app's 22 false accusations. Alternatives: the YOLO front with the classical back (97.6% front), or the locator with whole-photo OCR at 1/3 size (95.9%, +1.5 s).
3. **Turning on the orientation gate**: −2 s median, no decision changed on dev.
4. **Val, once,** for the new defaults (classical back without the fallback; ML without the label check).

## Reproducing

- **Back sweep:** `pixi run eval --split dev --hand-only --workers 16 --rapidocr-model small[_detN] --fallback-model medium|none [--set NAME=VALUE] --tag backspeed_<name>`. Table: `python reports/scripts/back_sweep_table.py`.
- **ML back:** `pixi run eval --split dev --hand-only --back ml --cv-tag yolo26n_1280 --cls-cv-tag yolo26n_cls_640 [--set ml.LABEL_CHECK=True]`.
- **ML end to end:** `pixi run eval-e2e --split dev --back-method ml --back-cv-tag yolo26n_1280 --back-cls-cv-tag yolo26n_cls_640 --front-cv-tag yolo26n_1024 [--set LABEL_CHECK=True]`.
- **Bigger detectors:** `src/training/back_detector.py --model yolo26s.pt|yolo26m.pt --tag yolo26s_1280|yolo26m_1280 --folds 0..4`.
