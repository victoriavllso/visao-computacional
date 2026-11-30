# ML vs classical back pipeline: why ML is behind

2026-11-29 · dev split, labels as of `c015818` · ML scored out of fold (each photo read by a model trained without it)

**Summary.** The learned (ML) back pipeline was 7 points behind the classical one on dev. The gap came from the field
detector missing value cells, not from a bug, the photo-type classifier or the OCR. Changes to how the pipeline uses
the detector (no retraining) close it: ML now matches classical on dev and beats it on val. Retraining the detector
with more augmentation or oversampling did not help.

## Results after the fixes (2026-11-30)

Same detector (v4) and classifier; only the pipeline changed (branch `back-ml-fallback`). App verdict with the same
yolo front for both pipelines.

| | ML before | ML after | Classical |
| --- | --- | --- | --- |
| Back, dev (829, out of fold) | 82.4% | **89.9%** | 89.6% |
| Back, val (312) | 83.0% | **90.1%** | 86.2% |
| App verdict, dev (495) | 82.0% | **87.1%** | 87.3% |
| App verdict, val (393) | 78.1% | **82.4%** | 80.4% |

Dev was used to choose the changes; val never was, and ML moved from behind to ahead of classical there too.

What changed, each kept only if it improved dev, then confirmed on val:

| Change (cumulative, dev) | All three right |
| --- | --- |
| Baseline | 82.4% |
| Keep the full photo's boxes of a class the table-crop pass lacks | 83.6% |
| A value with no box takes its best weak candidate (score ≥ 0.02) | 85.8% |
| Same, also from crops on every table box and 2×2 tiles (only while a value is missing) | 87.8% |
| Score ≥ 0.01, "não contém" sentence beats cells, every turn tried, old-format cut-off 0.9 | **89.9%** |

Dropped (no gain or worse): looser sentence matching (no val gain, turns real values into zeros), cell padding 0
(no gain in the full pipeline), sentence OCR variants (slow, no gain), detector retraining with rotation 12°, shear
and perspective (89.7%) or with the hand-boxed photos twice (89.3%), and an ensemble of two detectors (91.4% on dev,
but two detector runs per photo were judged too costly).

**Default (2026-11-30): with the extra table crops and tiles** (`FALLBACK_PASSES = ("tables", "tiles")`). The free
part alone (`FALLBACK_PASSES = ()`: weak candidates only from the detections already made, no extra detector run) is
the cheaper option.

| Same yolo front | No fallback | Free part only | **+ table crops and tiles (default)** | Classical |
| --- | --- | --- | --- | --- |
| Back, dev | 83.5% | 87.9% | **89.9%** | 89.6% |
| Back, val | 83.3% | 87.2% | **90.1%** | 86.2% |
| App verdict, val | 78.6% | 80.4% | **82.4%** | 80.4% |

**Cost of the extra passes:** detector runs per photo 2.23 → 3.29 on average (the 2×2 tiles, on about a quarter of the photos); about
+0.5 s per photo. An in-memory store per read avoids re-running detections the fallback asks for again.

## Headline numbers

| Measure (dev) | Classical | ML |
| --- | --- | --- |
| Back: all three values right (829 photos) | 89.6% | 82.4% |
| Back, normal tables (727) | 91.1% | 86.7% |
| Back, linear labels (95) | 78.9% | 51.6% |
| App verdict, both with the yolo front (495 products) | 87.3% | 82.0% |
| App verdict as published (classical + locate front, ML + yolo front) | 85.5% | 82.0% |

- The published app comparison understated the gap: ML had the better front. The yolo front beats the locate
  front by about 1.8 points with either back.
- Val (labels before `c015818`) shows the same picture: back 86.2% classical vs 83.0% ML.
- The table rows split by photo type use the v4 run (labels before `c015818`); the relabel moved the totals by
  0.1–0.2 points only.

## Where ML loses values

Per value, ML misses 157 that classical gets right and gets 53 that classical misses. Most ML failures are the
detector finding no box for the value.

| ML failure stage (all ML failures on dev) | Values | Of which classical got right |
| --- | --- | --- |
| No box detected for the value | 150 | 109 |
| Classifier skips a readable photo (old format / no table) | 43 | 34 |
| Box found, wrong number read | 26 | 23 |
| Box found, no number read | 16 | 14 |

No-box misses: 108 on normal tables, 42 on linear labels (linear is only 95 of 822 photos). Values that ML reads are
about as accurate as classical's; ML simply finds fewer of them (about 92% of values vs 96%).

## Photo type is not the cause

With a perfect photo type the ML app verdict would go only from 406 to 408 of 495 right (+0.4 points). Of the 89 wrong
ML verdicts, 65 come from back values, 12 from the front, 2 from both and 10 from photo type.

- The 84.2% photo-type accuracy is mostly a scoring artifact: ML never outputs "linear", and old format vs no table
  both end as "inconclusive".
- Readable vs not readable: both pipelines make 38 errors. Of the 16 readable photos ML skips, 9 have no detector box
  at all, which is a detector problem.
- The `old_format` label mixes 47 genuine old tables with 25 new-design tables that only have a per-portion column
  (mostly supplements).
- Small safe tweak: raise the old-format cut-off (`OLD_FORMAT_MIN`) from 0.5 to 0.9: +1 verdict, +7 values, nothing
  broken. Not applied yet.
- Classifier training: whole photo at 640 px (median shrink ×0.38), 60 epochs, last weights, training loss 0.0007
  (memorized). Held-out old-format recall 51%, no-table recall 19%.

Label issues found:

- `7896009301049` labeled old format, is a new linear table ("Por 100 g": A 0, S 3.5, N 413).
- `7898916030685` labeled ok, looks like an old-format table.
- Policy needed: old-design tables that show a 100 g portion, labeled ok/partial: `7893595848231`,
  `7898994655114`, `7898972069483`.

## Detector training audit

Training and inference are consistent; recall is limited by the data.

- **No train/inference bug.** The exported ONNX model with our preprocessing matches the PyTorch model (median box
  IoU 0.95–0.98, scores within 0.002). No photo has an EXIF rotation; drawn training boxes land on the right cells.
  Folds split by product, no val leakage. Horizontal flip is already off.
- **Image size is not the problem.** Value cells are about 50 px tall at the median at 1280 px input (21 px at the
  5th percentile), and recall is flat across cell sizes and photo sizes.
- **Where the model misses a cell, it outputs nothing there in 68% of cases** (115 of 170), even at confidence 0.01.
  Only 28 are the right class below the 0.2 threshold. Lowering the threshold or changing NMS will not fix it.
- **Recall per value cell (out of fold):** added sugars 95.3%, saturated fat 92.0%, sodium 91.4%, "não contém"
  sentence 88.8%. Every value box is found on 90% of normal tables but only 46% of linear and 44% of partial photos.
  That alone caps ML at or below classical.
- **Tilt hurts:** recall 97.4% under 3°, 92.5% at 3–6°, 78.8% at 6–10°. Training rotates images by only ±5°, with no
  perspective.
- **Overfitting:** near-perfect fit on training photos (mAP50-95 0.90) vs 0.67–0.71 on held-out folds.
- **Small, narrow data:** all 949 dev photos are used (about 760 per fold), with only about 77 linear photos and 106
  sentence boxes per fold. 1,223 products with a back photo but no labels are not used at all.
- No learning curves exist (per-epoch validation off, last weights kept), so whether 150 epochs is right is unknown.

## Why each "no box" value is missed

Almost a third of the 150 "no box" values are not detector misses: they are zeros that should come from the
"Não contém quantidades significativas…" sentence. Every dev photo was re-run with its out-of-fold model at score
0.01 and compared with the ground-truth boxes; the simulation matches the eval on all 2,466 values.

| Cause | Values (table / linear) | Classical right |
| --- | --- | --- |
| Zero from the "não contém" sentence; no cell exists | 46 (43 / 3) | 28 |
| Cell found only at score 0.01–0.2 (threshold is 0.2) | 38 (20 / 18) | 27 |
| Nothing found at all (≥ 0.01) | 40 (22 / 18) | 27 |
| Found on the full photo, dropped by the table-crop pass | 15 (12 / 3) | 7 |
| Wrong rotation chosen (90° instead of 270°) | 10 (10 / 0) | 7 |
| No ground-truth box | 1 | — |

- **Sentence:** the detector finds the sentence box in 42 of the 46, but it is not parsed. 11 fail only because the
  parser needs the exact word "signific" (OCR gives "sinificativas", "signicativas"…); about 31 because RapidOCR
  drops or garbles lines of the sentence crop.
- **Table-crop pass:** it loses 15 cells, but removing it is worse (+28 / −32 values): in some photos it removes a
  false added-sugars cell on the "Açúcares totais" row.
- **Not the cause:** cell size (missed cells median 53 px tall vs 48 px found), photo size, side-by-side tables
  (every missed cell lies inside the chosen table crop).
- **Misses concentrate on hard layouts:** no-box rate on tables 4.9% where automatic boxes worked vs 18.9% on the
  hand-boxed ones (slanted, curved, zoomed); on linear photos 9.9% vs 34.3%.
- **Unstable models:** 17 of 850 readable photos get no value box at any rotation. It is not a broken fold or export
  (the PyTorch weights give the same). The same photo scores anywhere from 0 to 0.83 across our 8 trainings on the
  same fold split (e.g. `7891097013003`), a sign of overfitting on about 850 photos. Ensembles or more data and
  augmentation should help more than inference tweaks.

Fold validation (mAP50 0.92–0.97, recall 0.90–0.96; fold 2 weakest) is optimistic: held-out photos plus their table
crops, boxed photos only.

### Inference fixes on the same models

"All-3" here uses a stricter value check than the headline table (baseline 78.9%). A new cell never overrides a
nutrient the sentence lists (without that rule, low-score cells read false sugar values).

| Fix | No-box values fixed (table / linear) | Net values | All-3 |
| --- | --- | --- | --- |
| Fill: keep crop cells, add full-photo classes the crop lacks | 11 / 2 | +13 | 79.5% |
| Lower score threshold to 0.05 | 9 / 11 | +20 | 79.9% |
| Fill + a missing class takes its best candidate ≥ 0.02 | 23 / 16 | +39 | 81.0% |
| Union full + crop at 0.1 | 16 / 9 | +29 | 80.1% |
| Crop pass on every table box | 16 / 9 | +30 | 80.1% |
| 2×2 tiles | 24 / 13 | +33 | 79.5% |
| Input 1600 px instead of 1280 | 12 / 6 | −16 | 75.9% |
| Test-time augmentation, everything merged | 24 / 15 | +35 | 80.0% |
| **Fill + fallback ≥ 0.02 over all passes, extra passes only when a class is missing** | **36 / 17** | **+53, 0 lost** | **81.7%** |
| Same with the correct rotation given (upper bound) | 38 / 17 | +60 | 81.8% |

Merging every pass adds wrong cells that outrank the right one; adding candidates only for classes still missing
keeps losses at zero. The best fix plus a looser sentence match (+11) recovers about 60 of the 150 values.

## Reading with perfect boxes

Reading is a small part of the gap. On the ground-truth boxes (2,376 value boxes) the current reader gets 97.1% of
values right (tables 98.5%, linear text 86.3%) and 98.3% of decisions.

- Main error (about 35): on linear text the cell padding pulls the label's last "s" and the unit "g" into the crop
  ("s 0 g" → '09'). Padding 0 fixes most of them on ground-truth boxes, but gave no gain in the full pipeline.
- The recognizer drops the comma in 7 saturated-fat values (1,8 → 18); no crop or model variant fixes it.
- 7 of ML's 23 wrong reads were false cells on nutrients the sentence lists as zero; "sentence beats cells" fixes them.
- Other OCR models (v6 medium, v5 latin, v5 server) are not better than v6 small, and are 10× slower or more.
- Possible label or box errors: `7898996729332`, `7897714901128`, `0896454164166`, `7896022205249`, `7896277200273`.

## Next steps (as planned on 2026-11-29; see the results above for what was done)

1. **Inference fixes now, no retraining:** fill missing classes from the other passes with a ≥ 0.02 fallback
   (+53 values, none lost), and parse the "não contém" sentence without the exact "signific" anchor (+11).
2. **More training data for the detector:** pseudo-label the 1,223 unlabeled products with the classical pipeline's
   confident readings, generate automatic boxes, keep only complete and unambiguous ones. Hand-box some linear and
   tilted photos.
3. **Augmentation:** rotation ±10–15° plus slight perspective/shear (tilt is a measured weakness).
4. **Oversample** linear, partial and hand-boxed photos 2–3× in training; try an ensemble of runs (scores swing a lot
   between trainings).
5. **Sentence OCR** (about 31 values lost to dropped or garbled lines) and a better rotation rule (about 7).
6. **Learning curves on one fold** before changing epochs.
7. **Classifier:** `OLD_FORMAT_MIN` 0.9 now (small, safe gain); retrain only if kept (table crop, higher resolution,
   class-weighted loss).
8. **Fix the label issues** listed above.
9. **Not worth it:** larger input size, tiling, a bigger backbone (small/medium were already tried: no gain), a lower
   score threshold on its own, 1600 px input.

Analysis data and scripts: `claude-memory/ml_analysis/` (A_classifier.md, B_detector.md, C_reading.md, D_training_audit.md) and
`claude-memory/scripts/`.
