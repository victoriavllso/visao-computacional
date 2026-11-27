# Plan: a second, learned pipeline for the back ("back-ml")

Plan of 2026-11-26 for a second back pipeline that uses learned models (YOLO), trained on the hand-labeled dev photos, to get better results than the current classical pipeline. Nothing here is implemented yet.

---

## 1. Where the model should go

- **Use it on the back, not the front.** The front already runs YOLO plus OCR and gets 97.7% on val. The back is where the system loses: 92.4% all-three right on dev but **71.8% on val**. Old-format detection is the part that holds up worst on val (18 of 46 old-format photos were wrongly read as tables). Most verdict errors in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) come from the back.
- **Reading the digits is mostly not the problem.** Measured against the cache `data/cache/back_ocr_fresh_20261115` and the readable dev hand labels: excluding zeros, the hand-labeled value is among the numbers from one fast OCR pass (small RapidOCR, on the crop) about **92%** of the time (saturated fat 91.5%, sodium 92.7%, added sugars 92.8%). A crop has about 34 numbers (median). With every engine and fallback, and counting zeros, it is about 96%.
- **Picking the right number is the problem.** The pipeline takes the wrong row on curved, crumpled or offset tables, or the wrong column (portion or %VD), or misses the basis or photo type. Those are geometric, visual decisions that hand-written rules fit to dev. The dev-to-val gap of about 20 points is that overfitting.

So the model should learn **where each value is** and **what kind of photo this is**. It shouldn't replace the OCR.

## 2. Proposed design

```
photo ─► [A] YOLO classifier ─► old_format / no_table ──────────► abstain
           (photo type)       └► table / linear
                                   │
          ─► [B] YOLO detector (full photo, plus a second pass on the table crop if it's small)
               classes: table · basis_header · added_sugars_value · saturated_fat_value
                        · sodium_value · not_significant_sentence
                                   │
          ─► [C] RapidOCR recognition only, on each box ─► number (reuse parse.py helpers)
               + check the row's own label text (left of the box) ─► mismatch → unknown
                                   │
          ─► [D] plausibility checks → BackResult (same dataclass) → rules.anvisa.assess
```

- **[A] Photo-type classifier** (YOLO26-cls). It trains directly on the `status` field that all 946 dev labels already have, so it needs no new labeling. Classes: table (`ok` + `partial`), `linear`, `old_format`, `no_table`. It is scored alone and also as a replacement for `classify.py` inside the classical pipeline.
- **[B] Field detector** (YOLO26n/s at `imgsz` 1280, from COCO weights). It points straight at the value cell, so the row-assignment rules aren't needed. The rows of an RDC 429 table come in a fixed order, which gives the detector a strong visual cue.
  - The weak spot is telling saturated fat from trans fat, which sit next to each other. The label check in [C] covers that.
  - Training settings: no horizontal flips (as for the front), small rotation and perspective changes, mosaic off or switched off early (a cell's class depends on the label to its left).
  - Training images: full photos plus table crops, so that one model serves both passes.
- **[C] Reader.** RapidOCR's recognizer only, on each box (padded and upscaled, as the front does with its crops). The existing number parsing in `src/vision/back/parse.py` is reused (decimal comma, thousands separator, `06` → 0.6). Each value gets a confidence: detector score × recognition score.
- **[D] Output.** The same `BackResult` as `read_back` (`src/vision/back/pipeline.py`), so the evaluation, rules and web app work unchanged. Plausibility checks: at most 100 g, or 40,000 mg of sodium, per 100 g/ml; low confidence gives unknown.

**Hybrid mode.** Both pipelines run, and each nutrient is settled as follows:

- both agree → use that value;
- only one pipeline read it → use it;
- they disagree → follow a rule chosen on dev out-of-fold results, for example the more confident reading, or unknown.

The project already found that agreement between two engines is a strong confidence signal (agreeing values right 71–85% of the time in the early Tesseract + RapidOCR combination). This will probably be the best final system, and it guards against false accusations.

## 3. Training data: boxes without drawing all of them

Back labels have values but no boxes. Boxes are generated automatically:

1. **Whole-photo OCR on the server.** RapidOCR runs on every dev photo, turned upright using the rotation the pipeline already chose. The OCR cache can't be used for this, because its coordinates are in the dewarped crop's frame, not the original photo's.
2. **Match the hand-labeled values to number tokens.** A token only counts if it sits on the same line as its nutrient word (*adicionados* / *saturadas* / *sódio*), to its right.
   - `basis_header` is the "100 g/ml" token above that column.
   - `table` is the union of the nutrition lines.
   - `not_significant_sentence` is the line holding *signific*.
   - Ambiguous matches go to review instead of being guessed (zeros especially).
3. **Review page.** Add a `/back-boxes` page to the labeling server (`src/labeling/server.py`), reusing the box drawing from `front.html`. It has two queues:
   - photos with missing or ambiguous boxes: about 8–15%, and exactly the hard photos the OCR misses, which the model most needs to see;
   - a random 10% of the automatic boxes, to measure how precise they are.

   Reviewed boxes go to `labels/back/boxes.jsonl` (union merge, as the other label files).

**Optional later:** the 1,193 photos in the `unlabeled` split, with Open Food Facts values, could add pseudo-labels. Use only those where OFF and the classical pipeline agree.

## 4. Evaluation rules (the val gap makes these non-negotiable)

- **Train on dev only.** Use the same 5 folds as the front: `fold_of(code)` in `src/vision/front/detector.py`. Every dev number is out-of-fold, and the final model trains on all of dev.
- **No model selection on held-out photos.** Fixed epochs, last weights, as the front detector does.
- **Same metrics as now.** Add `--back classical|ml|hybrid` to `src/evaluation/back.py` and `src/evaluation/end_to_end.py`, plus `--cv-tag` as on the front. Report back all-three right, each nutrient, basis, photo type, false accusations, violations caught and time per photo.
- **Score the current classical pipeline on val first.** The current code has never been scored on val. Without that baseline, the comparison at the end means nothing.
- **Val once at the end**, for classical, ml and hybrid.

## 5. Phases

| # | Phase | Main files | Go / no-go |
| :- | :--- | :--- | :--- |
| 0 | Fix the label issues in ERROR_ANALYSIS §8 (they become training targets). Score classical on val once. *Optional:* a zero-shot VLM on dev back photos, as a ceiling reference. | labels, server runs | Baseline fixed |
| 1 | Photo-type classifier | `src/training/back_classifier.py`, `src/vision/back_ml/classify.py` | Out-of-fold type accuracy ≥ 90.7% and fewer than 9 of 51 old-format photos read as tables |
| 2 | Automatic boxes and review page | `src/training/back_boxes.py`, `src/labeling/server.py`, `labels/back/boxes.jsonl` | Coverage ≥ 90% after review; audited box precision ≥ 95% |
| 3 | Field detector (5 folds + final model, ONNX export) | `src/training/back_detector.py` (modeled on `front_detector.py`), `models/back_detector.onnx` | Out-of-fold AP@0.5 ≥ 0.9 on the value classes |
| 4 | Reader and assembly into `BackResult`, plus tests | `src/vision/back_ml/detector.py`, `src/vision/back_ml/pipeline.py`, `tests/test_back_ml.py` | Unit tests pass |
| 5 | Evaluation flags and a detector cache | `src/evaluation/back.py`, `src/evaluation/end_to_end.py`, `data/cache/back_ml/` | ml or hybrid beats 92.4% dev out-of-fold with no more false accusations |
| 6 | Hybrid rule, chosen on dev out-of-fold | `src/vision/back_ml/hybrid.py` | Better than both alone |
| 7 | Val once; README section; app setting `BACK_METHOD` | `README.md`, `web/app/pipeline.py` | — |

- **Generalize the front's `Detector` class** (`src/vision/front/detector.py`) so it returns class IDs, instead of writing a second ONNX wrapper.
- **Environment:** training uses the existing `detector` pixi environment (ultralytics + torch, Linux); inference uses ONNX Runtime from the default environment, as the front does.
- **Compute:**
  - Training: roughly 10–20 min per model on the server's H100, so 1–2 h for six models (5 folds + final).
  - Inference stays on CPU with ONNX Runtime. Estimated about 1 s per photo, against about 8 s for the classical pipeline.
- **Server work:** phases 1 and 3 (training), the automatic boxes in phase 2, and every val run happen on the UFSC server; the rest iterates locally.

## 6. Risks

- **Small data** (about 820 readable tables in dev). Out-of-fold scoring keeps this honest. If the detector underfits, try YOLO26s instead of n before anything bigger.
- **Bias in the automatic boxes.** They exist only where the OCR already read the value, so the review queue in phase 2 is required, not optional.
- **Label noise.** The known label errors become wrong boxes, so phase 0 comes first.
- **Saturated fat vs trans fat confusion.** The label check in [C] turns it into "unknown" instead of a wrong value, which matters for false accusations.
- **License.** ultralytics is AGPL-3.0; it is already used for the front detector.

## 7. Alternatives considered

**A vision-language model instead of YOLO.** Fine-tune a 2–4B open vision-language model (Qwen-VL class, with LoRA) to output the JSON directly: status, basis and the three values.

- **For:** the hand labels are already in that format, so no boxes are needed. It addresses every error source at once and is probably the strongest reader on crumpled tables.
- **Against:** it needs a GPU at inference (the app runs on CPU). It can invent plausible numbers, and with no box to check them that is risky for false accusations. It is also less of a computer-vision pipeline.

Recommended use: only as the phase 0 ceiling reference, or as a tiebreaker in hybrid mode, not as the second pipeline.

**A learned ranker over the OCR's numbers.** A small classifier (e.g. gradient boosting) that scores each (nutrient label, number) pair read by the current OCR, with geometric features (vertical offset, column alignment, slope, %VD consistency), trained on the hand values. It is cheap and iterates locally from the OCR cache in about a minute. It was not chosen as the main pipeline because it inherits the classical locate, dewarp and OCR-detection misses. It remains a quick fallback if the detector underperforms.

## 8. Open decisions

1. Is a VLM acceptable for this course and the app at all? If yes, add it in phase 0 as the reference.
2. Who reviews and draws the back boxes in phase 2 (roughly 1–2 hours)?
3. Apply the ERROR_ANALYSIS §8 label fixes before training?

---

## 9. Status (2026-11-26)

Implemented on branch `back-ml-pipeline`. The photo-type classifier is trained (locally, AMD GPU with ROCm); the detector and all evaluations are for the server. What exists:

| Phase | State | Where |
| :- | :--- | :--- |
| 0 | The ERROR_ANALYSIS §8 labels were already re-checked by hand on 2026-11-16 (not edited here). Classical val baseline: to run. | — |
| 1 | Classifier trained, `yolo26n_cls_640`, 5 folds + final. Out of fold: 87.9 / 89.0 / 89.3 / 89.2 / 94.3% (folds 0–4); most no-table and old-format photos come out readable (40/49 and 30/51), so the detector's empty result has to carry that signal | `src/training/back_classifier.py`, `src/vision/back_ml/models.py` |
| 2 | Automatic boxes written and checked by eye on 40 dev photos (small OCR model: 84% of readable photos complete); review page `/back-boxes` | `src/vision/back_ml/autobox.py`, `src/training/back_boxes.py`, `src/labeling/back_boxes.html` |
| 3 | Detector training written; smoke-tested (1 epoch, CPU, ONNX export) | `src/training/back_detector.py` |
| 4 | Reader and assembly; unit tests | `src/vision/back_ml/pipeline.py`, `tests/test_back_ml.py` |
| 5 | `--back ml\|hybrid`, `--cv-tag`, `--cls-cv-tag` in the back evaluation; `--back-method`, `--back-cv-tag` end to end; cache `data/cache/back_ml/` | `src/evaluation/back.py`, `src/evaluation/end_to_end.py` |
| 6 | Hybrid rules written (default: disagreement → unknown); the rule is to be chosen on dev out-of-fold | `src/vision/back_ml/hybrid.py` |
| 7 | App switch `APP_BACK_METHOD` (default stays classical); README section | `web/app/pipeline.py`, `README.md` |

Deviations from the plan above:
- The photo-type classifier has 3 classes (readable, old_format, no_table): linear text is read like a table, and has only 28 dev photos.
- The detector also learns old-format and no-table photos as negatives, so finding no value cell is itself evidence against a readable table.
- Rotation is chosen by the detector (the turn whose value cells score best), not by Tesseract OSD.

## 10. Running it (UFSC server)

```bash
git fetch && git checkout back-ml-pipeline && pixi install && pixi install -e detector

# 0. Classical baseline on val, once (the current code was never scored on val)
pixi run eval --split val --hand-only --workers 32 --tag classical_baseline

# 2. Automatic boxes (whole-photo RapidOCR, medium model; minutes)
pixi run back-boxes --workers 32
#    optional: check the doubtful ones locally (copy data/detector/back/auto_boxes.jsonl
#    to the same path locally, `pixi run label`, page /back-boxes), commit labels/back_boxes/

# 1. Classifier: already trained (2026-11-26, local). Copy its models from the
#    local machine instead of retraining:
#      rsync -a data/detector/back_cls/yolo26n_cls_640/ <server>:<repo>/data/detector/back_cls/yolo26n_cls_640/
#    (or retrain: pixi run -e detector train-back-classifier --workers 16)
# 3. Detector: 5 folds + final (one GPU; 150 epochs at 1280, the long step)
pixi run -e detector train-back-detector --workers 16

# 5. Dev, out of fold
pixi run eval --split dev --hand-only --workers 32 --ocr-cache \
    --back ml --cv-tag yolo26n_1280 --cls-cv-tag yolo26n_cls_640
for rule in unknown confident classical ml; do
  pixi run eval --split dev --hand-only --workers 32 --ocr-cache \
      --back hybrid --cv-tag yolo26n_1280 --cls-cv-tag yolo26n_cls_640 --value-rule $rule
done
pixi run eval-e2e --split dev --workers 32 --back-method hybrid \
    --back-cv-tag yolo26n_1280 --back-cls-cv-tag yolo26n_cls_640
```

To bring back: the terminal summary of `back-boxes`; `data/detector/back/auto_boxes.jsonl`; `data/detector/back/yolo26n_1280/*.json` and `data/detector/back_cls/yolo26n_cls_640/*.json` (held-out scores); the `.md` and `.csv` reports linked from `data/evaluation/latest/` (`back_val.*`, `back_dev_ml.*`, `back_dev_hybrid.*`, `e2e_dev_hybrid.*`, each hybrid run's own folder); and `data/cache/back_ml/` (tar), so rule changes can be scored locally.

Val (phase 7) only after the rules are fixed on dev: `pixi run -e detector train-back-detector --folds all --install` (and the classifier), then `pixi run eval --split val --hand-only --back ml|hybrid` and `pixi run eval-e2e --split val --back-method hybrid`, once.
