# Visão Computacional

This repository contains tools and scripts for computer vision and multimodal analysis using the **Open Food Facts** product database.

---

## 📋 Overview

The project leverages the Open Food Facts product dataset hosted on Hugging Face ([`openfoodfacts/product-database`](https://huggingface.co/datasets/openfoodfacts/product-database)), which contains structured product records, ingredient listings, nutritional facts, packaging details, and label references in Parquet format (`food.parquet` and `beauty.parquet`).

---

## ⚙️ Prerequisites

- **[pixi](https://pixi.sh)**: installs Python 3.13, Tesseract (with the Portuguese model) and every Python package, at the exact versions in `pixi.lock`. No root needed; works on Linux, macOS (Apple Silicon, 14+) and Windows.
- **Disk Space**: At least **15 GB** of free disk space (the `food.parquet` split is ~7.9 GB, the images ~5 GB).
- *(Optional)* A **Hugging Face Account & User Access Token** if you experience rate limits (the dataset is public and can be downloaded without authentication).

Install pixi once (see [pixi.sh](https://pixi.sh) for other systems):

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

---

## ⚡ Quick Start

Everything runs inside the pixi environment, through `pixi run <task>` (tasks in `pixi.toml`). The `make` targets are shortcuts for the same tasks:

| Command | Description |
| :--- | :--- |
| `pixi install` (`make setup`) | Create the environment in `.pixi/` from `pixi.lock` |
| `make setup-dev` | Same as above, plus black, pre-commit and the git hook |
| `pixi run download` | Download the Open Food Facts dataset |
| `pixi run pipeline` | Run the full processing pipeline |
| `pixi run test` | Run the unit tests |
| `pixi run eval --split dev --hand-only` | Evaluate the back pipeline (options below) |
| `pixi run eval-front --split dev [--method yolo]` | Evaluate the front pipeline ("ALTO EM" warnings) |
| `pixi run -e detector train-detector` | Train the front warning detector (GPU; environment `detector`, Linux) |
| `pixi run -e detector-rocm <task> --device 0` | The same training tasks on an AMD GPU (ROCm; Linux) |
| `pixi run back-boxes` | Make the back detector's training boxes from the OCR and the hand labels |
| `pixi run -e detector train-back-detector` / `train-back-classifier` | Train the learned back pipeline's models (GPU) |
| `scripts/server_back_ml.sh` | Server run of the learned back pipeline: boxes, detector, dev evaluations; packs the results into `back_ml_results_<RUN>.tar.gz` |
| `pixi run eval --split dev --hand-only --back ml\|hybrid --cv-tag <tag>` | Evaluate the learned back pipeline (out-of-fold on dev) |
| `pixi run label` | Open the hand-labeling tool (see [LABELING.md](LABELING.md)) |
| `pixi run compact-labels` | Merge the hand label files of each folder (back, front, back boxes) into one, one entry per product |
| `pixi run -e web app` | Open the web app at http://localhost:8000 (see [web/README.md](web/README.md)) |

Typical first-time flow:

```bash
pixi install
pixi run download
pixi run pipeline
```

Other scripts run the same way, e.g. `pixi run python src/evaluation/back.py --help`, or open a shell inside the environment with `pixi shell`.

---

## 🚀 Environment

`pixi.toml` is the only definition of the environment, and `pixi.lock` pins the exact version of every package (conda and PyPI) for each platform, so every machine runs the same code with the same libraries. The OCR results depend on them: library versions changed the score by several points.

- Add or update a dependency by editing `pixi.toml` and running `pixi install`, which updates `pixi.lock`; commit both.
- The environment lives in `.pixi/` (git-ignored); delete it to start over.

### On the UFSC JupyterHub server

The server can't run containers, but pixi needs no root. Only `~/privado` survives a container restart, so keep pixi and the project there:

```bash
cd ~/privado
curl -fsSL https://pixi.sh/install.sh | PIXI_HOME=~/privado/.pixi PIXI_NO_PATH_UPDATE=1 sh
export PATH=~/privado/.pixi/bin:$PATH   # in every new terminal
git clone https://github.com/victoriavllso/visao-computacional.git
cd visao-computacional
pixi install && pixi run download && pixi run pipeline
```

The machine is shared: pass `--workers` to the evaluation (e.g. `--workers 32`) instead of the default, which uses every core.

---

## 📥 Downloading the Dataset

```bash
pixi run download
```

If the dataset files are already present in `data/product-database/`, the download is skipped automatically.

The dataset is updated daily, so the download is pinned to one snapshot (`HF_REVISION` in `src/utils/constants.py`, 2026-10-18, 2,571 product pairs, with every hand-labeled product): everyone gets the same products. If your copy came from another snapshot, `pixi run download` replaces it; then delete the filtered files and run `pixi run pipeline` again (images already downloaded are kept):

```bash
rm -r data/brazil data/brazil_pairs/*.parquet
pixi run pipeline
```

#### Options (advanced):
If you need a custom directory or token, pass the options to the task:
- `--local-dir <path>`: Destination folder (default: `data/product-database`).
- `--token <your_hf_token>`: Hugging Face access token (optional, useful for higher API rate limits).

```bash
# Example with a custom target directory and token
pixi run download --local-dir ./my-data --token hf_xxxxxxxxxxxxxxxxxxxxx
```

---

## 🔁 Running the Pipeline

With the dataset downloaded:

```bash
pixi run pipeline
```

#### Options (advanced):
- `--dataset-dir <path>`: Directory containing the raw dataset files (default: `data/product-database`).

```bash
pixi run pipeline --dataset-dir ./my-data
```

The pipeline runs the following stages in order:

### Stage 1 — Filter Brazil

**`src/preprocessing/filter_brazil.py`**

Filters `food.parquet` to products whose `countries_tags` field ends with `:brazil`. Output: `data/brazil/food_brazil.parquet`.

### Stage 2 — Filter front + nutrition pairs

**`src/preprocessing/filter_images.py`**

Keeps products that have both a `front_pt` and a `nutrition_pt` selected photo (Open Food Facts has no "back" key; the back of the package is the nutrition photo), and whose raw photos were both uploaded:

- on or after `REGULATION_CUTOFF` (2023-10-09, end of the RDC 429/2020 transition for products already on the market), and
- before `IMAGE_END_CUTOFF` (2026-10-18).

The upper bound freezes the set of images at a fixed calendar date. That keeps the dataset reproducible (re-running the filter later yields the same pairs) and gives a stable pool of photos for the manual labeling of the back of the package, so labels do not drift as new images keep arriving on Open Food Facts.

Output: `data/brazil_pairs/products_pairs.parquet`, one row per product with:
- `front_*` / `nutrition_*`: image id, revision and upload time of each photo;
- `off_added_sugars_100g`, `off_saturated_fat_100g`, `off_sodium_100g`: Open Food Facts values, used as ground truth for the back pipeline (sodium in g);
- `split`: `dev` / `val` for products with all three ground-truth values (stable hash of the barcode, 70/30), `unlabeled` otherwise.

### Stage 3 — Download images

**`src/ingestion/download_images.py`**

Downloads the raw (uncropped) photos at full resolution, from the AWS mirror with the Open Food Facts server as fallback, to `data/brazil_pairs/images/{front,nutrition}/{code}.jpg`. Full resolution is needed to read the nutrition table.

### Stage 4 — Expected warnings from OFF data

**`src/rules/off.py`**

Applies the ANVISA rules (below) to the Open Food Facts values of each product. Output: `data/brazil_pairs/off_expected_warnings.parquet` with, per product, the basis (`100g`/`100ml`, from the package quantity), the Annex XVI exemption, `requires_<nutrient>` and `needs_warning` (`None` when undecidable). This is the reference answer for the image pipelines.

### Current numbers (pinned snapshot of 2026-10-18)

| Step | Products |
| :--- | ---: |
| Full dataset | 4,819,505 |
| Brazil | 37,126 |
| `front_pt` + `nutrition_pt`, both since 2023-10-09 | 2,571 |
| — `dev` | 949 |
| — `val` | 399 |
| — `unlabeled` | 1,223 |

---

## 📈 Current results: classical vs learned (2026-11-30)

The two back pipelines, the front methods and the whole app, on the same products, current code and labels. Dev: the learned models are the cross-validation folds that didn't train on each product (out of fold); val: the installed models (`models/*.onnx`). The classical app pairs the classical back with the classical locator front; the learned one (`APP_BACK_METHOD=ml`) pairs the learned back with the YOLO front. "+ extra passes" is the learned back with `FALLBACK_PASSES=("tables", "tiles")` (off by default in the app, see [Learned Back Pipeline](#-learned-back-pipeline-back-ml)).

| | Classical | Learned (app default) | Learned + extra passes |
| :--- | ---: | ---: | ---: |
| Back: all three decisions right, dev (829 readable photos) | 89.6% | 87.9% | **89.9%** |
| Back: all three decisions right, val (312) | 86.2% | 87.2% | **90.1%** |
| Back: tables / linear text, dev (734 / 95) | 91.0% / **78.9%** | | **92.6%** / 68.4% |
| Front: all three warnings right, dev (491) | 94.9% (locator) | **98.8%** (YOLO) | |
| Front: all three warnings right, val (388) | 93.6% (locator) | **97.7%** (YOLO) | |
| App: same verdict as the labels, dev (495 products) | 85.5% | 85.5% | **87.1%** |
| App: same verdict as the labels, val (393) | 76.6% | 80.4% | **82.4%** |
| App: false accusations, dev / val | 25 / 27 | 10 / 11 | 13 / 13 |
| App: median seconds per product, dev | 20.3 s | 7.4 s | 5.2 s |

- The two backs tie on dev and the learned one leads on val: part of the classical rules were written from dev's errors (89.6% → 86.2%), while the learned back is scored out of fold on dev too. The classical back is still ahead on linear text, which its rules were written for.
- Much of the app's difference comes from the front: with the same classical back, the YOLO front instead of the locator gives 87.3% (dev) and 80.4% (val), with 7 and 13 false accusations, because the locator misses printed warnings.
- The learned app is about 4× faster. Times are one process on the shared UFSC server under heavy load, all runs in the same session: compare the ratios, not the absolute values (the classical back alone measured ~11 s a photo on a quieter day).

To rerun it (all runs pinned to 48 cores; a run folder `data/evaluation/cmp_<RUN>/` gets the reports, logs, tables and charts):

```bash
RUN=20261130 REPS=1 reports/scripts/compare_pipelines.sh [dev|val|both]   # REPS>1: timings as mean ± sd
pixi run python reports/scripts/compare_pipelines.py --run 20261130      # tables and charts again
```

---

## ⚖️ ANVISA Rules

**`src/rules/`** implements the front-of-pack warning rules of RDC 429/2020 and IN 75/2020. It is pure logic: Open Food Facts data and, later, the nutrition table read from the back photo both go through `rules.anvisa.assess`.

**Annex XV** — the warning is required when the amount per 100 g or 100 ml of the food *as sold* is **greater than or equal to** the limit:

| Nutrient | Solids / semi-solids (per 100 g) | Liquids (per 100 ml) | Warning |
| :--- | :---: | :---: | :--- |
| Added sugars | 15 g | 7.5 g | ALTO EM AÇÚCAR ADICIONADO |
| Saturated fat | 6 g | 3 g | ALTO EM GORDURA SATURADA |
| Sodium | 600 mg | 300 mg | ALTO EM SÓDIO |

**Annex XVI** — foods where the warning is forbidden (`rules/exemptions.py`, mapped to OFF categories):
- *Forbidden*: milks, milk powder, olive and vegetable oils, salt, infant and enteral formulas, weight control foods, supplements, alcoholic beverages, additives (table sweeteners included), and others.
- *Conditional*: fruits, vegetables, cereals, nuts, seeds, flours, plain meat and fish, eggs, fermented milks and cheeses are exempt **unless** added ingredients bring added sugars or significant saturated fat / sodium. The data can't tell, so these come out as undecided when a limit is exceeded. Meat products, requeijão and peanut butter are not exempt (ANVISA Q&A 165, 166, 170).

Sources: [IN 75/2020](https://www.in.gov.br/en/web/dou/-/instrucao-normativa-in-n-75-de-8-de-outubro-de-2020-282071143), [ANVISA Q&A on nutrition labeling, 2nd ed.](https://www.gov.br/anvisa/pt-br/centraisdeconteudo/publicacoes/alimentos/perguntas-e-respostas-arquivos/rotulagem-nutricional_2a-edicao.pdf/@@display-file/file)

---

## 🔎 Back Pipeline (nutrition table)

**`src/vision/back/`** reads the nutrition table from a photo of the back of the package:

```
photo ─► locate ─► almost no text? ─────────────────────────────► NO_TABLE (no OCR)
         │
         └─► Tesseract ─► classify ─► old format? ────────────────► OLD_FORMAT (abstain)
                                    └─► RapidOCR ─► combine ─► classify ─► TABLE / LINEAR ─► values ─► rules.anvisa.assess
                                                                        └─► NO_TABLE / OLD_FORMAT (abstain)
```

- **Classify** (`classify.py`): what the photo shows, so only photos that can be checked against RDC 429/2020 are read and the others get an explicit answer instead of a guessed reading. `TABLE` / `LINEAR` (new format, read), `OLD_FORMAT` (RDC 360/2003, per portion only, no 100 g/ml column: can't be checked), `NO_TABLE`. Classical features: ruled row lines and character-shaped blobs before OCR; after OCR, positive evidence of each format in the text: new (100 g/ml header, *açúcares totais / adicionados* rows, *"Percentual de valores diários fornecidos pela porção"*), old (*"Quantidade por porção"*, *"dieta de 2.000 kcal ou 8.400 kJ"*). Without evidence either way the photo is read again with the learned OCR before deciding: the fast OCR reading little text isn't evidence of no table. A lone *100 g* only counts next to nutrition words (it is often the net weight).

- **Locate** (classical): estimate the text height, keep the ruled lines with morphological opening (kernels of 8× / 4× the text height, so any resolution works), take the connected group of lines with the most line pixels, deskew from the angle of the horizontal lines (Hough), and **dewarp** curved/creased tables: fit a cubic to each horizontal ruled line and remap so the lines become straight (text-line dewarping, applied to ruled lines). Tables with light text on a dark background are inverted.
- **OCR**: scale the text to ~30 px, adaptive binarization, erase the ruled lines, Tesseract `--psm 11` in Portuguese, with a timeout for pathological images.
- **Parse**: match each row on its distinctive word (*adicionados* / *adic*, *saturadas*, *sódio*) with fuzzy matching, take the number aligned with the `100 g` header when it is read, else the first number to the right of the label (the 100 g/ml column comes first). Tolerates OCR errors such as `(g)` read as `(9)`; handles side-by-side and linear-text layouts. In linear text, a label ending its line takes the first number of the next line when the nutrient's unit is written with it (`..., Açúcares adicionados` / `46 g (21 g, 42%) ...`); a value glued to its label is split off (`AçúcaresadicionadosOg`); `06` is read as 0.6 (integers have no leading zero).
- **Parts within their totals**: the total fat, total sugars and carbohydrates rows are read too. A whole-number saturated fat above the total fat, or added sugars above the total sugars (else the carbohydrates), lost its decimal comma: a tenth of it if that fits (`47` under 13 g of fat → 4.7), unknown otherwise. A value with decimals is kept (the total may be the misreading).
- **Refine**: when a label is found without a value, re-read just that row's value region as a single text line.
- **Learned OCR, combined** (`pipeline.ENGINE = "combined"`, default): RapidOCR (PaddleOCR models on ONNX Runtime, CPU) reads the located and dewarped **color** crop; each nutrient takes RapidOCR's value, or Tesseract's where RapidOCR has none. RapidOCR is more accurate when it reads a value, but its text detector misses isolated small cells such as a lone `0`, which Tesseract reads. Classical binarization helps Tesseract but makes RapidOCR worse (it is trained on photos), so each engine gets its own input.
- **Larger model for what is still unread** (`pipeline.FALLBACK_MODEL = "medium"`; **off by default since 2026-11-28**: on dev, no OCR cache, it took ~68% of the back's time for ~25 values; off, all three right 76.9% → 75.8% (abstaining counted wrong; 92.4% → 91.0% of known), mean time per photo 26.8 → 12.8 s, slowest 449 → 59 s, a 16-worker dev run 32 → 13 min): when a readable table still has a value unread after RapidOCR's small models and Tesseract, RapidOCR with PP-OCRv6's medium models reads the same crop and fills only the missing values (on 19% of dev photos; ~4.7× slower per call than the small models). Medium alone instead of small is no better (dev 90.2% vs 90.6%: they fail on different photos), as a fallback +9 products, none broken.
- **Fallbacks cost only where needed** (2026-11-15). The fallbacks (the medium model, the whole photo) made a dev run ~1.7× slower than without them, almost all of it in a few photos. Three changes, each measured with no OCR cache on all 946 dev products (8 workers):
  - `pipeline.FALLBACKS_AFTER_TURN`: on a photo OSD suggests turning, the turn is chosen on the first readings and only the orientation kept gets the fallbacks; orientations that tie before them still let them decide. Before, every orientation tried ran them, up to three medium-model calls per photo.
  - `pipeline.FALLBACK_ROWS`: the medium model reads only a strip around each row still missing a value, not the whole crop. Each strip is scaled as RapidOCR scales the whole crop, and the detector doesn't enlarge it to 736 px on the short side (`ocr.NATIVE`): enlarged, a 300 px strip took longer to detect than the whole crop. The whole crop is still read when a missing label wasn't found, or when the "não contém quantidades significativas" sentence is on the photo (a strip doesn't hold it whole).
  - `pipeline.ROW_EDGE`: a number touching a strip's top or bottom edge was cut from the neighboring row, and is dropped (words with letters stay: a label on slanted text can be as tall as its strip). On dev, a saturated fat of 1.6 g was read as `8` from such a fragment. Taller strips (`ROW_STRIP` 1.5 instead of 1.0) were tried and were worse: 2 right values lost instead of 1.

  | | Before | + fallbacks after the turn | + rows only | + edge guard |
  | :--- | ---: | ---: | ---: | ---: |
  | Wall time, dev (946 products) | 1439 s | 1303 s | 1248 s | 1306 s |
  | Slowest product | 124 s | 83 s | 88 s | 99 s |
  | E2E same verdict (493) | 80.7% | 80.7% | 80.7% | 80.5% |
  | E2E right when deciding | 84.0% | 84.0% | 84.0% | **84.2%** |
  | Back, all three right (726) | 90.36% | 90.36% | 90.36% | 90.22% |

  The guard adds 3 OCR calls in 3288: its run being slower than the one before it shows the run-to-run noise on the same machine (±4%). Against before, all three together are 9–13% faster. Values changed: 2 wrong values now unknown (a sodium of 0 for 736, which made a true violation compliant; a sodium of 3 for 67), 1 right value gained (saturated fat 0), 2 right values lost (saturated fat 0 on a turned photo; a sodium of 329 whose numbers sit above their label, cut by the strip), 1 value gained on a product whose label leaves it blank, and 2 turned photos read at another angle with the same values.
- **"Não contém quantidades significativas de …"**: nutrients listed in this sentence (RDC 429/2020 simplified tables) count as 0. Found by *signific* (often cut), with up to 250 characters of list after it (a simplified table lists up to nine nutrients, sodium last).

**Evaluation** against the ground truth (hand labels where they exist, see [LABELING.md](LABELING.md); Open Food Facts values otherwise):

```bash
pixi run eval --split dev [--hand-only] [--limit N] [--no-locate] [--no-preprocess] [--tag name] [--debug] [--ocr-cache] [--rapidocr-model small|medium]
```

`--ocr-cache` stores every OCR result (Tesseract words, RapidOCR lines with their four-corner boxes, Tesseract OSD) in `data/cache/back_ocr/<code>.json` and reuses it on later runs (`vision/common/cache.py`). A change to the rules after the OCR (parse, classify, combine, orientation choice) is then scored on the same reading without running the OCR again: on 50 dev products, 3 s instead of 113 s, with identical results. Bump `cache.VERSION` after changing anything before the OCR (locate, dewarp, preprocessing). Building the cache on the server and copying it here lets rule changes be measured on the whole dev set locally:

```bash
pixi run eval --split dev --hand-only --workers 32 --ocr-cache   # on the server
tar czf back_ocr_cache.tar.gz -C data/cache back_ocr             # bring this file back
tar xzf back_ocr_cache.tar.gz -C data/cache                      # locally
```

`--rapidocr-model medium` uses PP-OCRv6's medium detection and recognition models instead of the small ones (about 4.7× slower per RapidOCR call); its cache entries are kept apart from the small model's.

Results are saved to `data/evaluation/back_<split>_<timestamp>_<tag>/` (CSV + Markdown report). Symlinks in `data/evaluation/latest/` (`back_dev.csv`, `back_val.csv` and `.md` reports) always point to the most recent run for each split. Other tools (labeling server, confusion matrix) read from `latest/` by default; pass an explicit path to use a specific run.

Use `--debug` to save intermediate images and a JSON summary for every product to `data/debug/<code>/`. The output per product is:

| File | Contents |
| :--- | :--- |
| `01_original.jpg` | Original input image |
| `02_located_crop.jpg` | Crop after table location (before dewarp) |
| `03_line_masks.jpg` | Horizontal (red) + vertical (blue) line masks |
| `04_binarized.jpg` | Binarized image fed to Tesseract |
| `05_dewarped_crop.jpg` | Crop after deskew + dewarp |
| `06_ocr_tesseract.jpg` | Tesseract word bounding boxes |
| `07_ocr_rapidocr.jpg` | RapidOCR word bounding boxes |
| `08_parsed_values.jpg` | Nutrient labels + read values annotated (flagged high in red) |
| `summary.json` | Classification, features, parsed values, ANVISA warning flags, and evaluation comparison context |

Debug mode runs sequentially (no multiprocessing) for cleaner output. Combine with `--limit` to debug a few products quickly:

```bash
pixi run eval --split dev --hand-only --limit 5 --debug
```

Each metric counts only products whose true value or decision is known. Per nutrient: *label* (row found), *found* (value read), *correct* (within 5%), *decision* (same warning decision as the truth). Photos classified as not readable get no values (the pipeline abstains). The report has the photo type confusion matrix against the hand labels and the metrics on three subsets: all photos end-to-end, predicted readable, and **hand-labeled readable** (the unmasked score).

### History: validation score of 2026-11-12

Current numbers are in [Current results](#-current-results-classical-vs-learned-2026-11-30). All 399 val products labeled by hand (284 tables, 36 linear, 46 old format, 33 without a readable table), on the pinned 2026-10-18 snapshot, with the 2026-11-12 back pipeline (parser fixes, rotated photos, no nearby-row guesses; all decided on dev). Nothing was tuned on val, so this is the honest estimate:

| | 2026-11-04 | **2026-11-12** |
| :--- | ---: | ---: |
| **Readable photos with all three warning decisions right** | 71.6% | **71.8%** |
| Decision right: added sugars / saturated fat / sodium | 85.2% / 81.6% / 82.7% | 86.6% / 83.3% / 82.2% |
| When the pipeline says "readable": all three right | 73.3% | 73.2% |
| Photo type accuracy | 81.9% | 81.7% |
| Readable tables left without an answer | 2 of 282 | 2 of 284 |
| Old-format labels wrongly checked as tables | 17 of 46 | 18 of 46 |

The 2026-11-12 changes count an unread value as an error here (they turn guesses into unknowns), so the back's score barely moves; their effect shows in the verdicts below ("Whole system").

The learned OCR library made the difference: on the same photos, labels and code, `rapidocr_onnxruntime` 1.2.3 gave 57.1% (dev: 62.8%) and `rapidocr` 3.10 gives 71.6% (dev: 77.4%), +14.5 points. The gain is in reading values (added sugars read right: 62% → 81%); the old library's text detector merged neighboring cells into one number (`338 | 338` → `338338`). Old-format detection is still the weakest point.

Val is about 6 points below dev: the decisions made on dev errors fit dev better than new photos. Val also has far more old-format labels (12%, against 2% in dev), and old-format detection is what generalizes worst. Improvements are developed on dev; val is only for checking them at the end.

### History: hand-labeled dev photos (2026-11-18)

All 946 dev photos labeled by hand (818 tables, 28 linear, 51 old format, 49 without a readable table), same snapshot and environment as val. The 2026-11-18 run (`pixi run eval --split dev --hand-only`, no OCR cache) has this branch's changes (medium-model fallback, parser rules, faster fallbacks) **and** corrected labels: wrong values fixed, photos labeled "no table" re-checked, a few old-format tables labeled as new found in the error analysis ([ERROR_ANALYSIS.md](ERROR_ANALYSIS.md)). The two columns don't isolate the code's gain.

| | 2026-11-12 (929 labels) | **2026-11-18** (946 labels) |
| :--- | ---: | ---: |
| Photo type accuracy | 87.0% | **90.7%** |
| Readable tables wrongly rejected (no answer) | 52 of 837 | **10 of 818** |
| Old-format labels wrongly checked as tables | 4 of 15 | 9 of 51 |
| Readable photos with all three warning decisions right | 77.4% | **92.4%** |
| Decision right: added sugars / saturated fat / sodium | 88.2% / 84.1% / 80.4% | **96.3% / 96.3% / 94.4%** |
| Basis (100 g / 100 ml) read right | | 96.7% |

Linear text is still rarely recognized as such (1 of 28; 26 are read as tables, which is how their values get read anyway).

Photos with no format evidence even after both OCR engines are treated as old format (abstain).

The OFF-based figures below count unreadable photos (a quarter of them in the hand labels) and OFF errors as failures, so they understate the pipeline.

### Results (full dev set, 944 products, OFF ground truth)

Share of products whose warning decision matches for all three nutrients, each step added to the previous one:

| Step | All three | Δ |
| :--- | ---: | ---: |
| Raw Tesseract on the photo (no locate, no preprocessing)¹ | 12% | |
| + locate table, scale, binarize, erase lines¹ | 27% | +15 |
| + parser fixes (units read as digits, drifted values, header variants) | 31.3% | +4 |
| + column alignment with the `100 g` header | 30.6% | −0.7 (kept: neutral) |
| + re-read missing values row by row | 33.6% | +3.0 |
| + dewarping along the ruled lines | 35.8% | +2.2 |
| + values from the label's own row first | 36.5% | +0.7 |
| + learned OCR (RapidOCR) combined with Tesseract | **44.5%** | +8.0 |

¹ measured on 150 dev products.

Per nutrient (current): added sugars 63.6%, saturated fat 68.2%, sodium 69.8% correct decisions.

The combination rule was chosen on 300 dev products; on the other 644 it gives 42.6% vs 35.1% for Tesseract alone (+7.5), so it isn't fitted to the sample. On the 300: Tesseract 41%, RapidOCR alone 23%, combined 51%. When both engines read a value and agree, it is right 71–85% of the time, a confidence signal for later. Cost: two OCR engines per photo.

Tried and dropped (all on full dev, relative to the step they were tested on):

| Technique | Result | Why |
| :--- | :--- | :--- |
| Other Tesseract layouts (`psm 3/4/6/12`) | −8 to −18 pts | `psm 11` (sparse) handles table cells best |
| OCR row by row cut along the ruled lines | −15 pts | bent lines merge rows |
| Widening the box for cut-off labels | −2 pts | locating isn't the bottleneck |
| Illumination normalization (divide by background) | −0.3 pts | |
| Sauvola thresholding | −1.5 pts | |
| Normalization + Sauvola | +0.3 pts | within noise |
| CLAHE for glare | −6 pts | amplifies texture into false ink |
| Re-reading **every** value row by row | −9 to −21 pts | single-line reading is noisier than the sparse one |
| Text heights 24 / 40 / 50 px | −1 to −4 pts | 30 px is best |
| RapidOCR alone | −18 pts vs Tesseract (300 dev) | detector misses isolated small numbers (added sugars is often `0`) |
| RapidOCR on the binarized image | worse on samples | trained on photos, binarization merges digits |
| Engine preference per nutrient (Tesseract for sugars) | −1 pt vs RapidOCR-first | |

**Where errors come from** (per nutrient reading, dev): about 40% correct, 7–15% the label isn't found, 13–21% a wrong number is picked, and 23–39% the true value is never produced by the OCR. The last group (OCR misreading digits, decimal commas) is the main limit of Tesseract on these photos, and includes errors in the OFF values themselves: in a manual check of 12 disagreements, 3 were OFF errors and the photo was read correctly. That's why the ground truth is being corrected by hand.

---

## 🔖 Front Pipeline ("ALTO EM" warnings)

**`src/vision/front/`** answers: which of the three RDC 429/2020 warnings (*açúcar adicionado*, *gordura saturada*, *sódio*) does the front photo show? The warning has a fixed design (a black panel with a magnifier, "ALTO EM" and the nutrients, in one bold font), and two methods read it behind one function:

```python
from vision.front.warnings import read_front

result = read_front("front.jpg", method="yolo")  # or "locate", "ocr"
result.warnings   # {Nutrient.ADDED_SUGARS: True, Nutrient.SATURATED_FAT: False, ...}
result.boxes      # panels found by the detector ("yolo") or the locator ("locate")
```

```
"ocr"   photo ─► RapidOCR (whole photo) ─► "ALTO EM" anchor ─► lines near it, same text size ─► nutrient words
"yolo"  photo ─► YOLO (panel boxes) ─► crop + margin, upscale ─► RapidOCR (crop) ─► nutrient words
"locate" photo ─► thresholds + contours (2 panel candidates) ─► crop, shrunk to 1/3 ─► RapidOCR ─► purity ─► nutrient words
```

- **OCR** (`warnings.py`): RapidOCR reads the whole photo; a line reading "ALTO EM" (fuzzy) is the anchor, and the lines near it with about its text height are the panel (ingredients and claims elsewhere are in other sizes). Each nutrient is any word of its phrase (*adicionad* / *açúcar*, *saturad* / *gordura*, *sódio*), matched with tolerance for OCR errors (similarity ≥ 0.8). Panels with Spanish words (*grasa*, *azúcares*, *calorías*: imported products with the Spanish warning) don't count.
- **YOLO + OCR** (`detector.py` + `warnings.py`): a YOLO26 nano detector, trained on the hand-drawn panel boxes, finds the panels (one class; one box per panel, not per nutrient); RapidOCR reads each crop (15% margin, short side scaled up to ≥ 480 px), and the nutrients are matched in the crops' text. Inside a detected panel the only words are "ALTO EM" and the nutrients, so the match is looser (similarity ≥ 0.7) and "ALTO EM" doesn't have to be read. The detector runs on ONNX Runtime (already used by the OCR), so the default environment runs it; ultralytics and torch are only needed to train it.
- **Locator + OCR** (`locate.py` + `warnings.py`, no trained model; the app's front with the classical back): the panel's fixed design is found with thresholds and contours. Brightness is stretched to the photo's range and thresholded at five levels; a candidate is a white or dark component whose hull is close to a rectangle of panel shape (any rotation, vertical panels too), with letter-sized components of the other tone inside; a white cell and a dark block side by side are merged. The 2 best candidates are cropped (as for YOLO), shrunk to a third and read by RapidOCR without its detector's upscaling (`small_native`). A crop counts only if at least half its letters are panel words (*alto*, *em*, *açúcar*, *adicionado*, *gordura*, *saturada*, *sódio*; plurals and digits don't count): the "purity" rule, which drops nutrition tables and claims.

Why a detector, against the classical-first rule of the project: most of the whole-photo OCR's misses are panels where "ALTO EM" isn't read (small or tilted panels; RapidOCR shrinks photos to 2,000 px on the long side, so a small panel's text gets too small), and a crop of the panel at full resolution fixes that. The panel has a fixed design and its boxes were cheap to label (268 products), the best case for a detector. A classical locator was added afterwards as that comparison (results below): it gets close at a fraction of the whole-photo OCR's time, but misses more panels than the detector.

**Evaluation** against the front hand labels (see [LABELING.md](LABELING.md), section 3b): scores count the photos labeled "front of the package" (`ok`), whatever they show (no masking); photos whose warning can't be read (`unreadable`) are reported apart, and photos that aren't the front are left out.

```bash
pixi run eval-front --split dev [--method ocr|yolo|locate] [--workers 32] [--limit N] [--no-cache]
```

Results go to `data/evaluation/front_<split>_<timestamp>_<tag>/` (CSV per product + Markdown report), linked from `data/evaluation/latest/front_<split>.{csv,md}` (`front_<split>_yolo.*` for YOLO). The OCR lines are cached in `data/cache/front_ocr/` and the detector boxes + crop lines in `data/cache/front_yolo/`, so rule variants are scored on the same reading; `--no-cache` reruns them (to time them). The YOLO report adds the detector's box metrics (IoU 0.5 against the labeled boxes), and every report the time per photo.

**Training the detector** (GPU; the `detector` environment, Linux only, has ultralytics + torch with CUDA, several GB):

```bash
pixi run -e detector train-detector                         # 5 cross-validation folds + the final model
pixi run -e detector train-detector --folds all --install   # final model only → models/front_detector.onnx
```

Only dev photos train it (494 labeled the front, 134 with panels; photos without panels are negatives). To score it on dev without testing on training photos, dev is split in 5 folds by an MD5 hash of the barcode: fold *k*'s model trains on the other four and predicts fold *k*, so every dev photo is scored by a model that didn't see it (`--cv-tag` in the evaluation). No model selection on held-out photos: each model trains a fixed 100 epochs (YOLO26n from COCO weights, `imgsz=1024`, batch 16, seed 0, no horizontal flips since mirrored text doesn't occur, ±10° rotation) and keeps the last weights. The final model trains the same way on all of dev and is the one scored on val. A model takes ~10 min on one H100 of the UFSC server; the ONNX file is 9.6 MB. The weights aren't in git yet (the trained model is on the server, `~/privado/visao-computacional/data/detector/yolo26n_1024/all.onnx`): retrain with the command above, or copy that file to `models/front_detector.onnx`. Training isn't bit-exact (images cached in RAM), so a retrained model can differ by a photo or two.

### Final score: validation set (held out, hand-labeled)

391 val photos labeled by hand (386 the front, 5 with an unreadable warning; 127 show a warning). Everything was decided on dev; val was run once per method, at the end:

| | OCR | YOLO + OCR |
| :--- | ---: | ---: |
| **All three warnings right** | **93.3%** | **97.7%** |
| Photos with a warning: all three right | 81.9% | 94.5% |
| Added sugars: precision / recall / F1 | 92.7 / 92.7 / 92.7% | 98.7 / 95.1 / 96.9% |
| Saturated fat: precision / recall / F1 | 93.7 / 84.3 / 88.7% | 98.6 / 97.1 / 97.8% |
| Sodium: precision / recall / F1 | 93.8 / 78.9 / 85.7% | 100.0 / 89.5 / 94.4% |
| Any warning: precision / recall | 97.3 / 86.6% | 98.4 / 94.5% |
| Time per photo, median (mean) | 5.05 s (5.27 s) | 0.39 s (1.38 s) |
| Detector: AP@0.5 / box recall / box precision | | 94.2 / 93.4 / 92.7% |

Times: one process, ONNX Runtime on one thread, CPU, on the shared server (load far above its cores, so absolute numbers are pessimistic; the two methods ran one after the other). YOLO + OCR is faster because RapidOCR reads only the small crops: photos without a panel cost only the detection (~0.35 s), a photo with a panel ~3 s.

The OCR method loses 3.2 points from dev to val (96.5% → 93.3%), YOLO + OCR none (97.6% → 97.7%): the OCR rules were fitted to dev's errors. On val, 14 of the OCR's 26 errors are panels where "ALTO EM" isn't read, 3 miss a nutrient next to a read anchor, and 9 add a nutrient (3 of them on photos labeled without a warning). YOLO + OCR's 9 val errors: 3 panels not detected, 4 detected but misread (a 43 × 38 px panel, a thin 311 × 36 one, a vertical one), and 2 nutrients found on panels labeled without a warning (partly visible panels).

### Results on dev (cross-validation)

490 dev photos labeled the front, 4 unreadable; 130 show a warning. YOLO + OCR on dev is the out-of-fold prediction (each photo scored by the model that didn't train on it). With the folds retrained on 2026-11-28, YOLO + OCR scores 98.8% on dev; the tables below are from the first folds.

| | OCR | YOLO + OCR |
| :--- | ---: | ---: |
| **All three warnings right** | **96.5%** | **97.6%** |
| Photos with a warning: all three right | 88.5% | 92.3% |
| Added sugars: precision / recall / F1 | 97.4 / 90.4 / 93.8% | 100.0 / 94.0 / 96.9% |
| Saturated fat: precision / recall / F1 | 97.0 / 94.1 / 95.5% | 96.9 / 92.6 / 94.7% |
| Sodium: precision / recall / F1 | 95.7 / 95.7 / 95.7% | 100.0 / 87.0 / 93.0% |
| Any warning: precision / recall | 98.3 / 91.5% | 98.4 / 93.8% |
| Time per photo, median (mean) | 6.41 s (6.85 s) | 0.44 s (1.33 s) |

Detector, out of fold (494 photos, 134 labeled boxes; ultralytics' mAP@0.5 per held-out fold: 0.96 / 0.98 / 0.99 / 0.99 / 0.96):

| Score ≥ | AP@0.5 | Box recall | Box precision | Photos with a panel: found | Photos without: a box |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 95.3% | 95.5% | 85.9% | 96.3% | 3.3% |
| **0.1** (used) | 95.3% | 94.8% | 92.0% | 95.5% | 1.4% |
| 0.25 | 95.3% | 94.0% | 96.2% | 94.8% | 0.8% |
| 0.5 | 95.3% | 93.3% | 99.2% | 93.3% | 0.3% |

**Classical locator** (dev, `--method locate`; on val: **93.6%**, against 93.3% for the whole-photo OCR and 97.7% for YOLO + OCR). Variants: `locate` the crops alone (the app's), `locate+ocr` also the whole-photo OCR (a warning found by either). Box recall at IoU 0.5: 77% (the detector 95%); candidates on 76% of photos without a panel (the purity rule makes them harmless).

| | All three right | Photos with a warning | Time per photo, median |
| :--- | ---: | ---: | ---: |
| `locate`, 6 crops, full size, default engine | 95.7% | | 12.7 s |
| `locate`, 2 crops, full size, default engine | 94.9% | | 6.7 s |
| `locate`, 2 crops, full size, `small_native` | 95.1% | 82.3% | 2.13 s |
| `locate`, crops at 1/2 | 95.1% | 82.3% | 0.69 s |
| **`locate`, crops at 1/3** (used) | **94.9%** | **82.3%** | **0.45 s** |
| `locate`, crops at 1/4 | 94.5% | 81.5% | 0.36 s |
| `locate+ocr`, crops 1/3, whole photo at 1 / 1/2 / 1/3 / 1/4 | 96.9 / 97.1 / 95.9 / 95.5% | | + 10.9 / 4.2 / 1.5 / 0.9 s |

RapidOCR's detector enlarges inputs to ≥ 736 px on the short side, so shrinking only saves time with `small_native`; the recognizer reads each line at a fixed height, so the whole photo gains less from shrinking than the crops. The locator's misses are tiny or thin panels, curved packages and vertical panels; with whole-photo OCR at 1/3 it misses 10 of the 130 panel photos instead of 21. End to end (classical back, dev), 18 of the 22 compliant products called non-compliant are panels the locator missed.

**OCR rules**, each added to the previous one (dev):

| Rule | All three | Δ | Any warning P / R |
| :--- | ---: | ---: | :--- |
| Baseline: anchor + panel, distinctive word per nutrient, reach 10 heights, height ratio 0.6–1.6 | 95.7% | | 98.3 / 91.5% |
| + any word of the phrase (*gordura* read without *saturada*) | 95.7% | 0 | 97.5 / 91.5% |
| + reach 14 heights, height ratio 0.5–2.0 (horizontal panels, perspective) | 96.3% | +0.6 | 97.5 / 91.5% |
| + Spanish panels (by their words) don't count | **96.5%** | +0.2 | 98.3 / 91.5% |

**YOLO + OCR settings** (dev, all three right; the chosen settings give 97.6%):

| Setting | All three | Note |
| :--- | ---: | :--- |
| Box score ≥ 0.05 / **0.1** / 0.25 / 0.5 | 97.8 / **97.6** / 97.6 / 97.6% | 0.05: +1 photo for 14% false boxes (an OCR call each) |
| Match similarity in crops 0.8 / **0.7** / 0.6 | 97.3 / **97.6** / 82.2% | 0.7 reads *CATURA*, *ADICUCNADO*; 0.6 matches almost anything |
| Crop margin 0.05 / **0.15** / 0.3 | 97.6 / **97.6** / 97.8% | within noise (1 photo) |
| Crop short side: no upscale / **480** / 960 px | 97.3 / **97.6** / 97.1% | within noise |
| Detector at `imgsz` 640 instead of **1024** | 97.6% | AP@0.5 94.8 vs 95.3%, more false boxes (4.4% vs 1.4% of photos without a panel); detection 0.14 s vs 0.39 s |

Tried and dropped:

| Technique | Result (dev, all three right) | Why |
| :--- | :--- | :--- |
| Reject "ALTO EN" as an anchor (Spanish warning) | 96.3% → 96.1% | the OCR reads the real "ALTO EM" as *ALTOEN* (2 warnings lost, 1 Spanish one avoided); replaced by Spanish words in the panel |
| Nutrient words anywhere on a photo with an anchor | 90.6% | ingredients and claims: sodium precision 56% |
| YOLO crops: count only crops where "ALTO EM" is read | 97.6% → 96.1% | the anchor is misread more often than the nutrients |
| YOLO + OCR **or** whole-photo OCR (union) | 97.8% (+0.2) on dev, 96.4% on val (−1.3) | costs both methods and adds the OCR's false positives (val was only scored, not used to drop it) |

**Where errors remain** (YOLO + OCR, dev, 12 photos): 5 panels not detected (2 of them vertical, one 64 × 17 px), 5 detected but misread by the OCR (*PALTOEM* alone, *ANMSUAR*, *SÓO1O*), and 2 false positives (one on a partly visible panel the hand label marks without a warning).

---

## 🤖 Learned Back Pipeline (back-ml)

**`src/vision/back_ml/`** is a second way to read the back photo, with models trained on the dev hand labels, next to the classical pipeline. The plan, the reasons and the phases are in [ML_PIPELINE_PLAN.md](ML_PIPELINE_PLAN.md). Why: the right number is usually among the OCR's (≈92% of non-zero labeled values appear in one small RapidOCR pass on dev), and most of the classical pipeline's errors are picking the wrong one (row, column) on curved or offset tables, rules that fit dev better than val.

The two back pipelines are independent: each runs alone (`--back classical|ml`, `APP_BACK_METHOD`), and neither imports the other. What they share, and the front pipeline uses too, is in **`src/vision/common/`**: the RapidOCR engine and its words (`ocr.py`), OCR text and numbers (`text.py`), the nutrition-table text rules, i.e. label words, value limits and the "não contém" sentence (`nutrition.py`, so a change there moves both pipelines), the result types (`result.py`), rotation and the OCR cache. Only the hybrid (`vision/back_ml/hybrid.py`) combines the two results; `tests/test_boundaries.py` fails if a pipeline starts loading another.

```
photo ─► photo-type classifier (YOLO-cls) ─► old format / no table: abstain
      ─► field detector (YOLO): table · '100 g' header · each value's cell · "não contém" sentence
         (turned when nothing is found upright; again on the table's crop)
      ─► RapidOCR recognition of each cell ─► number; the row's label, left of it, must be the nutrient's
      ─► BackResult (same as read_back) ─► rules.anvisa.assess
```

- **Training boxes without drawing them all** (`pixi run back-boxes`, `training/autobox.py`): RapidOCR reads the whole photo with a box per word, and each hand-labeled value is matched with the number on its label's line, right of it (first column first). Values found only with a wider band (a bottom row shifted above its label), or with another number closer to the line, are marked ambiguous. Ambiguous and incomplete photos are checked by hand in the labeling tool (`/back-boxes`, [LABELING.md](LABELING.md) 3c); checked boxes go to `labels/back_boxes/` and replace the automatic ones. Only complete photos train the detector (a value without its box would teach "no cell here"); old-format and no-table photos are negatives. On 40 dev photos with the small model, 84% of the readable ones came out complete.
- **Training** (`src/training/back_detector.py`, `back_classifier.py`, environment `detector`): the front detector's protocol. Dev only; 5 folds by barcode for out-of-fold scores, plus a final model on all of dev for val; fixed epochs, last weights, no selection on held-out photos. The detector trains on each photo and on its table's crop (YOLO26n, `imgsz` 1280, no flips, mosaic 0.5 closed for the last 30 epochs); the classifier on letterboxed photos (YOLO26n-cls, 640, rare classes repeated). Models are exported to ONNX and run on ONNX Runtime (CPU), ~1 s per photo.
- **Hybrid** (`--back hybrid`, `vision/back_ml/hybrid.py`): both pipelines read the photo; a value both read the same is kept, one only one read is taken, and a disagreement gives an unknown value (inconclusive) by default (`--value-rule`); either pipeline seeing an old-format table abstains (`--type-rule`).
- **Evaluation**: `pixi run eval ... --back ml|hybrid --cv-tag <detector tag> [--cls-cv-tag <classifier tag>]` reads each dev product with the fold model that didn't see it; `pixi run eval-e2e ... --back-method ml|hybrid --back-cv-tag <tag>` does the same end to end. Without `--cv-tag` the installed models (`models/back_detector.onnx`, `models/back_classifier.onnx`) are used, which trained on dev: in-sample. Results link to `data/evaluation/latest/back_<split>_<method>.*` and `e2e_<split>_<method>.*`.
- **Using the detector better** (`vision/back_ml/pipeline.py`, all measured on dev out of fold, then on val once). The first version read the values it found as precisely as the classical pipeline but found fewer: most lost values had a cell the detector saw only weakly, only on the table's crop or only on the photo, or only in another orientation. Without retraining:
  - `FILL`: a field the table-crop pass lacks is taken from the photo pass.
  - `FALLBACK_SCORE = 0.01`: a value still without a cell takes its best candidate down to that score (the "não contém" sentence still wins over these weak cells).
  - `FALLBACK_PASSES = ("tables", "tiles")`: for the values still missing, the detector runs again on a crop of every table box and on 2×2 overlapping tiles of the photo. Off by default: about one more detector run a photo (2.2 → 3.3 on average) for +2 to +3 points.
  - `SENTENCE_WINS`: the "não contém" sentence's zero beats every cell of a nutrient it lists, as in the classical pipeline.
  - `TURN_ALL`: the photo is read in every orientation and the best reading kept.
  - `OLD_FORMAT_MIN = 0.9`: the classifier's "old format" wins only at that probability.

  | Dev, out of fold, all three decisions right | |
  | :--- | ---: |
  | First version | 82.4% |
  | + weak cells for missing values (`FILL`, fallback) | 85.8% |
  | + extra passes (table crops, tiles) | 87.8% |
  | + sentence wins, every turn, old format at 0.9 | 89.9% |

  On val, the same changes take the learned back from 83.0% to 90.1% (87.2% without the extra passes).
- **What limits it is the data**: in the first version the detector found every cell on 90% of the regular tables but on 46% of the linear-text labels (about 77 per training fold), and its cell recall falls from 97% on tables tilted under 3° to 79% at 6–10°. 70% of the missed cells have no detection at all at their place, even at score 0.01. In-sample mAP50-95 is 0.90 against 0.67–0.71 held out. Larger detectors (YOLO26s, YOLO26m), stronger augmentation (rotation up to 12°, shear, perspective: 89.7%) and repeating the hard photos (89.3%) didn't beat the current model (89.9%); two detectors combined reach 91.4% but double the detection time. The next step is more data, such as the 1,223 unlabeled products.
- **App**: `APP_BACK_METHOD=ml|hybrid` uses the learned (or hybrid) back, and then the YOLO front (default: the classical back with the locator front). Results: [Current results](#-current-results-classical-vs-learned-2026-11-30).

---

## ✅ Whole system: photos → verdict (the app)

The app (`web/`, see its README) runs the back pipeline, the rules and the front pipeline on a pair of photos and gives a verdict: compliant, inconclusive or non-compliant. The front follows the back: the classical back (default) reads the front with the classical locator, so that app uses no model trained by us; `APP_BACK_METHOD=ml` (or `hybrid`) reads it with YOLO + OCR; `APP_FRONT_METHOD=locate|ocr|yolo` forces one. `pixi run eval-e2e --split dev` compares the verdict with the one the hand labels of both sides give (same rules, same `summarize()`), on every product with both sides labeled.

Current numbers for both apps: [Current results](#-current-results-classical-vs-learned-2026-11-30). The rest of this section is the history of the classical back with the YOLO front.

Dev, 493 products (2026-11-18, local, 8 workers, no OCR cache, 680 s):

| Labels \ App | compliant | inconclusive | non-compliant |
| :--- | ---: | ---: | ---: |
| **compliant** (339) | **309** | 25 | 5 |
| **inconclusive** (100) | 44 | **49** | 7 |
| **non-compliant** (54) | 2 | 2 | **50** |

- Same verdict as the labels: **82.8%** (2026-11-12: 72.3%); when the app decides (not inconclusive, 417 products): **86.1%** (80.6%).
- Violations: 50 of 54 caught (92.6%), 2 called compliant.
- False accusations: 5 of 339 compliant products (1.5%) called non-compliant; of the app's 62 "non-compliant" answers, 50 are right (81%).
- Truly inconclusive products called compliant: 44 of 100. 34 are hand labels with values but no basis (25) or a blank value (10): the label can't decide while the app reads the table. 10 are photos labeled "no table" (7) or old format (3) that the app read as a table. [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) explains each false positive and negative of 2026-11-15.

The history below was measured on 2026-11-12's code and labels.

**The false accusations come from the back.** Of the first run's 21, 20 were back misreadings (the front warnings were read right) and 1 a missed front warning. Their causes: values from the wrong column or row (%VD or per portion, ~9), physically impossible values (477 g of saturated fat per 100 g, 411,415 mg of sodium, ~6), thousands read as decimals ("1.180 mg" as 1.18, 2), values not read (~3). Two parser fixes, measured on dev:

| Change | Back: all three right | E2E: same verdict | False accusations | Violations caught |
| :--- | ---: | ---: | ---: | ---: |
| Before | 77.4% | 72.1% | 21 | 48 / 59 |
| + "1.180" read as 1180 (dot + three digits = thousands); amounts above 100 g or 40,000 mg of sodium per 100 g/ml dropped (another row, or unknown) | 77.6% | **72.5%** | **18** | 47 / 59 |
| + photos on their side or upside down turned (Tesseract OSD on the whole photo, OSD's angle applied directly) | 79.5% | 73.3% | 12 | 47 / 59 |
| + a turn kept only if the photo reads better turned (OSD, or 90/270 when most text lines are taller than wide) | **79.6%** | **73.7%** | 13 | 47 / 59 |
| + no values from beyond the label's row (nearby rows, nearest number, row re-read): unknown instead (inconclusive) | 77.7% | 72.3% | **7** | 47 / 59 |

Of the 20 readings it changed on dev, 5 are thousands fixed and 15 impossible values dropped; 3 false accusations went (2 now right, 1 inconclusive), none appeared. Fewer than the ~8 expected: %VD values such as 100, 90 or 60 are physically possible and pass the limit, and some dropped values were replaced by another wrong row. The violation lost had been "caught" by an impossible reading (359 g of sugar). A closer look at the 17 that came from the back: 7 were tables photographed on their side (the parser took the nutrients as a row and the numbers of another row), ~5 were values Tesseract filled in where RapidOCR read none ("3,2" as "32;"), 1–2 a sentence "não contém quantidades significativas" read as a table row, and only a few the per-portion or %VD column. Turning rotated photos (vision/back/orient.py) fixed 6 of the 7. Applied directly, OSD also turned 2 upright photos upside down (180 degrees, confidence up to 4.6); with every turn checked by the reading, 15 dev products read better and none worse. The sentence now wins over a number read on or below its first line (its own text), while a table row above it still wins as before.

**Where the values come from.** Recorded per value (`<nutrient>_source` in the back CSV), on readable dev photos: the label's own row is right 90–95% of the time (RapidOCR and Tesseract alike: Tesseract's 224 values gave 214 right decisions and 10 wrong, so its fallback stays), the "não contém" sentence 97–100%, but the rules beyond the row only 12–36%: the `100 g` column on nearby rows, the nearest number, and the row-by-row re-read. Those caused 6 of the 13 remaining false accusations, and their "right" decisions were mostly a wrong value on the right side of the limit. Turned off (`parse.NEARBY_ROWS`, `pipeline.REFINE`), measured end to end: false accusations 13 → 7, violations caught unchanged (and one fewer called compliant), 13 more compliant products answered inconclusive, and the reading ~25% faster. The back's "all three right" drops (79.6 → 77.7%) because it counts an unknown value as wrong; the verdict, which says "inconclusive" for it, is what the app shows.

**Val** (held out, once, 2026-11-12), 391 products with both sides labeled:

| Labels \ App | compliant | inconclusive | non-compliant |
| :--- | ---: | ---: | ---: |
| **compliant** (271) | **188** | 67 | 16 |
| **inconclusive** (89) | 7 | **74** | 8 |
| **non-compliant** (31) | 3 | 8 | **20** |

- Same verdict as the labels: **72.1%**; when the app decides (242 products): **86.0%** right.
- Violations: 20 of 31 caught (64.5%), 3 called compliant.
- False accusations: 16 of 271 compliant products (5.9%), more than on dev (2.3%); of the app's 44 "non-compliant" answers, 20 are right (45%). The changes that cut them on dev were chosen from dev's errors, and val's photos have other ones: they are the next thing to look at, on dev.
- More compliant products come out inconclusive than on dev (25% vs 19%), and far fewer truly inconclusive ones (old-format tables) come out compliant (7 of 89 vs 53 of 126 on dev).

## 📊 Dataset Details

The dataset files are stored in Apache Parquet format:

| Split | Filename | Approximate Size | Description |
| :--- | :--- | :--- | :--- |
| **Food** | `food.parquet` | ~7.89 GB | Complete food product catalogue including labels, ingredients, nutriscore, and packaging data |
| **Beauty** | `beauty.parquet` | ~61.4 MB | Personal care and beauty products dataset |

---

## 🧹 Code Formatting

This project uses [black](https://github.com/psf/black) for code formatting, enforced via a pre-commit hook. Running `make setup-dev` installs and registers it automatically.

Before committing, run black across all files to avoid the hook aborting your commit:

```bash
pre-commit run --all-files
git add .
git commit -m "your message"
```