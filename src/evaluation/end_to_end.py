"""Evaluate the whole system as the app runs it: front and back photos →
verdict (compliant / inconclusive / non-compliant), against the verdict the
hand labels give.

The truth for each product: the back hand label (values per 100 g/ml; basis
from the package quantity when it wasn't marked, as in evaluation/back.py)
→ required warnings by the rules, the front hand label → printed warnings,
and the app's own summarize() → verdict. Products need labels on both
sides; fronts labeled "not the front" are left out, "unreadable" ones give
an unknown front (inconclusive truth).

    python src/evaluation/end_to_end.py --split dev [--limit 100]
        [--front-method locate|yolo|ocr] [--tag name] [--workers 32]
        [--back-method classical|ml|hybrid] [--back-cv-tag TAG]
        [--back-cls-cv-tag TAG] [--front-cv-tag TAG]

--back-method picks the back pipeline (the app's APP_BACK_METHOD); the front
follows it as in the app (classical: the classical locator + OCR of its
crops; ml, hybrid: YOLO + OCR) unless
--front-method forces one. With
--back-cv-tag, each dev product is read by the learned back models of the
fold that didn't train on it (see evaluation/back.py --cv-tag); with
--front-cv-tag, by the front detector's (data/detector/<tag>/fold<k>.onnx,
see evaluation/front.py --cv-tag).

Writes a CSV per product and a Markdown report to
data/evaluation/e2e_<split>_<timestamp>_<tag>/, linked from
data/evaluation/latest/e2e_<split>.{csv,md}.
"""

import argparse
import ast
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

# One OCR thread per process; parallelism comes from the pool.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
os.environ.setdefault("ORT_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "web"))

import pandas as pd
from tqdm import tqdm

from app import pipeline
from labeling.labels import load_labels, truth_facts
from rules.anvisa import Exemption, Nutrient, assess
from utils.constants import (
    DATA_DIR,
    FILTER_PAIRS_OUTPUT_FILE,
    FRONT_LABELS_DIR,
    IMAGES_OUTPUT_DIR,
)
from utils.logger import Logger
from vision.back import pipeline as back_pipeline
from vision.common.ocr import fetch_models

log = Logger("eval e2e")

EVAL_DIR = DATA_DIR / "evaluation"
VERDICTS = ["compliant", "inconclusive", "non_compliant"]


def true_readings(product, back_labels, front_label):
    facts, source = truth_facts(product, back_labels)
    if facts is None:
        required = {n.value: None for n in Nutrient}
        photo_type = source  # "old_format" or "no_table"
    else:
        assessment = assess(facts, Exemption.NONE)
        required = {
            n.value: None if n in assessment.unknown else n in assessment.required
            for n in Nutrient
        }
        photo_type = "table"
    readable_front = front_label["status"] == "ok"
    found = {
        n.value: bool(front_label[n.value]) if readable_front else None
        for n in Nutrient
    }
    return pipeline.Readings({}, required, found, photo_type, {})


def ml_setting(text):
    """'NAME=VALUE' → (NAME, value) for --set: a constant of
    vision/back_ml/pipeline.py; VALUE as a Python literal, else the string."""
    from vision.back_ml import pipeline as ml_pipeline

    name, _, value = text.partition("=")
    if not name.isupper() or not hasattr(ml_pipeline, name):
        raise argparse.ArgumentTypeError(f"no back_ml pipeline constant {name!r}")
    try:
        value = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        pass
    return name, value


def evaluate_product(args):
    product, back_labels, front_label, options = args
    code = product.code
    if options.ml_settings:
        from vision.back_ml import pipeline as ml_pipeline

        for name, value in options.ml_settings.items():
            setattr(ml_pipeline, name, value)
    if options.back_cv_tag:
        from vision.back_ml.models import fold_models

        detector, classifier = fold_models(
            code, options.back_cv_tag, options.back_cls_cv_tag
        )
        # No classifier folds: none (the installed one trained on dev).
        pipeline.BACK_ML_MODELS = (detector, classifier or False)
    if options.front_cv_tag:
        from vision.common.detector import fold_of
        from vision.front.detector import DETECTOR_DIR

        pipeline.FRONT_MODEL = (
            DETECTOR_DIR / options.front_cv_tag / f"fold{fold_of(code)}.onnx"
        )
    truth, _ = pipeline.summarize(true_readings(product, back_labels, front_label))
    row = {"code": code, "truth": truth, "error": None}
    start = time.perf_counter()
    try:
        result = pipeline.analyze(
            IMAGES_OUTPUT_DIR / "front" / f"{code}.jpg",
            IMAGES_OUTPUT_DIR / "nutrition" / f"{code}.jpg",
        )
    except Exception as error:
        row["error"] = repr(error)
        return row
    row["seconds"] = time.perf_counter() - start
    row["verdict"] = result["verdict"]
    row["reason"] = result["reasons"][0]
    row["back_photo_type"] = result["back_photo_type"]
    for n in pipeline.NUTRIENTS:
        row[f"required_{n}"] = result["required_warnings"][n]
        row[f"found_{n}"] = result["found_warnings"][n]
    return row


def report(results, args, elapsed):
    done = results[results.error.isna()]
    matrix = pd.crosstab(done.truth, done.verdict).reindex(
        index=VERDICTS, columns=VERDICTS, fill_value=0
    )
    same = (done.truth == done.verdict).mean()
    decided = done[done.verdict != "inconclusive"]
    lines = [
        "# End-to-end Evaluation Report",
        "",
        f"**Run:** {datetime.now():%Y-%m-%d %H:%M} | **Split:** `{args.split}` | "
        f"**Front:** `{pipeline.front_method()}`"
        f"{f' (folds `{args.front_cv_tag}`)' if args.front_cv_tag else ''} | "
        f"**Back:** `{pipeline.back_method()}`"
        f"{f' (folds `{args.back_cv_tag}`)' if args.back_cv_tag else ''} | "
        f"**Products:** {len(results)} | "
        f"**Errors:** {results.error.notna().sum()} | **Time:** {elapsed:.0f} s "
        f"(median {done.seconds.median():.1f} s per product, one process)",
        "",
        f"**Same verdict as the hand labels:** **{same:.1%}** ({len(done)} products)",
        "",
        f"When the app decides (not inconclusive, {len(decided)} products): "
        f"{(decided.truth == decided.verdict).mean():.1%} right.",
        "",
        "| Labels \\ App | " + " | ".join(VERDICTS) + " |",
        "| :--- | " + " | ".join("---:" for _ in VERDICTS) + " |",
    ]
    for truth in VERDICTS:
        cells = [str(matrix.loc[truth, verdict]) for verdict in VERDICTS]
        lines.append(f"| **{truth}** | " + " | ".join(cells) + " |")
    for truth in ("non_compliant", "compliant"):
        rows = done[done.truth == truth]
        if len(rows):
            hit = (rows.verdict == truth).mean()
            lines += [
                "",
                f"Truly {truth}: app says {truth} on {hit:.1%} ({len(rows)}).",
            ]
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", default="dev", choices=["dev", "val"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--front-method", choices=["locate", "yolo", "ocr"], default=None
    )
    parser.add_argument("--tag", default="app")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument(
        "--back-method", choices=["classical", "ml", "hybrid"], default=None
    )
    parser.add_argument("--back-cv-tag", default=None)
    parser.add_argument("--back-cls-cv-tag", default=None)
    parser.add_argument("--front-cv-tag", default=None)
    parser.add_argument(
        "--set",
        dest="ml_settings",
        type=ml_setting,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a constant of vision/back_ml/pipeline.py, e.g. LABEL_CHECK=False",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.front_method:
        # Read by pipeline.front_method() in each worker.
        os.environ["APP_FRONT_METHOD"] = args.front_method
    if args.back_method:
        os.environ["APP_BACK_METHOD"] = args.back_method
    options = SimpleNamespace(
        back_cv_tag=args.back_cv_tag,
        back_cls_cv_tag=args.back_cls_cv_tag,
        front_cv_tag=args.front_cv_tag,
        ml_settings=dict(args.ml_settings),
    )
    products = pd.read_parquet(FILTER_PAIRS_OUTPUT_FILE)
    products = products[products.split == args.split]
    back_labels = load_labels()
    front_labels = load_labels(FRONT_LABELS_DIR)
    # Plain objects: pool workers need picklable rows.
    rows = [SimpleNamespace(**row) for row in products.to_dict("records")]
    tasks = [
        (row, back_labels, front_labels[row.code], options)
        for row in rows
        if row.code in back_labels
        and row.code in front_labels
        and front_labels[row.code]["status"] != "not_front"
    ]
    if args.limit:
        tasks = pd.Series(tasks).sample(min(args.limit, len(tasks)), random_state=0)
        tasks = list(tasks)
    log.info(f"{len(tasks)} {args.split} products with both photos labeled")

    # RapidOCR loads its models on first use, downloading them: once here,
    # not in every worker at once (vision/common/ocr.py, fetch_models).
    models = {back_pipeline.RAPIDOCR_MODEL, back_pipeline.FALLBACK_MODEL} - {None}
    with ProcessPoolExecutor(1) as pool:
        for model in sorted(models):
            pool.submit(fetch_models, model).result()

    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        mapped = pool.map(evaluate_product, tasks, chunksize=2)
        results = pd.DataFrame(list(tqdm(mapped, total=len(tasks), unit="product")))
    elapsed = time.perf_counter() - start

    run_name = f"e2e_{args.split}_{datetime.now():%Y%m%d_%H%M%S}_{args.tag}"
    run_dir = EVAL_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir / f"{run_name}.csv"
    results.to_csv(output, index=False)
    text = report(results, args, elapsed)
    output.with_suffix(".md").write_text(text)
    print(text)

    latest_dir = EVAL_DIR / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".csv", ".md"):
        # Other back pipelines get links of their own.
        method = pipeline.back_method()
        suffix = "" if method == "classical" else f"_{method}"
        link = latest_dir / f"e2e_{args.split}{suffix}{ext}"
        link.unlink(missing_ok=True)
        link.symlink_to(os.path.relpath(output.with_suffix(ext), latest_dir))
    log.info(f"Results: {output}")


if __name__ == "__main__":
    main()
