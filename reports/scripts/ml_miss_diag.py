"""Diagnose the ML back pipeline's missing values (2026-11-28): for each dev
photo where a labeled value on a true table was not read, which stage lost it:
no cell detected / cell text without a plausible number / label check said
another row. Run from the repo root:
    python reports/scripts/ml_miss_diag.py <back eval CSV of an ml run>
Writes data/evaluation/ml_miss_diag.jsonl."""

import json, os, sys
from multiprocessing import Pool

os.environ.setdefault("ORT_THREADS", "1")
sys.path.insert(0, "src")
import pandas as pd, cv2
from rules.anvisa import Nutrient
from utils.constants import IMAGES_OUTPUT_DIR
from vision.back_ml import pipeline as P
from vision.back_ml.models import fold_models
from vision.back_ml.fields import VALUE_CLASSES
from vision.common.image import rotate
from vision.common.nutrition import plausible

CSV = sys.argv[1]
OUT = "data/evaluation/ml_miss_diag.jsonl"
NAMES = {
    Nutrient.ADDED_SUGARS: "added_sugars",
    Nutrient.SATURATED_FAT: "saturated_fat",
    Nutrient.SODIUM: "sodium",
}


def one(args):
    code, missing = args
    det, cls = fold_models(code, "yolo26n_1280", "yolo26n_cls_640")
    path = IMAGES_OUTPUT_DIR / "nutrition" / f"{code}.jpg"
    img = cv2.imread(str(path))
    r = P.read_back_ml(img, det, cls, cache=None)
    turned = rotate(img, r.rotation) if r.rotation else img
    tables = [f for f in r.fields if f.cls == "table"]
    table = max(tables, key=lambda f: f.score) if tables else None
    out = []
    for n in Nutrient:
        name = NAMES[n]
        if name not in missing:
            continue
        cells = sorted(
            (f for f in r.fields if f.cls == VALUE_CLASSES[n]), key=lambda f: -f.score
        )
        rec = []
        for c in cells[:2]:
            text, s = P.recognize(turned, c.box, None, "x")
            v = P.first_number(text)
            lab = (
                P.recognize(turned, P.label_box(c, table), None, "y")[0]
                if v is not None
                else None
            )
            rec.append(
                dict(
                    score=round(c.score, 2),
                    box=[int(c.x), int(c.y), int(c.w), int(c.h)],
                    text=text,
                    value=v,
                    plausible=None if v is None else plausible(n, v),
                    label=lab,
                    agrees=None if lab is None else P.label_agrees(lab, n),
                )
            )
        out.append(
            dict(
                code=code,
                nutrient=name,
                truth=missing[name],
                rotation=r.rotation,
                table=table is not None,
                n_cells=len(cells),
                cells=rec,
                size=list(img.shape[:2]),
                classes={
                    k: sum(f.cls == k for f in r.fields)
                    for k in set(f.cls for f in r.fields)
                },
            )
        )
    return out


if __name__ == "__main__":
    m = pd.read_csv(CSV, dtype={"code": str})
    t = m[(m.true_type == "table") & (m.photo_type == "table")]
    jobs = []
    for _, row in t.iterrows():
        miss = {
            n: row[n + "_true"]
            for n in NAMES.values()
            if pd.notna(row[n + "_true"]) and pd.isna(row[n + "_read"])
        }
        if miss:
            jobs.append((row.code, miss))
    print(len(jobs), "photos")
    with Pool(8) as pool, open(OUT, "w") as f:
        for res in pool.imap_unordered(one, jobs):
            for r in res:
                f.write(json.dumps(r, default=float) + "\n")
