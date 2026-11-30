"""Table of the back speed sweep runs (data/evaluation/back_dev_*_backspeed_*), as Markdown.
Columns: all three decisions right counting abstentions as wrong (all 949), the report's
'of known' figure, photo-type accuracy, per-photo seconds (median/mean/p90/max, one process),
wall time of the run (16 workers, shared server)."""

import csv, glob, re, statistics as st, sys, os

root = "data/evaluation"  # run from the repo root
rows = []
for d in sorted(glob.glob(f"{root}/back_dev_*_backspeed_*")):
    tag = d.split("_backspeed_")[1]
    md = open(glob.glob(f"{d}/*.md")[0]).read()
    data = list(csv.DictReader(open(glob.glob(f"{d}/*.csv")[0])))
    n = len(data)

    def ok(r, k):
        return r.get(f"{k}_decision_correct") == "True"

    all3 = (
        sum(
            all(ok(r, k) for k in ("added_sugars", "saturated_fat", "sodium"))
            for r in data
        )
        / n
    )
    known = re.search(r"All three decisions correct:\*\* ([\d.]+)% \(of (\d+)", md)
    typ = re.search(r"Overall Classification Accuracy:\*\* \*\*([\d.]+)%", md)
    wall = re.search(r"Total Execution Time\*\* \| ([\d.]+) s", md)
    secs = [float(r["seconds"]) for r in data if r.get("seconds")]
    q = (lambda p: sorted(secs)[int(p * (len(secs) - 1))]) if secs else None
    rows.append(
        dict(
            tag=tag,
            n=n,
            all3=100 * all3,
            known=f"{known.group(1)}% of {known.group(2)}" if known else "",
            type=typ.group(1) if typ else "",
            wall=float(wall.group(1)) if wall else None,
            med=st.median(secs) if secs else None,
            mean=st.mean(secs) if secs else None,
            p90=q(0.9) if secs else None,
            mx=max(secs) if secs else None,
            dir=os.path.basename(d),
        )
    )
f = lambda v, p=1: "" if v is None else f"{v:.{p}f}"
print(
    "| Run | All three right (abstain = wrong) | All three right (of known) | Photo type | s/photo median | mean | p90 | max | Wall time (s) |"
)
print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for r in sorted(rows, key=lambda r: r["tag"]):
    print(
        f"| `{r['tag']}` | {f(r['all3'])}% | {r['known']} | {r['type']}% | {f(r['med'])} | {f(r['mean'])} | {f(r['p90'])} | {f(r['mx'],0)} | {f(r['wall'],0)} |"
    )
