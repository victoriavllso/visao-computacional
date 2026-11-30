"""Side-by-side tables and charts of the classical and learned (ML) pipelines
from the runs of reports/scripts/compare_pipelines.sh (tags cmp_<RUN>_*).

    python reports/scripts/compare_pipelines.py --run 20261201 [--out FILE]

Reads data/evaluation/cmp_<RUN>/runs/. Every configuration ran REPS times
(tags cmp_<RUN>_r<rep>_<split>_<name>; a run from before repetitions, with no
r<rep>, counts as one). Scores and times are the mean over the repetitions,
± their sample standard deviation when there are two or more; the
head-to-heads and confusions use the first repetition (scores don't change
between repetitions, which the "Scores identical" line checks). Back and
whole-app numbers are recomputed from the per-product CSVs; front numbers
come from the front reports (the variant the app uses: `locate` / `yolo`).

Writes Markdown to --out (default data/evaluation/cmp_<RUN>/comparison.md)
and prints it, plus one chart per split next to it (comparison_<split>.png,
embedded in the Markdown).
"""

import argparse
import re
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "evaluation"
NUTRIENTS = ("added_sugars", "saturated_fat", "sodium")
BACKS = {"classical": "classical", "ml": "ML"}
FRONTS = {"locate": "locate (classical)", "yolo": "YOLO (ML)"}
APPS = (("classical", "locate"), ("ml", "yolo"))
VERDICTS = ("compliant", "inconclusive", "non_compliant")
# Chart colours: classical blue, ML orange, in every panel (locate is the
# classical front, YOLO the ML one).
COLORS = {"classical": "#257de0", "ml": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def runs(run, split, name, ext=".csv"):
    """[(rep, path)] of the finished runs of one configuration, by repetition."""
    pattern = re.compile(rf"_cmp_{run}_(?:r(\d+)_)?{split}_{name}$")
    found = {}
    for folder in sorted((EVAL_DIR / f"cmp_{run}" / "runs").glob("*")):
        m = pattern.search(folder.name)
        files = sorted(folder.glob(f"*{ext}"))
        if m and files:
            found[int(m[1] or 1)] = files[-1]
    return sorted(found.items())


def stat(values):
    """(mean, sd) of the non-missing values; sd None with fewer than two."""
    v = np.array([x for x in values if x is not None and not pd.isna(x)], dtype=float)
    if not len(v):
        return None, None
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else None)


def pct(values):
    mean, sd = stat(values)
    if mean is None:
        return "—"
    return f"{mean:.1%}" + (f" ± {sd:.1%}" if sd else "")


def num(values, unit="", digits=1):
    mean, sd = stat(values)
    if mean is None:
        return "—"
    return f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd else "") + unit


def back_metrics(path):
    df = pd.read_csv(path)
    decisions = df[[f"{n}_decision_correct" for n in NUTRIENTS]]
    known = decisions.notna().all(axis=1)
    row = {
        "products": len(df),
        "all3": decisions[known].astype(bool).all(axis=1).mean(),
        "all3_n": int(known.sum()),
        "type": (df.photo_type == df.true_type).mean(),
        "median_s": df.seconds.median(),
        "mean_s": df.seconds.mean(),
    }
    for n in NUTRIENTS:
        value = df[f"{n}_correct"].dropna().astype(bool)
        row[n] = value.mean() if len(value) else None
    return row


def e2e_metrics(df):
    decided = df[df.verdict != "inconclusive"]
    truly = lambda t: df[df.truth == t]  # noqa: E731
    return {
        "products": len(df),
        "same": (df.verdict == df.truth).mean(),
        "deciding": (decided.verdict == decided.truth).mean(),
        "n_deciding": len(decided),
        "false_acc": int(
            ((df.truth == "compliant") & (df.verdict == "non_compliant")).sum()
        ),
        "caught": (truly("non_compliant").verdict == "non_compliant").mean(),
        "n_noncompliant": len(truly("non_compliant")),
        "cleared": (truly("compliant").verdict == "compliant").mean(),
        "median_s": df.seconds.median(),
        "mean_s": df.seconds.mean(),
    }


def front_metrics(path, variant):
    text = path.read_text()
    m = re.search(
        rf"## Variant `{re.escape(variant)}` \((\d+) photos\)\s+"
        r"\*\*All three warnings right:\*\* \*\*([\d.]+)%\*\*",
        text,
    )
    time = re.search(
        r"\*\*Time per photo\*\*[^:]*: .*?median ([\d.]+) s, mean ([\d.]+) s", text
    )
    return {
        "photos": int(m[1]) if m else None,
        "all3": float(m[2]) / 100 if m else None,
        "median_s": float(time[1]) if time else None,
        "mean_s": float(time[2]) if time else None,
    }


def collect(rows, key):
    return [r[key] for r in rows]


def scores_identical(rows, keys):
    return all(
        len({round(r[k], 9) for r in rows if r[k] is not None}) <= 1 for k in keys
    )


def confusion(df):
    lines = [
        "| Labels \\ App | " + " | ".join(VERDICTS) + " |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for t in VERDICTS:
        counts = [int(((df.truth == t) & (df.verdict == v)).sum()) for v in VERDICTS]
        lines.append(f"| **{t}** | " + " | ".join(map(str, counts)) + " |")
    return lines


def head_to_head(a, b, name_a, name_b):
    """Products both runs scored: where one gets the verdict right and the other doesn't."""
    m = a[["code", "truth", "verdict"]].merge(
        b[["code", "verdict"]], on="code", suffixes=("_a", "_b")
    )
    ok_a, ok_b = m.verdict_a == m.truth, m.verdict_b == m.truth
    return [
        f"| Both right | Only {name_a} right | Only {name_b} right | Both wrong | Products |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {int((ok_a & ok_b).sum())} | {int((ok_a & ~ok_b).sum())} | "
        f"{int((~ok_a & ok_b).sum())} | {int((~ok_a & ~ok_b).sum())} | {len(m)} |",
    ]


def split_section(run, split, chart_path=None):
    """Markdown lines for one split; also draws its chart to chart_path."""
    lines = [f"## {split}", ""]
    data = {"back": {}, "front": {}, "e2e": {}}
    identical = []

    lines += [
        "### Back alone (hand-labeled photos)",
        "",
        "Value read correctly, per nutrient (of the products whose true value is "
        "known); all three warning decisions right (abstaining counts as wrong); "
        "photo type right; seconds per product (one process), median and mean.",
        "",
        "| Back | Reps | Products | Added sugars | Saturated fat | Sodium | All three decisions | Photo type | Median s/product | Mean s/product |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for back in BACKS:
        found = runs(run, split, f"back_{back}")
        if not found:
            lines.append(f"| {BACKS[back]} | 0 | (missing) | | | | | | | |")
            continue
        rows = [back_metrics(p) for _, p in found]
        data["back"][back] = rows
        identical.append(scores_identical(rows, ("all3", *NUTRIENTS)))
        lines.append(
            f"| {BACKS[back]} | {len(rows)} | {rows[0]['products']} | "
            + " | ".join(pct(collect(rows, n)) for n in NUTRIENTS)
            + f" | **{pct(collect(rows, 'all3'))}** (of {rows[0]['all3_n']}) | "
            f"{pct(collect(rows, 'type'))} | {num(collect(rows, 'median_s'), ' s')} | "
            f"{num(collect(rows, 'mean_s'), ' s')} |"
        )

    lines += [
        "",
        "### Front alone",
        "",
        "All three warnings right (the variant the app uses); seconds per photo "
        "(one process, no cache), median and mean.",
        "",
        "| Front | Reps | Photos | All three warnings | Median s/photo | Mean s/photo |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for front in FRONTS:
        found = runs(run, split, f"front_{front}", ".md")
        if not found:
            lines.append(f"| {FRONTS[front]} | 0 | (missing) | | | |")
            continue
        rows = [front_metrics(p, front) for _, p in found]
        data["front"][front] = rows
        identical.append(scores_identical(rows, ("all3",)))
        lines.append(
            f"| {FRONTS[front]} | {len(rows)} | {rows[0]['photos']} | **{pct(collect(rows, 'all3'))}** | "
            f"{num(collect(rows, 'median_s'), ' s', 2)} | {num(collect(rows, 'mean_s'), ' s', 2)} |"
        )

    lines += [
        "",
        "### Whole app (verdict vs the verdict the hand labels give)",
        "",
        "False accusations: truly compliant products called non-compliant. "
        "Violations caught / compliant cleared: share of truly non-compliant / "
        "compliant products given that verdict. Seconds per product (one "
        "process, back + front), median and mean.",
        "",
        "| Back | Front | Reps | Products | Same verdict | Right when deciding | False accusations | Violations caught | Compliant cleared | Median s/product | Mean s/product |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    first = {}
    for back in BACKS:
        for front in FRONTS:
            found = runs(run, split, f"e2e_{back}_{front}")
            if not found:
                continue
            frames = [pd.read_csv(p) for _, p in found]
            first[back, front] = frames[0]
            rows = [e2e_metrics(df) for df in frames]
            data["e2e"][back, front] = rows
            identical.append(
                scores_identical(rows, ("same", "deciding", "caught", "cleared"))
            )
            app = " (app)" if (back, front) in APPS else ""
            lines.append(
                f"| {BACKS[back]}{app} | {FRONTS[front]} | {len(rows)} | {rows[0]['products']} | "
                f"**{pct(collect(rows, 'same'))}** | {pct(collect(rows, 'deciding'))} "
                f"({rows[0]['n_deciding']}) | {num(collect(rows, 'false_acc'), '', 0)} | "
                f"{pct(collect(rows, 'caught'))} (of {rows[0]['n_noncompliant']}) | "
                f"{pct(collect(rows, 'cleared'))} | {num(collect(rows, 'median_s'), ' s')} | "
                f"{num(collect(rows, 'mean_s'), ' s')} |"
            )

    lines += [
        "",
        "**Scores identical in every repetition:** "
        + (
            "yes (only the times vary)"
            if all(identical)
            else "NO — some score varies; see the ± values"
        ),
    ]
    pairs = [
        (APPS[0], APPS[1], "the two apps (classical+locate vs ML+YOLO)"),
        (("classical", "yolo"), ("ml", "yolo"), "the backs, same YOLO front"),
        (
            ("classical", "locate"),
            ("classical", "yolo"),
            "the fronts, same classical back",
        ),
    ]
    for a, b, what in pairs:
        if a in first and b in first:
            lines += ["", f"**Head to head, {what}** (repetition 1):", ""]
            lines += head_to_head(first[a], first[b], "+".join(a), "+".join(b))
    for key in APPS:
        if key in first:
            lines += [
                "",
                f"**Confusion, {BACKS[key[0]]} app ({'+'.join(key)})** (repetition 1):",
                "",
            ]
            lines += confusion(first[key])
    if chart_path is not None and draw_chart(data, split, chart_path):
        lines[1:1] = ["", f"![{split} chart]({chart_path.name})"]
    return lines + [""]


def style(ax, title, groups):
    ax.set_xticks(range(len(groups)), groups, fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    handles, names = ax.get_legend_handles_labels()
    unique = dict(zip(names, handles))
    ax.legend(
        unique.values(),
        unique.keys(),
        fontsize=8,
        frameon=False,
        loc="upper left",
        ncol=len(unique),
        handlelength=1.2,
        borderaxespad=0.2,
    )


def bars(ax, groups, values, labels, fmt, errors=False):
    """Grouped bars, classical then ML in each group. values: {(series, group): [per rep]}.
    Returns the top of the highest bar (with its error bar)."""
    series = [s for s in COLORS if any(k[0] == s for k in values)]
    width = 0.8 / max(len(series), 1)
    top = 0
    for i, s in enumerate(series):
        for g, group in enumerate(groups):
            mean, sd = stat(values.get((s, group), []))
            if mean is None:
                continue
            sd = sd if errors and sd else 0
            x = g + (i - (len(series) - 1) / 2) * width
            ax.bar(x, mean, width * 0.92, color=COLORS[s], label=labels[s])
            if sd:
                ax.errorbar(x, mean, yerr=sd, color=INK, capsize=4, linewidth=1)
            text = fmt(mean) + (f" ± {fmt(sd)}" if sd else "")
            ax.text(
                x, mean + sd, text, ha="center", va="bottom", fontsize=7.5, color=INK
            )
            top = max(top, mean + sd)
    return top


def draw_chart(data, split, path):
    """Back alone, front alone, whole-app verdicts, and the times (mean ± sd over reps)."""
    if not any(data.values()):
        return False
    reps = max((len(r) for part in data.values() for r in part.values()), default=1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    (back_ax, front_ax), (e2e_ax, time_ax) = axes
    percent = lambda v: f"{v:.1%}"  # noqa: E731

    metrics = {
        "Added sugars": "added_sugars",
        "Saturated fat": "saturated_fat",
        "Sodium": "sodium",
        "All three decisions": "all3",
    }
    vals = {
        (b, m): collect(rows, k)
        for b, rows in data["back"].items()
        for m, k in metrics.items()
    }
    bars(back_ax, list(metrics), vals, BACKS, percent)
    style(back_ax, "Back alone: value right / all three decisions right", list(metrics))

    group = "All three warnings"
    vals = {
        ("classical" if f == "locate" else "ml", group): collect(rows, "all3")
        for f, rows in data["front"].items()
    }
    bars(
        front_ax,
        [group],
        vals,
        {"classical": FRONTS["locate"], "ml": FRONTS["yolo"]},
        percent,
    )
    style(front_ax, "Front alone: all three warnings right", [group])

    groups = [f"front: {FRONTS[f]}" for f in FRONTS]
    vals = {
        (b, f"front: {FRONTS[f]}"): collect(rows, "same")
        for (b, f), rows in data["e2e"].items()
    }
    bars(e2e_ax, groups, vals, BACKS, percent)
    style(
        e2e_ax,
        "Whole app: same verdict as the labels (apps: classical+locate, ML+YOLO)",
        groups,
    )

    for ax in (back_ax, front_ax, e2e_ax):
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.PercentFormatter(1.0, decimals=0)
        )

    groups = ["Back alone", "Front alone", "Whole app"]
    vals = {}
    for b, rows in data["back"].items():
        vals[b, "Back alone"] = collect(rows, "median_s")
    for f, rows in data["front"].items():
        vals["classical" if f == "locate" else "ml", "Front alone"] = collect(
            rows, "median_s"
        )
    for (b, f), rows in data["e2e"].items():
        if (b, f) in APPS:
            vals[b, "Whole app"] = collect(rows, "median_s")
    top = bars(
        time_ax,
        groups,
        vals,
        {"classical": "classical (locate front)", "ml": "ML (YOLO front)"},
        lambda v: f"{v:.1f} s" if v >= 1 else f"{v:.2f} s",
        errors=True,
    )
    style(
        time_ax,
        f"Median seconds per product (mean ± sd over {reps} repetitions)",
        groups,
    )
    time_ax.set_ylim(0, (top or 1) * 1.25)

    fig.suptitle(
        f"Classical vs learned pipelines - {split}",
        fontsize=12,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="the RUN of compare_pipelines.sh")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    lines = [
        f"# Classical vs learned pipelines (run {args.run})",
        "",
        "Dev: learned models out-of-fold (cross-validation); val: installed models. "
        "ML = the learned back with the extra detector passes (tables, tiles). "
        "Values are the mean over the repetitions (Reps), ± the sample standard "
        "deviation when it isn't zero.",
        "",
    ]
    out = args.out or EVAL_DIR / f"cmp_{args.run}" / "comparison.md"
    for split in ("dev", "val"):
        if any(
            runs(args.run, split, n)
            for n in (
                "back_classical",
                "back_ml",
                "e2e_classical_locate",
                "e2e_ml_yolo",
            )
        ):
            chart = out.with_name(f"{out.stem}_{split}.png")
            lines += split_section(args.run, split, chart)
    text = "\n".join(lines)
    out.write_text(text)
    print(text)
    print(f"\n(written to {out})")


if __name__ == "__main__":
    main()
