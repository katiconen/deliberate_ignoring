"""Summarise scored responses: accuracy per instruction, by list length and by position.

Input is one or more items CSVs from score_responses.py (one row per item per
response). Results are split by model and prompt format (change with --by).

Each row's outcome is taken, in order of preference, from:
  1. manual_verdict, if a person filled it in (correct/incorrect or 1/0);
  2. judge_verdict, only with --use-judge (provisional LLM-judge verdicts);
  3. the automatic score (correct = 1, incorrect or missing = 0).
Unparsed responses count as wrong (use --drop-unparsed to leave them out).
Open items with no verdict from 1-3 are left out and counted in the report.

Outputs (in --out-dir):
  item_accuracy.csv           per instruction: accuracy alone (length 1), overall, and at each length
  by_length.csv               accuracy by list length, with 95% Wilson intervals
  by_position.csv             by length and position from the start of the list
  by_position_from_end.csv    by length and position counted from the end (1 = last item)
  by_quarter.csv              error rate by quarter of the list (lengths >= 4), raw and in excess of
                              each item's length-1 error
  item_errors.csv             error rate per instruction, one column per condition, hardest first
  base_vs_instruct.csv        base vs Instruct at the same family, size, format and length
  plots/*.png                 the same, as charts; also error_by_quarter.png and
                              item_error_distribution.png (share of instructions with error rate <= X)

"adj" columns subtract each instruction's own accuracy at length 1 (or its
overall accuracy if it never appeared alone), so position and length effects
are not driven by which instructions happened to land where.

Example:
    python scripts/analyze.py results/scores.csv --out-dir results/analysis
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

VERDICT_MAP = {"correct": 1.0, "1": 1.0, "yes": 1.0, "incorrect": 0.0, "0": 0.0, "no": 0.0}
MODEL_INFO = ["family", "size_b", "variant"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def outcome(df, use_judge, drop_unparsed):
    manual = df.get("manual_verdict", pd.Series("", index=df.index)).fillna("").astype(str).str.strip().str.lower()
    judge = df.get("judge_verdict", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
    auto = pd.to_numeric(df["correct"], errors="coerce")
    score = manual.map(VERDICT_MAP)
    source = pd.Series(np.where(score.notna(), "manual", ""), index=df.index)
    if use_judge:
        j = judge.map({"correct": 1.0, "incorrect": 0.0})
        fill = score.isna() & j.notna()
        score[fill], source[fill] = j[fill], "judge"
    fill = score.isna() & auto.notna()
    score[fill], source[fill] = auto[fill], "auto"
    if not drop_unparsed:
        fill = score.isna() & (df["status"] == "unparsed")
        score[fill], source[fill] = 0.0, "unparsed"
    return score, source


def apply_review(df, sheet_path):
    """Fill manual_verdict from a review sheet, matching on item_id and the stripped answer."""
    sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    sheet = sheet[sheet["manual_verdict"].str.strip() != ""]
    bad = sheet[~sheet["manual_verdict"].str.strip().str.lower().isin(VERDICT_MAP)]
    if len(bad):
        raise SystemExit(f"{sheet_path}: unrecognised manual_verdict values {sorted(set(bad['manual_verdict']))}; "
                         f"use one of {sorted(VERDICT_MAP)}.")
    lookup = dict(zip(zip(sheet["item_id"], sheet["answer"]), sheet["manual_verdict"].str.strip()))
    if "manual_verdict" not in df:
        df["manual_verdict"] = ""
    keys = list(zip(df["item_id"], df["answer_text"].str.strip()))
    from_sheet = pd.Series([lookup.get(k, "") for k in keys], index=df.index)
    fill = (from_sheet != "") & (df["manual_verdict"].str.strip() == "") & (df["status"] == "needs_review")
    df.loc[fill, "manual_verdict"] = from_sheet[fill]
    print(f"Review sheet: {len(lookup)} manual verdicts applied to {int(fill.sum()):,} responses.")
    return df


def summarise(df, keys):
    g = df.groupby(keys, dropna=False)
    out = g.agg(n=("score", "size"), correct=("score", "sum"), acc=("score", "mean"),
                adj=("adj", "mean")).reset_index()
    ci = [wilson(k, n) for k, n in zip(out["correct"], out["n"])]
    out["ci_low"] = [c[0] for c in ci]
    out["ci_high"] = [c[1] for c in ci]
    return out


def add_model_info(table, df, by):
    info = [c for c in MODEL_INFO if c in df.columns and c not in by]
    if not info:
        return table
    first = df.groupby(by, dropna=False)[info].first().reset_index()
    return table.merge(first, on=by, how="left")


def plots(df, by, out_dir, by_len, by_pos, by_end):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    label = lambda row: " / ".join(str(row[k]) for k in by)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, sub in by_len.groupby(by, dropna=False):
        sub = sub.sort_values("n_items")
        # clip: at acc = 1 rounding can put ci_high a hair below acc
        yerr = [(sub["acc"] - sub["ci_low"]).clip(lower=0), (sub["ci_high"] - sub["acc"]).clip(lower=0)]
        ax.errorbar(sub["n_items"], sub["acc"], yerr=yerr,
                    marker="o", capsize=3, label=label(sub.iloc[0]))
    ax.set_xscale("log", base=2)
    ax.set_xlabel("List length")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    ax.set_title("Accuracy by list length")
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_by_length.png", dpi=150)
    plt.close(fig)

    for name, sub in by_pos.groupby(by, dropna=False):
        end = by_end.set_index(by).loc[name if isinstance(name, tuple) else (name,)].reset_index() \
            if len(by) > 1 else by_end[by_end[by[0]] == name]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for L, s in sub.groupby("n_items"):
            if L > 1:
                axes[0].plot(s["position"], s["acc"], marker=".", label=f"L={L}")
        for L, s in end.groupby("n_items"):
            if L > 1:
                axes[1].plot(s["position_from_end"], s["acc"], marker=".", label=f"L={L}")
        axes[0].set_xlabel("Position from start (1 = first)")
        axes[1].set_xlabel("Position from end (1 = last)")
        axes[1].invert_xaxis()
        axes[0].set_ylabel("Accuracy")
        axes[0].set_ylim(0, 1.02)
        axes[1].legend(fontsize=7)
        title = label(sub.iloc[0])
        fig.suptitle(f"Accuracy by position: {title}")
        fig.tight_layout()
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in title)
        fig.savefig(out_dir / f"position_{safe}.png", dpi=150)
        plt.close(fig)


# Categorical slots in fixed order (validated palette); markers give a second, non-colour cue.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P"]


def _style_axes(ax):
    ax.grid(True, color="#e4e3dd", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9b94")
    ax.tick_params(colors="#55544e", labelsize=8)


def error_plots(by, out_dir, by_q, item_err):
    """error_by_quarter.png and item_error_distribution.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    out_dir.mkdir(parents=True, exist_ok=True)
    by_q = by_q.assign(cond=by_q[by].astype(str).agg(" / ".join, axis=1))
    conds = sorted(by_q["cond"].unique())
    if len(conds) > len(SERIES_COLORS):
        print(f"Error plots skipped: {len(conds)} conditions, more than {len(SERIES_COLORS)} series colours.")
        return
    style = {c: dict(color=SERIES_COLORS[i], marker=SERIES_MARKERS[i]) for i, c in enumerate(conds)}

    # 1. Error by quarter: top row raw error with 95% CI, bottom row error in excess of each item's
    #    own error when shown alone (so it is not driven by which items landed in which quarter).
    lengths = sorted(by_q["n_items"].unique())
    fig, axes = plt.subplots(2, len(lengths), figsize=(3.1 * len(lengths), 6.4), sharex=True, sharey="row",
                             squeeze=False)
    for j, L in enumerate(lengths):
        for c in conds:
            s = by_q[(by_q["n_items"] == L) & (by_q["cond"] == c)].sort_values("quarter")
            yerr = [(s["error"] - s["error_ci_low"]).clip(lower=0), (s["error_ci_high"] - s["error"]).clip(lower=0)]
            axes[0, j].errorbar(s["quarter"], s["error"], yerr=yerr, capsize=2, linewidth=2, markersize=6,
                                elinewidth=0.8, label=c, **style[c])
            axes[1, j].plot(s["quarter"], s["excess_error"], linewidth=2, markersize=6, **style[c])
        axes[0, j].set_title(f"{L}-item lists", fontsize=10)
        axes[1, j].axhline(0, color="#55544e", linewidth=0.8)
        axes[1, j].set_xticks([1, 2, 3, 4], ["Q1\nfirst", "Q2", "Q3", "Q4\nlast"])
        for ax in axes[:, j]:
            _style_axes(ax)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Error rate (95% CI)")
    axes[1, 0].set_ylabel("Excess error vs. item alone\n(points above its length-1 error)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(conds), fontsize=8,
               frameon=False)
    fig.suptitle("Error rate by quarter of the list", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "error_by_quarter.png", dpi=150)
    plt.close(fig)

    # 2. Share of instructions whose error rate is at most X, for each condition.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = np.linspace(0, 1, 401)
    lowest = 1.0
    for c in conds:
        e = item_err[c].dropna().to_numpy()
        share = [(e <= x + 1e-9).mean() for x in xs]
        lowest = min(lowest, share[0])
        ax.step(xs, share, where="post", linewidth=2, color=style[c]["color"], label=c)
        ax.plot([0], [share[0]], linestyle="none", markersize=7, markeredgecolor="#fcfcfb", clip_on=False,
                zorder=5, **style[c])
    _style_axes(ax)
    ax.set_xlim(0, 1)
    # Zoom to the occupied range (the curves start at the share with no errors); the axis does not start at 0.
    ax.set_ylim(max(0.0, np.floor(lowest * 10 - 0.5) / 10), 1.01)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Error rate threshold X (instruction's error rate over all lists)")
    ax.set_ylabel("Instructions with error rate ≤ X")
    ax.set_title("How many instructions are nearly always answered correctly?\n"
                 "(marker at X = 0: share with no errors at all)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "item_error_distribution.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", type=Path, nargs="+", help="Items CSV(s) from score_responses.py.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--by", nargs="+", default=["model_key", "prompt_format"],
                   help="Columns that define a condition (default: model_key prompt_format).")
    p.add_argument("--use-judge", action="store_true",
                   help="Use provisional LLM-judge verdicts where there is no manual one.")
    p.add_argument("--review", type=Path,
                   help="Review sheet from make_review_sheet.py; its manual verdicts are applied "
                        "to every response with the same item and answer.")
    p.add_argument("--drop-unparsed", action="store_true", help="Leave unparsed responses out.")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in args.scores], ignore_index=True)
    if args.review:
        df = apply_review(df, args.review)
    by = [c for c in args.by if c in df.columns]
    if not by:
        df["condition"] = "all"
        by = ["condition"]
    for c in ("n_items", "position", "position_from_end", "item_id"):
        df[c] = pd.to_numeric(df[c])
    if "size_b" in df.columns:
        df["size_b"] = pd.to_numeric(df["size_b"], errors="coerce")

    df["score"], df["score_source"] = outcome(df, args.use_judge, args.drop_unparsed)
    unscored = df[df["score"].isna()]
    df = df[df["score"].notna()].copy()

    # Item baseline: accuracy alone (length 1), else overall, per condition.
    single = df[df["n_items"] == 1].groupby(by + ["item_id"])["score"].mean().rename("base_single")
    overall = df.groupby(by + ["item_id"])["score"].mean().rename("base_all")
    df = df.join(single, on=by + ["item_id"]).join(overall, on=by + ["item_id"])
    df["adj"] = df["score"] - df["base_single"].fillna(df["base_all"])

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # Per-instruction accuracy.
    ikeys = by + ["item_id", "instruction", "category", "type"]
    items = df.groupby(ikeys, dropna=False).agg(n_all=("score", "size"), acc_all=("score", "mean")).reset_index()
    alone = df[df["n_items"] == 1].groupby(by + ["item_id"]).agg(
        n_single=("score", "size"), acc_single=("score", "mean")).reset_index()
    wide = df.pivot_table(index=by + ["item_id"], columns="n_items", values="score", aggfunc="mean")
    wide.columns = [f"acc_L{int(c)}" for c in wide.columns]
    items = items.merge(alone, on=by + ["item_id"], how="left").merge(
        wide.reset_index(), on=by + ["item_id"], how="left")
    items = add_model_info(items, df, by).sort_values(by + ["acc_single", "acc_all"])
    items.to_csv(out / "item_accuracy.csv", index=False)

    by_len = add_model_info(summarise(df, by + ["n_items"]), df, by)
    by_pos = add_model_info(summarise(df, by + ["n_items", "position"]), df, by)
    by_end = add_model_info(summarise(df, by + ["n_items", "position_from_end"]), df, by)
    by_len.to_csv(out / "by_length.csv", index=False)
    by_pos.to_csv(out / "by_position.csv", index=False)
    by_end.to_csv(out / "by_position_from_end.csv", index=False)

    # Error rate by quarter of the list (lengths >= 4), pooling positions so the curves are less noisy.
    q = df[df["n_items"] >= 4].copy()
    q["quarter"] = np.ceil(q["position"] * 4 / q["n_items"]).astype(int)
    by_q = add_model_info(summarise(q, by + ["n_items", "quarter"]), df, by)
    by_q.insert(by_q.columns.get_loc("acc") + 1, "error", 1 - by_q["acc"])
    by_q["error_ci_low"], by_q["error_ci_high"] = 1 - by_q["ci_high"], 1 - by_q["ci_low"]
    by_q["excess_error"] = -by_q["adj"]
    by_q.to_csv(out / "by_quarter.csv", index=False)

    # Error rate per instruction, one column per condition, hardest first.
    cond = df[by].astype(str).agg(" / ".join, axis=1)
    item_err = (1 - df.assign(cond=cond).pivot_table(index=["item_id", "instruction", "category"],
                                                      columns="cond", values="score", aggfunc="mean"))
    item_err.insert(0, "mean_error", item_err.mean(axis=1))
    item_err = item_err.sort_values("mean_error", ascending=False).reset_index()
    item_err.to_csv(out / "item_errors.csv", index=False)

    # Base vs Instruct at matched family, size, prompt format and length.
    pair_keys = ["family", "size_b", "prompt_format", "n_items"]
    if all(c in df.columns for c in pair_keys + ["variant"]):
        pv = df.groupby(pair_keys + ["variant"])["score"].agg(["mean", "size"]).unstack("variant")
        if {"base", "instruct"} <= set(pv.columns.get_level_values(1)):
            comp = pd.DataFrame({
                "acc_base": pv[("mean", "base")], "n_base": pv[("size", "base")],
                "acc_instruct": pv[("mean", "instruct")], "n_instruct": pv[("size", "instruct")],
            }).dropna(subset=["acc_base", "acc_instruct"]).reset_index()
            comp["instruct_minus_base"] = comp["acc_instruct"] - comp["acc_base"]
            comp.to_csv(out / "base_vs_instruct.csv", index=False)
            print(f"Base vs Instruct: {len(comp)} matched rows -> {out / 'base_vs_instruct.csv'}")
        else:
            print("Base vs Instruct: no matched base/Instruct pairs in these results yet.")

    if not args.no_plots:
        plots(df, by, out / "plots", by_len, by_pos, by_end)
        error_plots(by, out / "plots", by_q, item_err)

    # Console summary.
    src = df["score_source"].value_counts().to_dict()
    print(f"Scored {len(df):,} item responses ({', '.join(f'{k}: {v:,}' for k, v in src.items())}); "
          f"left out {len(unscored):,} with no verdict"
          + (" (open items: rerun with --use-judge, or fill in manual_verdict)" if len(unscored) else "") + ".")
    if "judge" in src:
        print("NOTE: judge verdicts are provisional until reviewed.")
    pd.set_option("display.width", 160)
    table = by_len.pivot_table(index=by, columns="n_items", values="acc")
    table.columns = [f"L={c}" for c in table.columns]
    print("\nAccuracy by list length:\n" + table.round(3).to_string())
    print(f"\nWrote tables to {out}" + ("" if args.no_plots else f" and charts to {out / 'plots'}"))


if __name__ == "__main__":
    main()
