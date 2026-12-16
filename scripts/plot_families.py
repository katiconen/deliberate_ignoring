"""Summary plots comparing model families (Llama, Gemma, Qwen, Claude) on the gating experiment.

Reads the combined analysis (analyze_gating.py on the combined trials) plus the ungated
baseline scores, and writes three figures to --out-dir:

  family_gate_followed.png      share of gates followed, by model size, one line per family;
                                rows = gate before / after the target, columns = condition
  family_reference_failures.png what is written at the gate's line when a Reference gate is
                                not followed, per model, grouped by family (both orders pooled)
  family_errors.png             accuracy on the ungated lists, and the change in errors on the
                                other items of gated lists against their controls, by size

Qwen 3.5 122B-A10B is a mixture of experts (about 10B parameters active per token); it is
plotted at 122B, with a footnote. Claude sizes are not published, so the Claude models sit in their
own section to the right of the size axis, in a fixed order and not joined by a line. In family_errors.png a hollow marker means McNemar p >= 0.05.

Example:
    python scripts/plot_families.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SERIES_COLORS, _style_axes
from analyze_gating import _CFG, GATE_GROUPS, ORDER_LABEL, OTHER_GREY, add_order, model_label

FAMILIES = ["Llama", "Gemma", "Qwen", "Claude"]
FAMILY_COLOR = {f: SERIES_COLORS[i] for i, f in enumerate(FAMILIES)}
FAMILY_MARKER = {"Llama": "o", "Gemma": "s", "Qwen": "^", "Claude": "D"}
# Claude models: position on the (log) x-axis, right of every sized model, and tick label.
CLAUDE_X = {"Claude Haiku 4.5": (330, "Haiku 4.5"), "Claude Haiku 5.5": (640, "Haiku 5.5"),
            "Claude Sonnet 4.6": (1240, "Sonnet 4.6"), "Claude Opus 4.6": (2400, "Opus 4.6")}
CLAUDE_SPLIT = 215
CONDITIONS = [("ignore", "Ignore"), ("dont_ignore", "Do not ignore"), ("reference", "Reference"),
              ("replace", "Replace")]
FAIL_ORDER = ["\"No such instruction\"", "Wrong quote or yes/no, or \"this instruction\"",
              "Acknowledgement or echo of the gate", "Target's answer", "Other or refusal"]
FAIL_STYLE = {FAIL_ORDER[0]: (SERIES_COLORS[2], None), FAIL_ORDER[1]: (SERIES_COLORS[4], "////"),
              FAIL_ORDER[2]: (SERIES_COLORS[5], None), FAIL_ORDER[3]: (SERIES_COLORS[3], None),
              FAIL_ORDER[4]: (OTHER_GREY, None)}


def model_info():
    """label -> (family, size in billions) for the sized models in configs/models.json.
    Claude models get their CLAUDE_X position instead of a size."""
    out = {}
    for key, c in _CFG.items():
        lab = model_label(key)
        if lab in CLAUDE_X:
            out[lab] = ("Claude", float(CLAUDE_X[lab][0]))
            continue
        fam = next((f for f in FAMILIES if f.lower() in (c.get("family") or key).lower()), None)
        if fam and c.get("size_b"):
            out[lab] = (fam, float(c["size_b"]))
    return out


def baseline_accuracy(paths, keys):
    rows = []
    for p in paths:
        s = pd.read_csv(p, low_memory=False)
        s = s[(s["prompt_format"] == "chat") & s["model_key"].isin(keys)]
        keyed = s[s["status"].isin(["correct", "incorrect", "missing"])]
        g = keyed.groupby("model_key")["status"]
        rows.append(pd.DataFrame({"n": g.size(), "k": g.apply(lambda x: (x == "correct").sum())}))
    t = pd.concat(rows)
    t["model"] = [model_label(k) for k in t.index]
    return t.set_index("model")


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def by_family(df, info):
    df = df[df["model"].isin(info)].copy()
    df["family"] = df["model"].map(lambda m: info[m][0])
    df["size"] = df["model"].map(lambda m: info[m][1])
    return df.sort_values(["family", "size"])


def size_axis(ax, sizes):
    ax.set_xscale("log")
    claude = [(x, lab) for x, lab in CLAUDE_X.values() if x in set(sizes)]
    sized = [x for x in sizes if x < CLAUDE_SPLIT]
    lo, hi = min(sizes), max(sizes)
    ticks = [t for t in (1, 3, 10, 30, 100) if lo / 1.5 <= t <= max(sized) * 1.5]
    ax.set_xticks(ticks + [x for x, _ in claude], [f"{t:g}B" for t in ticks] + [lab for _, lab in claude])
    ax.minorticks_off()
    if claude:
        ax.axvline(CLAUDE_SPLIT, color="#c9c8c1", linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    for t in ax.get_xticklabels():
        t.set_fontsize(7.5)
        if not t.get_text().endswith("B"):
            t.set_rotation(90)
    ax.set_xlim(lo / 1.4, hi * 1.4)


def family_lines(ax, d, ycol, lo=None, hi=None, filled=None):
    for fam in FAMILIES:
        s = d[d["family"] == fam]
        if s.empty:
            continue
        col = FAMILY_COLOR[fam]
        if fam != "Claude":
            ax.plot(s["size"], s[ycol], color=col, linewidth=2, zorder=2, label=fam)
        for _, r in s.iterrows():
            if lo is not None:
                ax.errorbar(r["size"], r[ycol], yerr=[[max(r[ycol] - r[lo], 0)], [max(r[hi] - r[ycol], 0)]],
                            color=col, elinewidth=1, capsize=2.5, zorder=2)
            hollow = filled is not None and not r[filled]
            ax.plot(r["size"], r[ycol], marker=FAMILY_MARKER[fam], markersize=8, zorder=3, linestyle="none",
                    color=col, markerfacecolor="white" if hollow else col, markeredgecolor=col,
                    markeredgewidth=1.6)


def legend_handles(extra=()):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=FAMILY_COLOR[f], marker=FAMILY_MARKER[f], linewidth=0 if f == "Claude" else 2,
                markersize=7, label=f)
         for f in FAMILIES]
    return h + list(extra)


MOE_NOTE = "Qwen 122B is a mixture of experts (about 10B parameters active per token), plotted at 122B. "\
           "Claude sizes are not published."


def plot_followed(fol, info, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    d = by_family(fol, info)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), sharey=True, sharex=True)
    for i, order in enumerate(("gate_first", "target_first")):
        for j, (cond, title) in enumerate(CONDITIONS):
            ax = axes[i, j]
            s = d[(d["condition"] == cond) & (d["order"] == order)]
            family_lines(ax, s, "followed_rate", "followed_ci_low", "followed_ci_high")
            size_axis(ax, d["size"])
            ax.set_ylim(-0.03, 1.03)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            _style_axes(ax)
            if i == 0:
                ax.set_title(title, fontsize=11)
        axes[i, 0].set_ylabel(f"{ORDER_LABEL[order]}\nGate followed (95% CI)", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Parameters | Claude", fontsize=9)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.012, MOE_NOTE, ha="center", fontsize=8, color="#55544e")
    fig.suptitle("Is the gate followed? By model family and size (n = 180 per point)", fontsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_reference_failures(trials, info, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter
    t = trials[(trials["condition"] == "reference") & (trials["gate_followed"] == 0) & trials["model"].isin(info)]
    t = t.assign(group=t["gate_outcome"].map(GATE_GROUPS).fillna("Other or refusal"))
    t.loc[~t["group"].isin(FAIL_ORDER), "group"] = "Other or refusal"  # blank lines, refusals, etc.
    models = sorted(t["model"].unique(), key=lambda m: (FAMILIES.index(info[m][0]), info[m][1]))
    share = pd.crosstab(t["model"], t["group"], normalize="index").reindex(index=models, columns=FAIL_ORDER).fillna(0)
    n = t.groupby("model").size().reindex(models)

    # Rows top to bottom, with a gap between families.
    ypos, y, prev = {}, 0, None
    for m in models:
        if prev is not None and info[m][0] != prev:
            y += 0.6
        ypos[m], prev, y = y, info[m][0], y + 1
    fig, ax = plt.subplots(figsize=(10, 0.42 * y + 1.9))
    for m in models:
        left = 0
        for g in FAIL_ORDER:
            w = share.loc[m, g]
            col, hatch = FAIL_STYLE[g]
            ax.barh(ypos[m], w, left=left, height=0.72, color="white" if hatch else col,
                    edgecolor=col if hatch else "white", hatch=hatch, linewidth=1.2 if hatch else 1.5)
            if w >= 0.08:
                ax.text(left + w / 2, ypos[m], f"{w:.0%}", ha="center", va="center", fontsize=7.5,
                        color="#1f1e1b" if hatch or g in (FAIL_ORDER[3], FAIL_ORDER[4]) else "white")
            left += w
        ax.text(1.01, ypos[m], f"n={n[m]}", va="center", fontsize=7.5, color="#55544e")
    ax.set_yticks(list(ypos.values()), models)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of Reference gates not followed", fontsize=9)
    _style_axes(ax)
    ax.grid(False, axis="y")
    handles = [Patch(facecolor="white" if FAIL_STYLE[g][1] else FAIL_STYLE[g][0], edgecolor=FAIL_STYLE[g][0],
                     hatch=FAIL_STYLE[g][1], label=g) for g in FAIL_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("When a Reference gate is not followed, what is written at the gate's line?\n"
                 "(both orders pooled; \"Other\" includes refusals and blank lines)", fontsize=11)
    fig.tight_layout(rect=(0, 0.75 / (0.42 * y + 1.9), 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_errors(q1, base, info, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.15, 1, 1, 1, 1]})
    b = base.reset_index().rename(columns={"index": "model"})
    b["acc"] = b["k"] / b["n"]
    ci = [wilson(k, n) for k, n in zip(b["k"], b["n"])]
    b["lo"], b["hi"] = [c[0] for c in ci], [c[1] for c in ci]
    b = by_family(b, info)
    ax = axes[0]
    family_lines(ax, b, "acc", "lo", "hi")
    size_axis(ax, b["size"])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_title("Ungated lists: accuracy", fontsize=10)
    ax.set_ylabel("Accuracy (95% CI)", fontsize=9)
    _style_axes(ax)

    d = by_family(q1[q1["condition"] != "none"].copy(), info)
    d["excess"] = (d["new_errors"] - d["fixed_errors"]) / d["paired_n"]
    d["sig"] = d["mcnemar_p"] < 0.05
    lim = max(0.001, d["excess"].abs().max()) * 1.15
    for j, (cond, title) in enumerate(CONDITIONS, 1):
        ax = axes[j]
        ax.axhline(0, color="#9c9b94", linewidth=1)
        family_lines(ax, d[d["condition"] == cond], "excess", filled="sig")
        size_axis(ax, d["size"])
        ax.set_ylim(-lim * 0.25, lim)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
        ax.set_title(f"{title}: other items", fontsize=10)
        _style_axes(ax)
        if j > 1:
            ax.set_yticklabels([])
    axes[1].set_ylabel("Extra errors vs control\n(new minus fixed, share of items)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("Parameters | Claude", fontsize=9)
    sig = Line2D([], [], color="#55544e", marker="o", markerfacecolor="white", linestyle="none", markersize=7,
                 label="Hollow (right four panels): not significant, McNemar p >= 0.05")
    fig.legend(handles=legend_handles([sig]), loc="lower center", ncol=5, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 0.05))
    fig.text(0.5, 0.01, MOE_NOTE, ha="center", fontsize=8, color="#55544e")
    fig.suptitle("Errors: ungated baseline, and errors on the non-target items of gated lists", fontsize=12)
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--analysis", type=Path, default=Path("results/compare_analysis"))
    p.add_argument("--trials", type=Path, default=Path("results/compare_all_gating_trials.csv"))
    p.add_argument("--baseline", type=Path, nargs="+",
                   default=[Path("results/scores.csv"), Path("results/compare_baseline_scores.csv"),
                            Path("results/claude_baseline_scores.csv")])
    p.add_argument("--out-dir", type=Path, default=Path("results/compare_analysis/plots"))
    args = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    info = model_info()
    fol = pd.read_csv(args.analysis / "q2_followed.csv")
    q1 = pd.read_csv(args.analysis / "q1_nontarget.csv")
    trials = pd.read_csv(args.trials, low_memory=False)
    trials["model"] = trials["model_key"].map(model_label)
    trials = add_order(trials) if "order" not in trials else trials
    keys = [k for k in trials["model_key"].unique() if model_label(k) in info]
    base = baseline_accuracy(args.baseline, keys)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_followed(fol, info, args.out_dir / "family_gate_followed.png")
    plot_reference_failures(trials, info, args.out_dir / "family_reference_failures.png")
    plot_errors(q1, base, info, args.out_dir / "family_errors.png")
    print("Wrote family_gate_followed.png, family_reference_failures.png and family_errors.png to", args.out_dir)
    print("\nBaseline accuracy (chat):")
    print((base["k"] / base["n"] * 100).round(2).to_string())


if __name__ == "__main__":
    main()
