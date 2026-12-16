"""Is item 1 special? Gate-followed rates with item 1 as the gate or the target, vs other positions.

A gate at item 1 always comes before its target, and a target at item 1 always comes before its
gate, so each is compared with lists in the same order where neither is item 1:

  gate first:    gate at item 1 (n = 60 per model and condition)   vs gate at item 4 or later (n = 120)
  target first:  target at item 1 (n = 60)                         vs target at item 4 or later (n = 120)

Writes item1_followed.csv to --out-dir and item1_gate_followed.png to its plots/ folder.

Example:
    python scripts/plot_item1.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SERIES_COLORS, _style_axes
from analyze_gating import model_label
from plot_families import CONDITIONS, wilson

ROWS = [("gate_first", "gate_pos", "Gate first", "Gate"), ("target_first", "target_pos", "Target first", "Target")]
STYLE = {True: (SERIES_COLORS[1], "s"), False: (SERIES_COLORS[0], "o")}


def summarize(t):
    t = t[t["condition"].isin([c for c, _ in CONDITIONS]) & t["gate_followed"].notna()].copy()
    t["model"] = t["model_key"].map(model_label)
    gate_first = t["gate_pos"] < t["target_pos"]
    t["order"] = np.where(gate_first, "gate_first", "target_first")
    t["item1"] = t[["gate_pos", "target_pos"]].min(axis=1) == 1
    g = t.groupby(["model", "condition", "order", "item1"], sort=False)["gate_followed"]
    out = g.agg(n="size", k="sum").reset_index()
    out["rate"] = out["k"] / out["n"]
    ci = [wilson(k, n) for k, n in zip(out["k"], out["n"])]
    out["ci_low"], out["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return out


def plot(d, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    models = list(d["model"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), sharex=True, sharey=True)
    for i, (order, _, title, role) in enumerate(ROWS):
        for j, (cond, cond_title) in enumerate(CONDITIONS):
            ax = axes[i, j]
            for item1 in (False, True):
                s = d[(d["condition"] == cond) & (d["order"] == order) & (d["item1"] == item1)]
                s = s.set_index("model").reindex(models)
                x = np.arange(len(models)) + (0.17 if item1 else -0.17)
                col, mk = STYLE[item1]
                ax.errorbar(x, s["rate"], yerr=[(s["rate"] - s["ci_low"]).clip(lower=0),
                                                (s["ci_high"] - s["rate"]).clip(lower=0)],
                            color=col, marker=mk, markersize=6.5, linestyle="none", elinewidth=1, capsize=2)
            ax.set_ylim(-0.04, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks(range(len(models)), models, rotation=90, fontsize=8)
            _style_axes(ax)
            if i == 0:
                ax.set_title(cond_title, fontsize=11)
        axes[i, 0].set_ylabel(f"{title}\nGate followed (95% CI)", fontsize=9)
    h = [Line2D([], [], color=STYLE[True][0], marker=STYLE[True][1], linestyle="none", markersize=7,
                label="Item 1 is the gate (top row) or the target (bottom row), n = 60"),
         Line2D([], [], color=STYLE[False][0], marker=STYLE[False][1], linestyle="none", markersize=7,
                label="Neither is item 1, n = 120")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle("Is the gate followed when item 1 is involved?", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=Path, default=Path("results/compare_all_gating_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/compare_analysis"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    d = summarize(pd.read_csv(args.trials, low_memory=False))
    (args.out_dir / "plots").mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out_dir / "item1_followed.csv", index=False)
    plot(d, args.out_dir / "plots" / "item1_gate_followed.png")
    for order, _, title, role in ROWS:
        w = d[d["order"] == order].assign(
            col=lambda x: x["item1"].map({True: f"{role} = item 1", False: "other"}))
        print(f"\n{title}: % of gates followed")
        print((w.pivot(index="model", columns=["condition", "col"], values="rate")
               .reindex(index=d["model"].unique())
               .reindex(columns=pd.MultiIndex.from_product([[c for c, _ in CONDITIONS], [f"{role} = item 1", "other"]]))
               * 100).round(0).to_string())


if __name__ == "__main__":
    main()
