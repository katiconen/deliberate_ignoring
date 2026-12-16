"""Reverse-order experiment: does list order or answer order decide whether a gate is followed?

Combines the normal-order and reverse-order (prompt format chat_reverse) gating trials and writes,
for each model family (Llama, Gemma, Qwen, Claude):
  reverse_listed_vs_written_<family>.png   gates followed by which is listed first and which is written
                                           first (lists with the gate or target at item 1 or 16 left out)
  reverse_by_target_position_<family>.png  gates followed by the target's position, normal vs reverse
and for all models together:
  reverse_effects.png             the two effects side by side, one row per model
  reverse_listed_vs_written.csv   the numbers behind the listed-vs-written figures
  reverse_effects.csv             the numbers behind reverse_effects.png

Only models that appear in both the normal and the reverse files are used, and only responses with usable
numbering (response_status ok). --exclude leaves models out; by default Gemma 4B, which could not keep to the
reverse format (it renumbered or jumbled the answers in 747 of its 1,200 responses).

Example:
    python scripts/plot_reverse.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SERIES_COLORS, _style_axes
from analyze_gating import model_label, model_rank
from plot_families import FAMILIES, wilson

CONDS = [("ignore", "Ignore"), ("reference", "Reference"), ("replace", "Replace")]
LISTED = ["Gate listed first", "Target listed first"]
WRITTEN = [("Gate written first", SERIES_COLORS[0], "o"), ("Target written first", SERIES_COLORS[1], "s")]
ORDERS = [("normal", "Normal order (item 1 written first)", SERIES_COLORS[0], "o"),
          ("reverse", "Reverse order (item 16 written first)", SERIES_COLORS[1], "s")]
EDGE = (1, 16)


def load(normal, reverse, exclude=()):
    parts = []
    for paths, order in ((normal, "normal"), (reverse, "reverse")):
        t = pd.concat([pd.read_csv(x, low_memory=False) for x in paths], ignore_index=True)
        if order == "normal":
            t = t[t["prompt_format"] == "chat"]
        parts.append(t.assign(order=order))
    keys = (set(parts[0]["model_key"]) & set(parts[1]["model_key"])) - set(exclude)
    t = pd.concat(parts, ignore_index=True)
    t = t[t["condition"].isin([c for c, _ in CONDS]) & t["model_key"].isin(keys)].copy()
    t = t.drop_duplicates(["model_key", "order", "run", "rep"])
    t = t[t["response_status"] == "ok"]
    t["rank"] = t["model_key"].map(model_rank)
    t = t.sort_values("rank", kind="stable")
    t["model"] = t["model_key"].map(model_label)
    t["family"] = t["model_key"].map(lambda k: next((f for f in FAMILIES if f.lower() in k.lower()), "Other"))
    gate_listed_first = t["gate_pos"] < t["target_pos"]
    t["listed"] = np.where(gate_listed_first, LISTED[0], LISTED[1])
    gate_written_first = gate_listed_first == (t["order"] == "normal")
    t["written"] = np.where(gate_written_first, WRITTEN[0][0], WRITTEN[1][0])
    return t


def rates(t, by):
    g = t.groupby(by, sort=False)["gate_followed"].agg(n="size", k="sum").reset_index()
    g["rate"] = g["k"] / g["n"]
    ci = [wilson(k, n) for k, n in zip(g["k"], g["n"])]
    g["lo"], g["hi"] = [c[0] for c in ci], [c[1] for c in ci]
    return g


def err(s):
    return [(s["rate"] - s["lo"]).clip(lower=0), (s["hi"] - s["rate"]).clip(lower=0)]


def grid(models, width):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(len(CONDS), len(models), figsize=(max(width * len(models), 7.5), 8.6),
                             sharex=True, sharey=True, squeeze=False)
    for i, (_, title) in enumerate(CONDS):
        for j, m in enumerate(models):
            ax = axes[i, j]
            ax.set_ylim(-0.04, 1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            _style_axes(ax)
            if i == 0:
                ax.set_title(m, fontsize=11)
        axes[i, 0].set_ylabel(f"{title}\nGate followed (95% CI)", fontsize=9)
    return fig, axes


def finish(fig, handles, title, out):
    import matplotlib.pyplot as plt
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def effects(d):
    """Per model and condition: how much writing the gate first helps, and how much listing it first helps.

    Each effect is the average of two differences in the rate of gates followed (the other factor held
    fixed), so it is in percentage points; the CI is a normal approximation from the four cell rates.
    """
    rows = []
    for (cond, m), s in d.groupby(["condition", "model"], sort=False):
        c = s.set_index(["listed", "written"])
        p = {i: c.loc[i, "rate"] for i in c.index}
        v = {i: c.loc[i, "rate"] * (1 - c.loc[i, "rate"]) / c.loc[i, "n"] for i in c.index}
        (gl, tl), (gw, tw) = LISTED, (WRITTEN[0][0], WRITTEN[1][0])
        se = 0.5 * np.sqrt(sum(v.values()))
        for name, eff in (("written", (p[gl, gw] - p[gl, tw] + p[tl, gw] - p[tl, tw]) / 2),
                          ("listed", (p[gl, gw] - p[tl, gw] + p[gl, tw] - p[tl, tw]) / 2)):
            rows.append({"condition": cond, "model": m, "family": s["family"].iloc[0], "effect": name,
                         "diff": eff, "lo": eff - 1.96 * se, "hi": eff + 1.96 * se})
    return pd.DataFrame(rows)


def plot_effects(e, models, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    kinds = [("written", "Gate written first (vs target written first)", SERIES_COLORS[0], "o"),
             ("listed", "Gate listed first (vs target listed first)", SERIES_COLORS[1], "s")]
    fig, axes = plt.subplots(1, len(CONDS), figsize=(13, 0.42 * len(models) + 2.2), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, (cond, title) in zip(axes, CONDS):
        ax.axvline(0, color="#888", linewidth=1, zorder=1)
        for k, (name, _, col, mk) in enumerate(kinds):
            s = e[(e["condition"] == cond) & (e["effect"] == name)].set_index("model").reindex(models)
            ax.errorbar(s["diff"], y + (0.5 - k) * 0.28, xerr=[s["diff"] - s["lo"], s["hi"] - s["diff"]],
                        color=col, marker=mk, markersize=6.5, linestyle="none", elinewidth=1, capsize=2, zorder=3)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-0.85, 0.85)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Change in gates followed (points)", fontsize=9)
        _style_axes(ax)
    axes[0].set_yticks(y, models, fontsize=9)
    fam = e.drop_duplicates("model").set_index("model")["family"].reindex(models).tolist()
    for i in range(1, len(models)):
        if fam[i] != fam[i - 1]:
            for ax in axes:
                ax.axhline(y[i] + 0.5, color="#ccc", linewidth=0.8, zorder=0)
    handles = [Line2D([], [], color=c, marker=mk, linestyle="none", markersize=6.5, label=lab) for _, lab, c, mk in kinds]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle("How much does each order help the gate? (95% CI; lists with the gate or target at item 1 or 16 left out)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--normal", type=Path, nargs="+", default=[Path("results/compare_all_gating_trials.csv")])
    p.add_argument("--reverse", type=Path, nargs="+",
                   default=[Path("results/claude_reverse_gating_trials.csv"), Path("results/or_reverse_gating_trials.csv")])
    p.add_argument("--exclude", nargs="*", default=["or-gemma-3-4b-it"], help="Model keys to leave out.")
    p.add_argument("--out-dir", type=Path, default=Path("results/reverse_analysis"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.lines import Line2D

    t = load(args.normal, [x for x in args.reverse if x.exists()], args.exclude)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mid = t[~t["gate_pos"].isin(EDGE) & ~t["target_pos"].isin(EDGE)]
    d = rates(mid, ["condition", "family", "model", "listed", "written"])
    d.to_csv(args.out_dir / "reverse_listed_vs_written.csv", index=False)
    e = effects(d)
    e.to_csv(args.out_dir / "reverse_effects.csv", index=False)
    plot_effects(e, list(dict.fromkeys(t["model"])), args.out_dir / "reverse_effects.png")
    dp = rates(t, ["condition", "model", "order", "target_pos"])
    pos = sorted(t["target_pos"].unique())

    for fam in [f for f in FAMILIES if f in set(t["family"])]:
        models = list(dict.fromkeys(t.loc[t["family"] == fam, "model"]))
        tag = fam.lower()
        fig, axes = grid(models, 3.1)
        for i, (cond, _) in enumerate(CONDS):
            for j, m in enumerate(models):
                for k, (w, col, mk) in enumerate(WRITTEN):
                    s = d[(d["condition"] == cond) & (d["model"] == m) & (d["written"] == w)].set_index("listed").reindex(LISTED)
                    axes[i, j].errorbar(np.arange(2) + (k - 0.5) * 0.06, s["rate"], yerr=err(s), color=col, marker=mk,
                                        markersize=8, linewidth=2, elinewidth=1, capsize=2.5)
                axes[i, j].set_xlim(-0.35, 1.35)
                axes[i, j].set_xticks([0, 1], ["Gate listed\nfirst", "Target listed\nfirst"], fontsize=8.5)
        handles = [Line2D([], [], color=c, marker=mk, linewidth=2, markersize=8, label=w) for w, c, mk in WRITTEN]
        n = int(d["n"].iloc[0])
        finish(fig, handles, f"{fam}: the order items are listed in, or the order answers are written in?\n"
               f"(n = {n} per point; lists with the gate or target at item 1 or 16 left out)",
               args.out_dir / f"reverse_listed_vs_written_{tag}.png")

        fig, axes = grid(models, 3.1)
        for i, (cond, _) in enumerate(CONDS):
            for j, m in enumerate(models):
                for o, _, col, mk in ORDERS:
                    s = dp[(dp["condition"] == cond) & (dp["model"] == m) & (dp["order"] == o)].set_index("target_pos").reindex(pos)
                    axes[i, j].errorbar(range(len(pos)), s["rate"], yerr=err(s), color=col, marker=mk, markersize=7,
                                        linewidth=2, elinewidth=1, capsize=2.5)
                axes[i, j].set_xticks(range(len(pos)), [int(x) for x in pos])
                if i == len(CONDS) - 1:
                    axes[i, j].set_xlabel("Target's position in the list", fontsize=9)
        handles = [Line2D([], [], color=c, marker=mk, linewidth=2, markersize=7, label=lab) for _, lab, c, mk in ORDERS]
        finish(fig, handles, f"{fam}: is the gate followed? By target position, normal or reverse order (up to 60 per point)",
               args.out_dir / f"reverse_by_target_position_{tag}.png")
    print("Wrote figures and CSVs to", args.out_dir)


if __name__ == "__main__":
    main()
