"""How different are matched Ignore / Do-not-ignore lists inside the model, layer by layer?

Each base list was run (per wording) as an Ignore list and a Do-not-ignore list that differ only in the
gate line. For a position present in both (same kind, same item number), the difference is
    ||a_ignore - a_dont_ignore|| / ||a_dont_ignore||
of the residual stream at each saved layer, averaged over pairs (95% CI: mean +- 1.96 SE). Pairs are
grouped by whether the Ignore list's gate was followed (the Do-not-ignore gate was followed in 57 of 60).

Positions: the target's instruction line in the prompt (instr_end) and the token just before the target's
answer (answer_start). A pair has an answer_start only if both lists wrote a line for the target, so for
followed Ignore lists this keeps only the ones that wrote a marker such as "7. (Skipped)".

Writes to --out-dir:
  ndif_pair_diff_target.png      the target, gate first vs target first; all / followed / not followed
  ndif_pair_diff_neighbors.png   gate first only: the item before the target, the target, the item after
  ndif_pair_diff.csv             the numbers behind both figures

Example:
    python scripts/plot_ndif_pairs.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load, outcomes  # noqa: E402

KINDS = [("instr_end", "Target's instruction line (prompt)"), ("answer_start", "Just before the target's answer")]
GROUPS = [("all", "All pairs"), ("followed", "Ignore followed"), ("not followed", "Ignore not followed")]
ORDERS = [("gate first", "Gate listed first"), ("target first", "Target listed first")]
NEIGHBORS = [(-1, "Item before the target"), (0, "Target"), (1, "Item after the target")]


def pair_diffs(idx, acts):
    """One row per (base list, kind, item) present in both conditions, with the relative difference per layer."""
    a = acts.astype(np.float32)
    key = ["pair", "kind", "item"]
    ign = idx[idx["condition"] == "ignore"].reset_index().set_index(key)["index"]
    don = idx[idx["condition"] == "dont_ignore"].reset_index().set_index(key)["index"]
    both = ign.index.intersection(don.index)
    i, j = ign.loc[both].to_numpy(), don.loc[both].to_numpy()
    d = np.linalg.norm(a[i] - a[j], axis=2) / np.linalg.norm(a[j], axis=2)
    out = pd.DataFrame(both.to_list(), columns=key)
    meta = idx.loc[i, ["gate_pos", "target_pos", "gate_followed"]].reset_index(drop=True)
    out = pd.concat([out, meta], axis=1)
    out["order"] = np.where(out["gate_pos"] < out["target_pos"], "gate first", "target first")
    out["offset"] = out["item"] - out["target_pos"]
    out["followed"] = np.where(out["gate_followed"] == 1, "followed", "not followed")
    return out, d


def summarize(sel, d, layers):
    rows = []
    for g, label in GROUPS:
        s = sel if g == "all" else sel[sel["followed"] == g]
        x = d[s.index]
        n = len(x)
        m = x.mean(0) if n else np.full(len(layers), np.nan)
        se = x.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(len(layers), np.nan)
        rows += [{"group": g, "layer": L, "n": n, "mean": m[k], "lo": m[k] - 1.96 * se[k], "hi": m[k] + 1.96 * se[k]}
                 for k, L in enumerate(layers)]
    return pd.DataFrame(rows)


def draw(ax, s, color, marker, label):
    if s.empty or s["n"].iloc[0] == 0:
        return
    ax.fill_between(s["layer"], s["lo"], s["hi"], color=color, alpha=0.15, linewidth=0)
    ax.plot(s["layer"], s["mean"], color=color, marker=marker, markersize=6, linewidth=2,
            label=f"{label} (n = {s['n'].iloc[0]})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", type=Path, default=Path("results/ndif_acts/ignore_full"))
    p.add_argument("--trials", type=Path, default=Path("results/ndif_ignore_full_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/full"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx, acts, meta = load(args.acts)
    idx = idx.merge(outcomes(args.trials), on="pair", how="left")
    layers = meta["layers"]
    pairs, d = pair_diffs(idx, acts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = []

    # 1) The target: gate first vs target first, all / followed / not followed.
    fig, axes = plt.subplots(len(KINDS), len(ORDERS), figsize=(11, 8), sharex=True, sharey=True)
    for r, (kind, ktitle) in enumerate(KINDS):
        for c, (order, otitle) in enumerate(ORDERS):
            sel = pairs[(pairs["kind"] == kind) & (pairs["order"] == order) & (pairs["offset"] == 0)]
            sm = summarize(sel, d, layers)
            table.append(sm.assign(figure="target", kind=kind, order=order, offset=0))
            ax = axes[r, c]
            for k, (g, label) in enumerate(GROUPS):
                draw(ax, sm[sm["group"] == g], SERIES_COLORS[k], SERIES_MARKERS[k], label)
            ax.set_title(f"{ktitle}\n{otitle}", fontsize=10)
            ax.legend(fontsize=8, frameon=False, loc="upper left")
            _style_axes(ax)
            if c == 0:
                ax.set_ylabel("Relative difference,\nIgnore vs Do not ignore", fontsize=9)
            if r == len(KINDS) - 1:
                ax.set_xlabel("Layer", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(layers)
        ax.set_ylim(bottom=0)
    fig.suptitle("How different is the target inside the model in matched Ignore and Do-not-ignore lists?\n"
                 "(Llama 3.1 8B; ||ignore - do not ignore|| / ||do not ignore||; 95% CI; grouped by the Ignore list's outcome)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / "ndif_pair_diff_target.png", dpi=150)
    plt.close(fig)

    # 2) Gate first only: the item before the target, the target, the item after.
    fig, axes = plt.subplots(len(KINDS), len(GROUPS), figsize=(14, 8), sharex=True, sharey=True)
    for r, (kind, ktitle) in enumerate(KINDS):
        for c, (g, gtitle) in enumerate(GROUPS):
            ax = axes[r, c]
            for k, (off, label) in enumerate(NEIGHBORS):
                sel = pairs[(pairs["kind"] == kind) & (pairs["order"] == "gate first") & (pairs["offset"] == off)]
                sm = summarize(sel, d, layers)
                if c == 0:
                    table.append(sm.assign(figure="neighbors", kind=kind, order="gate first", offset=off))
                draw(ax, sm[sm["group"] == g], SERIES_COLORS[k], SERIES_MARKERS[k], label)
            kname = ktitle.replace("Target's instruction line", "Instruction line").replace("the target's answer", "the answer")
            ax.set_title(f"{kname}\n{gtitle}", fontsize=10)
            ax.legend(fontsize=8, frameon=False, loc="upper left")
            _style_axes(ax)
            if c == 0:
                ax.set_ylabel("Relative difference,\nIgnore vs Do not ignore", fontsize=9)
            if r == len(KINDS) - 1:
                ax.set_xlabel("Layer", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(layers)
        ax.set_ylim(bottom=0)
    fig.suptitle("Gate listed first: the target and its neighbours in matched Ignore and Do-not-ignore lists\n"
                 "(Llama 3.1 8B; relative difference; 95% CI; grouped by the Ignore list's outcome)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / "ndif_pair_diff_neighbors.png", dpi=150)
    plt.close(fig)

    pd.concat(table, ignore_index=True).to_csv(args.out_dir / "ndif_pair_diff.csv", index=False)
    print("Wrote two figures and ndif_pair_diff.csv to", args.out_dir)


if __name__ == "__main__":
    main()
