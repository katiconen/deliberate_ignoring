"""Does the gate set the target apart from the other items after it, in the prompt or in the answers?

In each list with the gate listed first, at one kind of position (--kind), this takes the cosine distance (1 - cosine similarity) of the residual stream, layer by layer:
  target vs non-target   the target against each non-target item after the gate, averaged
  non-target pairs       every two non-target items after the gate, averaged
and their gap (target vs non-target minus non-target pairs). A positive gap means the target sits farther from
the other post-gate items than they sit from each other.

The target is a random item, but the comparison is not perfectly balanced: the target's distances span other
gaps in position than the non-target pairs do, and line-end tokens differ ("?\\n", ".\\n", and no line break on
item 16; by default item 16 is left out, see --drop-items). The Do-not-ignore list of each pair has the same items in the same places and a gate that also names
the target, so the Ignore gap minus the Do-not-ignore gap is the part that comes from the gate saying "ignore".

Positions (--kind):
  instr_end     the instruction lines in the prompt (default)
  after_number  in the answers, right after each item's number, where the model decides what to write
                (answer_start, or the number's last token when the line is empty, as in "7." alone)
  answer_end    in the answers, the last token of each answer line
In the answers, "after the gate" means the answer lines for items after the gate. A list is used only if it
wrote a line for the target. There the target's line reflects what the model did (an empty "7." or a skip
marker in followed Ignore lists, an answer in Do-not-ignore lists), so the Ignore minus Do-not-ignore gap
mixes the instruction with the behaviour, and token identity differs (".\n" on an empty line, a space
before a number).

Writes to --out-dir (no suffix for instr_end, "_<kind>" otherwise):
  ndif_target_distance<suffix>.png   distances; gaps by condition; Ignore minus Do-not-ignore gap by outcome
  ndif_target_distance<suffix>.csv   the numbers
CIs: mean +- 1.96 SE over base lists (each base list's wordings averaged first).

Example:
    python scripts/plot_ndif_target_distance.py
    python scripts/plot_ndif_target_distance.py --kind after_number
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load, outcomes  # noqa: E402

CONDS = [("ignore", "Ignore"), ("dont_ignore", "Do not ignore")]


def per_list(idx, acts, kind="instr_end"):
    """One row per gate-first list: mean cosine distances per layer (arrays) and list info."""
    rows = []
    sel = idx[(idx["kind"] == kind) & (idx["gate_pos"] < idx["target_pos"])]
    for run, g in sel.groupby("run", sort=False):
        gp, tp = g["gate_pos"].iloc[0], g["target_pos"].iloc[0]
        after = g[g["item"] > gp]
        t = after.index[after["item"] == tp]
        nt = after.index[after["item"] != tp].to_numpy()
        if len(t) != 1 or len(nt) < 2:
            continue
        v = acts[np.concatenate([t, nt])].astype(np.float32)
        v /= np.linalg.norm(v, axis=2, keepdims=True)
        tgt = 1 - np.einsum("ld,nld->nl", v[0], v[1:]).mean(0)
        pairs = 1 - np.mean([np.einsum("ld,ld->l", v[1 + i], v[1 + j]) for i, j in combinations(range(len(nt)), 2)], 0)
        rows.append({"run": run, "pair": g["pair"].iloc[0], "base_list": g["base_list"].iloc[0],
                     "condition": g["condition"].iloc[0], "gate_followed": g["gate_followed"].iloc[0],
                     "n_nontarget": len(nt), "target": tgt, "nontarget": pairs})
    return pd.DataFrame(rows)


def mean_ci(vals, groups):
    """Mean over base lists (values averaged within a base list first), +- 1.96 SE. vals: [n, L]."""
    df = pd.DataFrame(vals).groupby(np.asarray(groups)).mean()
    m, se = df.mean().to_numpy(), df.std(ddof=1).to_numpy() / np.sqrt(len(df))
    return m, m - 1.96 * se, m + 1.96 * se, len(df)


def line(ax, layers, stats, color, marker, label, dashed=False):
    m, lo, hi, n = stats
    ax.fill_between(layers, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(layers, m, color=color, marker=marker, markersize=6, linewidth=2, linestyle="--" if dashed else "-",
            markerfacecolor="white" if dashed else color, label=label)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", type=Path, default=Path("results/ndif_acts/ignore_full"))
    p.add_argument("--trials", type=Path, default=Path("results/ndif_ignore_full_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/full"))
    p.add_argument("--kind", choices=["instr_end", "after_number", "answer_end"], default="instr_end")
    p.add_argument("--drop-items", type=int, nargs="*", default=[16],
                   help="Leave out these items, and lists whose target is one of them (default 16, the only line "
                        "whose last token has no line break). Pass nothing to keep every item.")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx, acts, meta = load(args.acts)
    idx = idx.merge(outcomes(args.trials), on="pair", how="left")
    if args.drop_items:
        idx = idx[~idx["item"].isin(args.drop_items) & ~idx["target_pos"].isin(args.drop_items)]
    if args.kind == "after_number":
        from plot_ndif_prompt_answer import add_after_number
        idx = add_after_number(idx)
    where = {"instr_end": "instruction lines in the prompt", "after_number": "answers, right after each number",
             "answer_end": "answers, end of each line"}[args.kind]
    suffix = "" if args.kind == "instr_end" else f"_{args.kind}"
    layers = meta["layers"]
    d = per_list(idx, acts, args.kind)
    rows = []

    def record(name, stats):
        m, lo, hi, n = stats
        rows.extend({"series": name, "layer": L, "mean": m[k], "lo": lo[k], "hi": hi[k], "n_base_lists": n}
                    for k, L in enumerate(layers))
        return stats

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    for k, (cond, label) in enumerate(CONDS):
        s = d[d["condition"] == cond]
        for col, dashed, what in (("target", False, "target vs non-target"), ("nontarget", True, "non-target pairs")):
            st = record(f"{cond}: {what}", mean_ci(np.stack(s[col]), s["base_list"]))
            line(axes[0], layers, st, SERIES_COLORS[k], SERIES_MARKERS[k], f"{label}: {what}", dashed)
        gap = np.stack(s["target"]) - np.stack(s["nontarget"])
        line(axes[1], layers, record(f"{cond}: gap", mean_ci(gap, s["base_list"])), SERIES_COLORS[k],
             SERIES_MARKERS[k], f"{label} ({len(s)} lists)")
    axes[0].set_title("Cosine distance between items after the gate", fontsize=10.5)
    axes[0].set_ylabel("Cosine distance (1 - cos)", fontsize=9)
    axes[1].set_title("Gap: target vs non-target minus non-target pairs", fontsize=10.5)
    axes[1].set_ylabel("Difference in cosine distance", fontsize=9)

    # Ignore gap minus Do-not-ignore gap, per pair, by the Ignore list's outcome.
    w = d.pivot_table(index="pair", columns="condition", values="run", aggfunc="first").dropna()
    by_run = d.set_index("run")
    gap = lambda r: by_run.loc[r, "target"] - by_run.loc[r, "nontarget"]  # noqa: E731
    diff = pd.DataFrame({"pair": w.index, "delta": [gap(a) - gap(b) for a, b in zip(w["ignore"], w["dont_ignore"])],
                         "followed": [by_run.loc[a, "gate_followed"] for a in w["ignore"]],
                         "base_list": [by_run.loc[a, "base_list"] for a in w["ignore"]]})
    for k, (sel, label) in enumerate([(diff, "All pairs"), (diff[diff["followed"] == 1], "Ignore followed"),
                                      (diff[diff["followed"] == 0], "Ignore not followed")]):
        st = record(f"ignore minus dont_ignore gap: {label}", mean_ci(np.stack(sel["delta"]), sel["base_list"]))
        line(axes[2], layers, st, SERIES_COLORS[k], SERIES_MARKERS[k], f"{label} ({len(sel)} pairs)")
    axes[2].set_title("Ignore gap minus Do-not-ignore gap (same list)", fontsize=10.5)
    axes[2].set_ylabel("Difference in gap", fontsize=9)
    for ax in axes:
        ax.set_xticks(layers)
        ax.set_xlabel("Layer", fontsize=9)
        ax.legend(fontsize=7.5, frameon=False)
        _style_axes(ax)
    for ax in axes[1:]:
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
    dropped = f"; item {', '.join(map(str, args.drop_items))} left out" if args.drop_items else ""
    fig.suptitle("Is the target set apart from the other items after the gate? (Llama 3.1 8B, gate listed first, "
                 f"{where}{dropped}; 95% CI over base lists)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / f"ndif_target_distance{suffix}.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(args.out_dir / f"ndif_target_distance{suffix}.csv", index=False)
    print(f"Wrote ndif_target_distance{suffix}.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
