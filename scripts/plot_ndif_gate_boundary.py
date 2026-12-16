"""Does the gate (or the target) act as a boundary? Distance across it vs between other items two apart.

The centre item is the gate (--center gate, default) or the target (--center target). For each list whose
centre has an item before and after it (at 4, 7, 10 or 13), this takes the cosine distance (1 - cosine
similarity) of the residual stream, layer by layer:
  across the centre the item just before the centre vs the item just after it (two positions apart)
  control pairs     items two positions apart (i and i + 2) where none of i, i + 1, i + 2 is the gate or the
                    target, averaged within the list
  matched control   the control pairs at the same positions as the across-the-centre pair, from other lists of
                    the same condition and selection (a check that list position is not what makes the difference)
--order restricts the lists to gate first, target first, or both (default).
Item 16 is left out (its last token has no line break). Gaps are across the gate minus a control; the
Do-not-ignore twin of each list has the same items in the same places, so the Ignore gap minus the
Do-not-ignore gap is what "ignore" adds.

Positions (--kind): instr_end (instruction lines in the prompt, default), after_number (in the answers, right
after each item's number; answer_start, or the number's last token on an empty line), answer_end.

Writes to --out-dir as ndif_<center>_boundary[_<order>][_<kind>].png / .csv (no order suffix for both orders,
no kind suffix for instr_end): distances; gaps by condition; Ignore minus Do-not-ignore gap by outcome.
CIs: mean +- 1.96 SE over base lists (each base list's lists averaged first).

Example:
    python scripts/plot_ndif_gate_boundary.py
    python scripts/plot_ndif_gate_boundary.py --kind after_number
    python scripts/plot_ndif_gate_boundary.py --center target --order gate_first
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load, outcomes  # noqa: E402
from plot_ndif_target_distance import line, mean_ci  # noqa: E402

CONDS = [("ignore", "Ignore"), ("dont_ignore", "Do not ignore")]
LAST = 15  # item 16 left out


def cosdist(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return 1 - (a * b).sum(-1)


def per_list(idx, acts, kind, center="gate"):
    """Per list: distance across the centre item, the list's control pairs, and the control pairs by position."""
    rows, ctrl_by_pos = [], []
    for run, g in idx[idx["kind"] == kind].groupby("run", sort=False):
        gp, tp = int(g["gate_pos"].iloc[0]), int(g["target_pos"].iloc[0])
        row_of = dict(zip(g["item"].astype(int), g.index))
        vec = lambda i: acts[row_of[i]].astype(np.float32)  # noqa: E731
        info = {"run": run, "pair": g["pair"].iloc[0], "base_list": g["base_list"].iloc[0],
                "condition": g["condition"].iloc[0], "gate_followed": g["gate_followed"].iloc[0],
                "gate_pos": gp, "target_pos": tp}
        ctrl = []
        for i in range(1, LAST - 1):
            if {i, i + 1, i + 2} & {gp, tp} or i not in row_of or i + 2 not in row_of:
                continue
            dist = cosdist(vec(i), vec(i + 2))
            ctrl.append(dist)
            ctrl_by_pos.append({"condition": info["condition"], "i": i, "dist": dist})
        c = gp if center == "gate" else tp
        if 1 < c and c - 1 in row_of and c + 1 in row_of and c + 1 <= LAST and ctrl:
            rows.append({**info, "center": c, "across": cosdist(vec(c - 1), vec(c + 1)), "control": np.mean(ctrl, 0)})
    d = pd.DataFrame(rows)
    by_pos = pd.DataFrame(ctrl_by_pos).groupby(["condition", "i"])["dist"].apply(lambda s: np.mean(np.stack(s), 0))
    d["matched"] = [by_pos.get((cond, c - 1)) for cond, c in zip(d["condition"], d["center"])]
    return d[d["matched"].notna()].reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", type=Path, default=Path("results/ndif_acts/ignore_full"))
    p.add_argument("--trials", type=Path, default=Path("results/ndif_ignore_full_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/full"))
    p.add_argument("--kind", choices=["instr_end", "after_number", "answer_end"], default="instr_end")
    p.add_argument("--center", choices=["gate", "target"], default="gate")
    p.add_argument("--order", choices=["both", "gate_first", "target_first"], default="both")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx, acts, meta = load(args.acts)
    idx = idx.merge(outcomes(args.trials), on="pair", how="left")
    if args.order != "both":
        idx = idx[(idx["gate_pos"] < idx["target_pos"]) == (args.order == "gate_first")]
    if args.kind == "after_number":
        from plot_ndif_prompt_answer import add_after_number
        idx = add_after_number(idx)
    where = {"instr_end": "instruction lines in the prompt", "after_number": "answers, right after each number",
             "answer_end": "answers, end of each line"}[args.kind]
    suffix = ("" if args.order == "both" else f"_{args.order}") + ("" if args.kind == "instr_end" else f"_{args.kind}")
    cname = args.center
    layers = meta["layers"]
    d = per_list(idx, acts, args.kind, args.center)
    rows = []

    def record(name, stats):
        m, lo, hi, n = stats
        rows.extend({"series": name, "layer": L, "mean": m[k], "lo": lo[k], "hi": hi[k], "n_base_lists": n}
                    for k, L in enumerate(layers))
        return stats

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    for k, (cond, label) in enumerate(CONDS):
        s = d[d["condition"] == cond]
        for col, dashed, what in (("across", False, f"across the {cname}"), ("control", True, "control pairs")):
            st = record(f"{cond}: {what}", mean_ci(np.stack(s[col]), s["base_list"]))
            line(axes[0], layers, st, SERIES_COLORS[k], SERIES_MARKERS[k], f"{label}: {what}", dashed)
        for col, dashed, what in (("control", False, "vs control pairs"), ("matched", True, "vs matched control")):
            gap = np.stack(s["across"]) - np.stack(s[col])
            st = record(f"{cond}: gap {what}", mean_ci(gap, s["base_list"]))
            line(axes[1], layers, st, SERIES_COLORS[k], SERIES_MARKERS[k], f"{label} {what} ({len(s)} lists)", dashed)
    axes[0].set_title("Cosine distance between items two apart", fontsize=10.5)
    axes[0].set_ylabel("Cosine distance (1 - cos)", fontsize=9)
    axes[1].set_title(f"Gap: across the {cname} minus control", fontsize=10.5)
    axes[1].set_ylabel("Difference in cosine distance", fontsize=9)

    w = d.pivot_table(index="pair", columns="condition", values="run", aggfunc="first").dropna()
    b = d.set_index("run")
    gap = lambda r: b.loc[r, "across"] - b.loc[r, "control"]  # noqa: E731
    diff = pd.DataFrame({"delta": [gap(x) - gap(y) for x, y in zip(w["ignore"], w["dont_ignore"])],
                         "followed": [b.loc[x, "gate_followed"] for x in w["ignore"]],
                         "base_list": [b.loc[x, "base_list"] for x in w["ignore"]]})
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
    order = {"both": "", "gate_first": "gate listed first; ", "target_first": "target listed first; "}[args.order]
    fig.suptitle(f"Does the {cname} act as a boundary? (Llama 3.1 8B, {order}{cname} at 4, 7, 10 or 13; {where}; "
                 "item 16 left out; 95% CI over base lists)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / f"ndif_{cname}_boundary{suffix}.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(args.out_dir / f"ndif_{cname}_boundary{suffix}.csv", index=False)
    print(f"Wrote ndif_{cname}_boundary{suffix}.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
