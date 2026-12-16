"""Absolute or relative? Is the gate (target) coded as "item G" or as "k lines back", at lines after it?

At a given current item c, the gate's position G and the distance back to it k = c - G carry the same information,
and if the current position and either one are coded on a line, the other is a linear readout too, so linear
probes cannot tell them apart. What can is a pattern specific to one value: does "gate at 4" look alike at
different current items (absolute code), or does "gate 3 lines back" (relative code)?

For each layer: lines after the gate (or, for the target, after both gate and target), z-scored; each current
item's mean taken out (so "I am at item c" is gone); then optionally the linear code removed (each feature's linear
fit on G minus its item mean, which is also k minus its item mean up to sign). Mean pattern per (current item, G)
cell, from two halves of the base lists; similarity of two cells = dot product of one half's pattern with the
other half's (cross-validated, so noise does not add to it), averaged both ways, per feature, 50 random splits.
Only pairs of cells at different current items are compared, in three groups:
  same position, different distance   e.g. (c = 10, G = 4) and (c = 13, G = 4)
  same distance, different position   e.g. (c = 10, G = 4) and (c = 13, G = 7)
  neither                             the rest
Absolute code: same-position pairs are more alike than the rest. Relative code: same-distance pairs are.
Ranges are 2.5-97.5 percentiles over the splits (base-list sampling is only partly reflected).

Writes ndif_position_code.png / .csv to --out-dir.

Example:
    python scripts/ndif_position_code.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load  # noqa: E402

SETS = [("gate", "Gate: lines after the gate"), ("target", "Target: lines after gate and target")]
GROUPS = [("same_pos", "Same position, different distance"), ("same_dist", "Same distance, different position"),
          ("neither", "Neither")]
SPLITS = 50


def lines(idx, var):
    ins = idx[(idx["kind"] == "instr_end") & idx["item"].notna() & (idx["item"] != 16)
              & (idx["item"] != idx["gate_pos"]) & (idx["item"] != idx["target_pos"])]
    c, G, T = ins["item"], ins["gate_pos"], ins["target_pos"]
    sel = c > G if var == "gate" else c > np.maximum(G, T)
    d = ins[sel].copy()
    d["pos"] = (d["gate_pos"] if var == "gate" else d["target_pos"]).astype(int)
    d["c"] = d["item"].astype(int)
    d["dist"] = d["c"] - d["pos"]
    return d


def cell_means(Z, d, remove_linear):
    r = (d["pos"] - d.groupby("c")["pos"].transform("mean")).to_numpy(float)
    if remove_linear:
        beta = r @ Z / (r @ r)
        Z = Z - np.outer(r, beta)
    cells = d.groupby(["c", "pos"]).indices
    return {k: Z[v].mean(0) for k, v in cells.items() if len(v) >= 3}


def similarities(Zc, d, remove_linear, seed):
    rng = np.random.default_rng(seed)
    ug = np.unique(d["base_list"])
    bl = d["base_list"].to_numpy()
    out = {gname: [] for gname, _ in GROUPS}
    for _ in range(SPLITS):
        half = np.isin(bl, rng.permutation(ug)[: len(ug) // 2])
        A = cell_means(Zc[half], d[half], remove_linear)
        B = cell_means(Zc[~half], d[~half], remove_linear)
        keys = sorted(set(A) & set(B))
        MA, MB = np.stack([A[k] for k in keys]), np.stack([B[k] for k in keys])
        S = MA @ MB.T / Zc.shape[1]
        S = (S + S.T) / 2
        acc = {gname: [] for gname, _ in GROUPS}
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                (c1, p1), (c2, p2) = keys[i], keys[j]
                if c1 == c2:
                    continue
                grp = "same_pos" if p1 == p2 else ("same_dist" if c1 - p1 == c2 - p2 else "neither")
                acc[grp].append(S[i, j])
        for gname in out:
            out[gname].append(np.mean(acc[gname]))
    return {k: np.array(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", type=Path, default=Path("results/ndif_acts/ignore_full"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/full"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--conditions", nargs="+", help="Only these conditions (default: all in --acts).")
    p.add_argument("--tag", default="", help="Suffix for output file names, e.g. _reference.")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx, acts, meta = load(args.acts)
    if args.conditions:
        idx = idx[idx["condition"].isin(args.conditions)]  # keeps row numbers into acts
        assert len(idx), f"no rows for {args.conditions}"
    layers = meta["layers"]
    rows = []
    for var, _ in SETS:
        d = lines(idx, var).reset_index()
        X = acts[d["index"].to_numpy()].astype(np.float32)
        for li, L in enumerate(layers):
            Z = (X[:, li] - X[:, li].mean(0)) / (X[:, li].std(0) + 1e-6)
            Zc = Z - pd.DataFrame(Z).groupby(d["c"].to_numpy()).transform("mean").to_numpy()
            for remove in (False, True):
                sims = similarities(Zc, d, remove, args.seed)
                base = sims["neither"]
                for gname, _ in GROUPS:
                    diff = sims[gname] - base
                    rows.append({"variable": var, "layer": L, "linear_removed": remove, "group": gname,
                                 "sim": sims[gname].mean(), "minus_neither": diff.mean(),
                                 "lo": np.percentile(diff, 2.5), "hi": np.percentile(diff, 97.5), "n_lines": len(d)})
                print(f"{var:6s} layer {L:2d} linear removed {remove!s:5s}: same pos "
                      f"{(sims['same_pos'] - base).mean():+.4f}, same dist {(sims['same_dist'] - base).mean():+.4f}",
                      flush=True)
    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / f"ndif_position_code{args.tag}.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for col, (var, vtitle) in enumerate(SETS):
        for row, remove in enumerate((False, True)):
            ax = axes[row, col]
            for k, (gname, glabel) in enumerate(GROUPS[:2]):
                r = res[(res["variable"] == var) & (res["linear_removed"] == remove) & (res["group"] == gname)]
                ax.errorbar(layers, r["minus_neither"], yerr=[r["minus_neither"] - r["lo"], r["hi"] - r["minus_neither"]],
                            color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=6, linewidth=2, capsize=2.5,
                            label=glabel)
            ax.axhline(0, color="#9c9b94", linewidth=0.8)
            ax.set_xticks(layers)
            what = "linear position code removed" if remove else "with the linear position code"
            ax.set_title(f"{vtitle}\n({what}; {r['n_lines'].iloc[0]} lines)", fontsize=10)
            ax.set_ylabel("Similarity minus 'neither' pairs\n(cross-validated, per feature)", fontsize=9)
            ax.legend(fontsize=8, frameon=False)
            _style_axes(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle((f"[{', '.join(args.conditions)}] " if args.conditions else "") + "Absolute or relative? Patterns shared across current items by same position vs same distance "
                 "(Llama 3.1 8B; current item's mean removed; range over 50 split halves)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.out_dir / f"ndif_position_code{args.tag}.png", dpi=150)
    plt.close(fig)
    print("Wrote ndif_position_code.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
