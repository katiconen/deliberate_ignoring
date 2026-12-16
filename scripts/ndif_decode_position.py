"""Exploratory: can a linear probe read out positions (the current item's, the gate's, the target's)?

Positions are confounded with each other and with content in this design (the gate and the target sit at 1, 4, 7,
10, 13 or 16; with the gate first, the target comes after it; every line's token sees the lines before it), so
this is a starting point, not a clean test. Each decoder comes with a baseline that shows what the obvious
confound alone gives.

Probe: ridge regression on z-scored residual-stream features, ridge strength chosen by an inner 3-fold split, 5
outer folds holding out whole base lists. Score: held-out R^2 (1 = perfect, 0 = no better than the training
mean; can go below 0). Item 16 is left out of line positions (its last token has no line break).

Decoders (instruction-line ends unless noted; both conditions, all lists unless noted):
  item_pos            the current item's position (1-15); 2400 lines sampled at random
  gate_at_end         the gate's position, at the last prompt token
  target_at_end       the target's position, at the last prompt token
  gate_after          the gate's position, at lines after the gate (gate already read); 2400 sampled
  gate_before         the same at lines before the gate (gate not read yet: only the current position, which
                      must be smaller than the gate's, helps); 2400 sampled
  target_named        the target's position, gate first, at lines between the gate and the target (the target
                      has been named by the gate but not listed yet)
Baseline for line decoders except item_pos (which has none): the same probe on the current item's position alone (one-hot). For the end-of-prompt
decoders: the probe on the other position (the target's for gate_at_end and vice versa) plus the wording.

Writes ndif_decode_position.png / .csv to --out-dir.

Example:
    python scripts/ndif_decode_position.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, _style_axes  # noqa: E402
from ndif_activations import load  # noqa: E402
from ndif_decode import folds, zscore  # noqa: E402

GRID = [1e-2, 1e-1, 1, 10, 100]
N_SAMPLE = 2400
DECODERS = [("item_pos", "Current item's position\n(instruction lines, items 1-15)"),
            ("gate_at_end", "Gate's position\n(last prompt token)"),
            ("target_at_end", "Target's position\n(last prompt token)"),
            ("gate_after", "Gate's position\n(lines after the gate)"),
            ("gate_before", "Gate's position\n(lines before the gate: not read yet)"),
            ("target_named", "Target's position, gate first\n(lines between gate and target)")]


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def ridge_preds(Xtr, ytr, Xte, lams):
    Xtr, Xte = zscore(Xtr, Xte)
    ym = ytr.mean()
    K = Xtr @ Xtr.T
    S, U = np.linalg.eigh(K)
    S = np.clip(S, 0, None)
    base = K.diagonal().mean()
    Ut = U.T @ (ytr - ym)
    Kte = Xte @ Xtr.T
    return [Kte @ (U @ (Ut / (S + lam * base))) + ym for lam in lams]


def cv_r2(X, y, groups, seed=0):
    rng = np.random.default_rng(seed)
    preds = np.full(len(y), np.nan)
    for te in folds(groups, 5, rng):
        tr = ~te
        inner = np.zeros(len(GRID))
        for ite in folds(groups[tr], 3, rng):
            for j, p in enumerate(ridge_preds(X[tr][~ite], y[tr][~ite], X[tr][ite], GRID)):
                inner[j] += r2(y[tr][ite], p)
        preds[te] = ridge_preds(X[tr], y[tr], X[te], [GRID[int(np.argmax(inner))]])[0]
    fold_r2 = [r2(y[te], preds[te]) for te in folds(groups, 5, np.random.default_rng(seed))]
    return r2(y, preds), float(np.std(fold_r2, ddof=1) / np.sqrt(len(fold_r2)))


def onehot(df, cols):
    return pd.get_dummies(df[cols].astype(str)).to_numpy(float)


def datasets(idx, seed):
    rng = np.random.default_rng(seed)
    ins = idx[(idx["kind"] == "instr_end") & idx["item"].notna() & (idx["item"] != 16)]
    end = idx[idx["kind"] == "prompt_end"]
    sample = lambda d: d.iloc[np.sort(rng.choice(len(d), min(N_SAMPLE, len(d)), replace=False))]  # noqa: E731
    gf = ins["gate_pos"] < ins["target_pos"]
    out = {
        "item_pos": (sample(ins), "item", None),
        "gate_at_end": (end, "gate_pos", ["target_pos", "wording"]),
        "target_at_end": (end, "target_pos", ["gate_pos", "wording"]),
        "gate_after": (sample(ins[ins["item"] > ins["gate_pos"]]), "gate_pos", ["item"]),
        "gate_before": (sample(ins[ins["item"] < ins["gate_pos"]]), "gate_pos", ["item"]),
        "target_named": (ins[gf & (ins["item"] > ins["gate_pos"]) & (ins["item"] < ins["target_pos"])],
                         "target_pos", ["item"]),
    }
    return out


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
    for name, (d, ycol, base_cols) in datasets(idx, args.seed).items():
        y = d[ycol].to_numpy(float)
        g = d["base_list"].to_numpy()
        base = cv_r2(onehot(d, base_cols), y, g, args.seed)[0] if base_cols else np.nan
        X = acts[d.index.to_numpy()].astype(np.float32)
        for li, L in enumerate(layers):
            m, se = cv_r2(X[:, li], y, g, args.seed)
            rows.append({"decoder": name, "layer": L, "r2": m, "se": se, "baseline_r2": base, "n": len(y),
                         "n_base_lists": len(np.unique(g)), "baseline": "+".join(base_cols or [])})
            print(f"{name:14s} layer {L:2d}: R2 {m:.3f} +- {se:.3f} (baseline {base:.3f}, n {len(y)})", flush=True)
    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / f"ndif_decode_position{args.tag}.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharey=True)
    for ax, (name, title) in zip(axes.flat, DECODERS):
        r = res[res["decoder"] == name]
        ax.errorbar(layers, r["r2"], yerr=1.96 * r["se"], color=SERIES_COLORS[0], marker="o", markersize=6,
                    linewidth=2, capsize=2.5, label="Probe on activations")
        blabel = {"item": "current position", "target_pos+wording": "target position + wording",
                  "gate_pos+wording": "gate position + wording"}.get(r["baseline"].fillna("").iloc[0])
        if blabel:
            ax.axhline(r["baseline_r2"].iloc[0], color=SERIES_COLORS[1], linestyle="--", linewidth=1.8,
                       label=f"Probe on {blabel} only")
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
        ax.set_title(f"{title}\n(n = {r['n'].iloc[0]}, {r['n_base_lists'].iloc[0]} base lists)", fontsize=9.5)
        ax.set_xticks(layers)
        ax.set_ylim(-0.1, 1.02)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        _style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Held-out R² (95% CI over folds)", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle((f"[{', '.join(args.conditions)}] " if args.conditions else "") + "Can a linear probe read out positions? Exploratory; positions are confounded in this design "
                 "(Llama 3.1 8B; ridge regression; folds hold out whole base lists)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / f"ndif_decode_position{args.tag}.png", dpi=150)
    plt.close(fig)
    print("Wrote ndif_decode_position.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
