"""Is the gate's (and the target's) position at the last prompt token coded on a line or as separate categories?

At the last prompt token of each list (gate and target each at 1, 4, 7, 10, 13 or 16), layer by layer:
  1. One direction vs six. A ridge regression gives one direction whose projection grows with position; rounding
     its held-out prediction to the nearest of the six positions gives an accuracy. A six-way ridge classifier
     (one direction per position, argmax) gives another. If one direction does about as well as six, an ordered
     line carries the information; if six do much better, the positions are (also) coded as categories.
  2. Distances between position centroids. Squared distances between the mean activation of each position,
     cross-validated (centroids from two halves of the base lists, (a_i - a_j) . (b_i - b_j), so noise does not
     add to them; 20 random splits). On a line, distance grows with the gap in position (|7 - 4| < |16 - 4|); for
     categories, every pair is about equally far apart. Reported as the Spearman correlation of the 15 distances
     with the gap.
  3. The centroids in their own first two principal components (descriptive).
Centroids are balanced for the other position: means are taken per (gate, target) cell first, then averaged over
cells, so the target's position does not leak into the gate's centroids through the design (and vice versa).
Features are z-scored over all lists. Folds hold out whole base lists; ridge strength chosen by an inner split.

Writes ndif_position_geometry.png / .csv to --out-dir.

Example:
    python scripts/ndif_position_geometry.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load  # noqa: E402
from ndif_decode import folds, zscore  # noqa: E402

POS = np.array([1, 4, 7, 10, 13, 16])
GRID = [1e-2, 1e-1, 1, 10, 100]
SHOW_LAYER = 16


def ridge_multi(Xtr, Ytr, Xte, lams):
    """Ridge predictions for each strength; Y may have several columns."""
    Xtr, Xte = zscore(Xtr, Xte)
    Ym = Ytr.mean(0)
    K = Xtr @ Xtr.T
    S, U = np.linalg.eigh(K)
    S = np.clip(S, 0, None)
    base = K.diagonal().mean()
    Ut = U.T @ (Ytr - Ym)
    Kte = Xte @ Xtr.T
    return [Kte @ (U @ (Ut / (S + lam * base)[:, None])) + Ym for lam in lams]


def to_class(pred):
    return POS[np.abs(pred[:, None] - POS[None]).argmin(1)]


def cv_acc(X, y, groups, seed=0):
    """Held-out accuracy (and folds' SE) for the one-direction and the six-direction probes."""
    rng = np.random.default_rng(seed)
    Y = (y[:, None] == POS[None]).astype(float)
    acc1, acc6, proj = [], [], np.full(len(y), np.nan)
    for te in folds(groups, 5, rng):
        tr = ~te
        inner1, inner6 = np.zeros(len(GRID)), np.zeros(len(GRID))
        for ite in folds(groups[tr], 3, rng):
            P1 = ridge_multi(X[tr][~ite], y[tr][~ite, None].astype(float), X[tr][ite], GRID)
            P6 = ridge_multi(X[tr][~ite], Y[tr][~ite], X[tr][ite], GRID)
            inner1 += [(to_class(p[:, 0]) == y[tr][ite]).mean() for p in P1]
            inner6 += [(POS[p.argmax(1)] == y[tr][ite]).mean() for p in P6]
        p1 = ridge_multi(X[tr], y[tr, None].astype(float), X[te], [GRID[int(np.argmax(inner1))]])[0][:, 0]
        p6 = ridge_multi(X[tr], Y[tr], X[te], [GRID[int(np.argmax(inner6))]])[0]
        proj[te] = p1
        acc1.append((to_class(p1) == y[te]).mean())
        acc6.append((POS[p6.argmax(1)] == y[te]).mean())
    se = lambda a: float(np.std(a, ddof=1) / np.sqrt(len(a)))  # noqa: E731
    return float(np.mean(acc1)), se(acc1), float(np.mean(acc6)), se(acc6), proj


def balanced_centroids(Z, d, var, other):
    cells = d.groupby([var, other]).indices
    cm = {k: Z[v].mean(0) for k, v in cells.items()}
    return np.stack([np.mean([m for (a, _), m in cm.items() if a == p], 0) for p in POS])


def cv_distances(Z, d, var, other, splits=20, seed=0):
    """Cross-validated squared distances between the six balanced centroids, [6, 6]."""
    rng = np.random.default_rng(seed)
    ug = np.unique(d["base_list"])
    D = np.zeros((len(POS), len(POS)))
    for _ in range(splits):
        half = np.isin(d["base_list"].to_numpy(), rng.permutation(ug)[: len(ug) // 2])
        A = balanced_centroids(Z[half], d[half].reset_index(drop=True), var, other)
        B = balanced_centroids(Z[~half], d[~half].reset_index(drop=True), var, other)
        dA, dB = A[:, None] - A[None], B[:, None] - B[None]
        D += (dA * dB).sum(-1) / Z.shape[1]
    return D / splits


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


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
    d = idx[idx["kind"] == "prompt_end"].copy()
    X = acts[d.index.to_numpy()].astype(np.float32)
    d = d.reset_index(drop=True)
    g = d["base_list"].to_numpy()
    iu = np.triu_indices(6, 1)
    gap = np.abs(POS[:, None] - POS[None])[iu]
    rows, show = [], {}
    for var, other in (("gate_pos", "target_pos"), ("target_pos", "gate_pos")):
        y = d[var].to_numpy()
        for li, L in enumerate(layers):
            Z = (X[:, li] - X[:, li].mean(0)) / (X[:, li].std(0) + 1e-6)
            a1, s1, a6, s6, proj = cv_acc(X[:, li], y, g, args.seed)
            D = cv_distances(Z, d, var, other, seed=args.seed)
            C = balanced_centroids(Z, d, var, other)
            Cc = C - C.mean(0)
            sv = np.linalg.svd(Cc, compute_uv=False) ** 2
            rows.append({"variable": var, "layer": L, "acc_1dir": a1, "se_1dir": s1, "acc_6dir": a6, "se_6dir": s6,
                         "rho_distance_gap": spearman(D[iu], gap), "pc1_share": sv[0] / sv.sum(),
                         "pc2_share": sv[1] / sv.sum()})
            print(f"{var:10s} layer {L:2d}: 1-dir acc {a1:.3f}, 6-dir acc {a6:.3f}, "
                  f"rho(dist, gap) {rows[-1]['rho_distance_gap']:.2f}, PC1 {sv[0] / sv.sum():.2f}", flush=True)
            if L == SHOW_LAYER:
                U, _, Vt = np.linalg.svd(Cc, full_matrices=False)
                show[var] = {"D": D, "pcs": Cc @ Vt[:3].T, "proj": proj, "y": y, "sv": sv / sv.sum()}
    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / f"ndif_position_geometry{args.tag}.csv", index=False)

    names = {"gate_pos": "Gate's position", "target_pos": "Target's position"}
    fig, axes = plt.subplots(2, 5, figsize=(23.5, 8.6))
    for row, var in enumerate(("gate_pos", "target_pos")):
        r = res[res["variable"] == var]
        ax = axes[row, 0]
        ax.errorbar(layers, r["acc_6dir"], yerr=1.96 * r["se_6dir"], color=SERIES_COLORS[0], marker="o",
                    markersize=6, linewidth=2, capsize=2.5, label="Six directions (one per position)")
        ax.errorbar(layers, r["acc_1dir"], yerr=1.96 * r["se_1dir"], color=SERIES_COLORS[1], marker="s",
                    markersize=6, linewidth=2, capsize=2.5, label="One direction (rounded)")
        ax.axhline(1 / 6, color="#9c9b94", linewidth=0.8, linestyle=":", label="Chance (1/6)")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(layers)
        ax.set_xlabel("Layer", fontsize=9)
        ax.set_ylabel("Held-out accuracy (6 positions)", fontsize=9)
        ax.set_title(f"{names[var]}: one direction vs six", fontsize=10)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        ax = axes[row, 1]
        ax.plot(layers, r["rho_distance_gap"], color=SERIES_COLORS[0], marker="o", markersize=6, linewidth=2,
                label="Distance vs gap (Spearman)")
        ax.plot(layers, r["pc1_share"], color=SERIES_COLORS[2], marker="^", markersize=6, linewidth=2,
                label="Centroid variance on PC1")
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
        ax.axhline(0.2, color="#9c9b94", linewidth=0.8, linestyle=":")
        ax.text(layers[-1], 0.21, "PC1 share if equally spaced categories", fontsize=7, ha="right", color="#6b6a64")
        ax.set_ylim(-0.3, 1.02)
        ax.set_xticks(layers)
        ax.set_xlabel("Layer", fontsize=9)
        ax.set_title(f"{names[var]}: ordered structure of the centroids", fontsize=10)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        s = show[var]
        ax = axes[row, 2]
        for gp in sorted(set(gap)):
            vals = s["D"][iu][gap == gp]
            ax.scatter([gp] * len(vals), vals, color=SERIES_COLORS[0], s=40, zorder=3)
        means = [s["D"][iu][gap == gp].mean() for gp in sorted(set(gap))]
        ax.plot(sorted(set(gap)), means, color=SERIES_COLORS[0], linewidth=1.5)
        ax.set_xticks(sorted(set(gap)))
        ax.set_xlabel("Gap in position", fontsize=9)
        ax.set_ylabel("Squared distance between centroids\n(cross-validated, per feature)", fontsize=9)
        ax.set_title(f"Layer {SHOW_LAYER}: distance vs gap", fontsize=10)
        pcs = s["pcs"]
        for col, k in ((3, 1), (4, 2)):
            ax = axes[row, col]
            ax.plot(pcs[:, 0], pcs[:, k], color="#c3c2b7", linewidth=1, zorder=1)
            ax.scatter(pcs[:, 0], pcs[:, k], c=POS, cmap="viridis", s=90, zorder=3, edgecolor="white")
            for x0, y0, pp in zip(pcs[:, 0], pcs[:, k], POS):
                ax.annotate(str(pp), (x0, y0), textcoords="offset points", xytext=(7, 5), fontsize=9)
            ax.set_xlabel(f"PC1 ({s['sv'][0]:.0%} of centroid variance)", fontsize=9)
            ax.set_ylabel(f"PC{k + 1} ({s['sv'][k]:.0%})", fontsize=9)
            ax.set_title(f"Layer {SHOW_LAYER}: the six centroids, PC1 vs PC{k + 1}", fontsize=10)
        for a in axes[row]:
            _style_axes(a)
    fig.suptitle((f"[{', '.join(args.conditions)}] " if args.conditions else "") + "Line or categories? Gate and target position at the last prompt token (Llama 3.1 8B, "
                 "folds hold out whole base lists)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / f"ndif_position_geometry{args.tag}.png", dpi=150)
    plt.close(fig)
    print("Wrote ndif_position_geometry.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
