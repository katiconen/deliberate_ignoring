"""Is the gate's / target's position readable at instruction lines after them, or only at the end of the prompt?

At a fixed offset (item G + k) the gate's position is the current position minus k, and the current position is
readable almost perfectly, so decoding there would be trivial. Instead, the current position is taken out: within
each fold, the mean activation and the mean label of each current item (from the training lines) are subtracted
from every line, so what is left of the label is how far the gate (or target) is from where it usually is for
lines at that item. One ridge regression per situation and layer is fitted on these residuals, pooled over current
items; its held-out predictions are then grouped by the offset k since the gate, the target, or both, and scored
by their correlation with the true residual (0 = no position information beyond the current position).

Situations (instruction-line ends; both conditions; the gate's and target's own lines and item 16 left out):
  gate, gate only     the gate's position at lines after the gate and before the target (gate first); k = c - G
  gate, both          the gate's position at lines after both gate and target;                       k = c - max(G, T)
  target, named only  the target's position at lines after the gate, before the target (gate first);  k = c - G
  target, listed only the target's position at lines after the target, before the gate (target first); k = c - T
  target, both        the target's position at lines after both;                                     k = c - max(G, T)
Probe: ridge regression on z-scored features, 5 folds holding out whole base lists, ridge strength chosen by an
inner split. Up to 2400 lines per situation, sampled at random. CIs: 200 bootstrap draws of base lists.
Note (an earlier version trained a classifier within each current item: with only about four base lists per
position there, holding lists out skews the training classes and pushed accuracy below chance).

Writes ndif_position_offsets.png / .csv to --out-dir.

Example:
    python scripts/ndif_position_offsets.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load  # noqa: E402
from ndif_decode import folds  # noqa: E402

SITUATIONS = [("gate", "gate_only", "Gate's position: after the gate only\n(gate first, before the target)"),
              ("gate", "both", "Gate's position: after gate and target"),
              ("target", "named", "Target's position: named by the gate, not yet listed\n(gate first)"),
              ("target", "listed", "Target's position: listed, gate not yet read\n(target first)"),
              ("target", "both", "Target's position: after gate and target")]
GRID = [1e-2, 1e-1, 1, 10, 100]
SHOW_LAYERS = [8, 12, 16, 24, 31]
N_SAMPLE = 2400
MIN_BIN = 60


def center_by_item(Xtr, ytr, ctr, Xte, cte):
    """Subtract each current item's training mean (activations and label) from training and test lines."""
    Xtr, Xte, ytr = Xtr.copy(), Xte.copy(), ytr.astype(float).copy()
    for c in np.unique(ctr):
        m, my = Xtr[ctr == c].mean(0), ytr[ctr == c].mean()
        Xtr[ctr == c] -= m
        ytr[ctr == c] -= my
        Xte[cte == c] -= m
    return Xtr, ytr, Xte


def ridge(Xtr, ytr, Xte, lams):
    s = Xtr.std(0) + 1e-6
    Xtr, Xte = Xtr / s, Xte / s
    K = Xtr @ Xtr.T
    S, U = np.linalg.eigh(K)
    S = np.clip(S, 0, None)
    base = K.diagonal().mean()
    Ut = U.T @ ytr
    Kte = Xte @ Xtr.T
    return [Kte @ (U @ (Ut / (S + lam * base))) for lam in lams]


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / (y ** 2).sum()


def cv_residual(X, y, c, groups, seed=0):
    """Held-out (prediction, true residual) per line."""
    rng = np.random.default_rng(seed)
    pred, true = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for te in folds(groups, 5, rng):
        tr = ~te
        Xtr, ytr, Xte = center_by_item(X[tr], y[tr], c[tr], X[te], c[te])
        ok = np.isin(c[te], np.unique(c[tr]))
        inner = np.zeros(len(GRID))
        for ite in folds(groups[tr], 3, rng):
            for j, p in enumerate(ridge(Xtr[~ite], ytr[~ite], Xtr[ite], GRID)):
                inner[j] += r2(ytr[ite], p)
        p = ridge(Xtr, ytr, Xte, [GRID[int(np.argmax(inner))]])[0]
        mean_by_c = pd.Series(y[tr].astype(float)).groupby(c[tr]).mean()
        idx = np.where(te)[0][ok]
        pred[idx] = p[ok]
        true[idx] = y[idx] - mean_by_c.reindex(c[idx]).to_numpy()
    return pred, true


def corr_ci(pred, true, groups, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    r = np.corrcoef(pred, true)[0, 1]
    ug = np.unique(groups)
    pos = {gg: np.where(groups == gg)[0] for gg in ug}
    boot = []
    for _ in range(reps):
        ii = np.concatenate([pos[gg] for gg in rng.choice(ug, len(ug))])
        if np.std(true[ii]) > 0 and np.std(pred[ii]) > 0:
            boot.append(np.corrcoef(pred[ii], true[ii])[0, 1])
    return r, np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def lines(idx):
    ins = idx[(idx["kind"] == "instr_end") & idx["item"].notna() & (idx["item"] != 16)
              & (idx["item"] != idx["gate_pos"]) & (idx["item"] != idx["target_pos"])].copy()
    c, G, T = ins["item"], ins["gate_pos"], ins["target_pos"]
    out = {}
    for var, sit, _ in SITUATIONS:
        if sit in ("gate_only", "named"):
            sel, k = (G < c) & (c < T), c - G
        elif sit == "listed":
            sel, k = (T < c) & (c < G), c - T
        else:
            sel, k = c > np.maximum(G, T), c - np.maximum(G, T)
        out[(var, sit)] = ins[sel].assign(offset=k[sel].astype(int),
                                          label=(G if var == "gate" else T)[sel].astype(int))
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
    rng = np.random.default_rng(args.seed)
    rows = []
    for (var, sit), d in lines(idx).items():
        if len(d) > N_SAMPLE:
            d = d.iloc[np.sort(rng.choice(len(d), N_SAMPLE, replace=False))]
        X = acts[d.index.to_numpy()].astype(np.float32)
        y, c, g, k = (d[col].to_numpy() for col in ("label", "item", "base_list", "offset"))
        for li, layer in enumerate(layers):
            pred, true = cv_residual(X[:, li], y, c, g, args.seed)
            ok = ~np.isnan(pred) & (np.abs(true) > 1e-9) | (~np.isnan(pred))
            for off in ["all"] + sorted(set(k)):
                sel = ok & ((k == off) if off != "all" else True)
                if sel.sum() < MIN_BIN or np.std(true[sel]) == 0:
                    continue
                r, lo, hi = corr_ci(pred[sel], true[sel], g[sel], seed=args.seed)
                rows.append({"variable": var, "situation": sit, "layer": layer, "offset": off, "r": r, "lo": lo,
                             "hi": hi, "n_lines": int(sel.sum()), "n_base_lists": len(np.unique(g[sel])),
                             "r2": r2(true[sel], pred[sel]) if off == "all" else np.nan})
            a = rows[-1] if rows and rows[-1]["offset"] != "all" else None
            allr = [r_ for r_ in rows if r_["variable"] == var and r_["situation"] == sit and r_["layer"] == layer
                    and r_["offset"] == "all"]
            print(f"{var:6s} {sit:9s} layer {layer:2d}: r {allr[0]['r']:.2f} [{allr[0]['lo']:.2f}, "
                  f"{allr[0]['hi']:.2f}] (n {len(y)})", flush=True)
    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / f"ndif_position_offsets{args.tag}.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    panels = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[1, 2]]
    for ax, (var, sit, title) in zip(panels, SITUATIONS):
        d = res[(res["variable"] == var) & (res["situation"] == sit) & (res["offset"] != "all")]
        d = d.assign(offset=d["offset"].astype(int))
        for j, layer in enumerate(SHOW_LAYERS):
            r = d[d["layer"] == layer].sort_values("offset")
            ax.errorbar(r["offset"] + (j - 2) * 0.07, r["r"], yerr=[r["r"] - r["lo"], r["hi"] - r["r"]],
                        color=SERIES_COLORS[j], marker=SERIES_MARKERS[j], markersize=5, linewidth=1.8, capsize=2,
                        label=f"Layer {layer}")
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
        ax.set_ylim(-0.5, 1.02)
        ax.set_xticks(sorted(d["offset"].unique()))
        ev = {"gate_only": "the gate", "named": "the gate", "listed": "the target"}.get(sit, "the later of the two")
        ax.set_xlabel(f"Items since {ev} (k)", fontsize=9)
        ax.set_ylabel("Held-out r beyond current position", fontsize=9)
        n = res[(res["variable"] == var) & (res["situation"] == sit) & (res["offset"] == "all")]["n_lines"].iloc[0]
        ax.set_title(f"{title}\n({n} lines; offsets with at least {MIN_BIN} lines)", fontsize=9.5)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
        _style_axes(ax)
    ax = axes[0, 2]
    for j, (var, sit, title) in enumerate(SITUATIONS):
        r = res[(res["variable"] == var) & (res["situation"] == sit) & (res["offset"] == "all")]
        ax.errorbar(layers, r["r"], yerr=[r["r"] - r["lo"], r["hi"] - r["r"]], color=SERIES_COLORS[j],
                    marker=SERIES_MARKERS[j], markersize=5, linewidth=1.8, capsize=2, label=title.split("\n")[0])
    ax.axhline(0, color="#9c9b94", linewidth=0.8)
    ax.set_ylim(-0.5, 1.02)
    ax.set_xticks(layers)
    ax.set_xlabel("Layer", fontsize=9)
    ax.set_ylabel("Held-out r beyond current position (all offsets)", fontsize=9)
    ax.set_title("Summary by layer", fontsize=9.5)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    _style_axes(ax)
    fig.suptitle((f"[{', '.join(args.conditions)}] " if args.conditions else "") + "Gate and target position at instruction lines after them, beyond the current position "
                 "(Llama 3.1 8B; ridge regression; 95% CI over base lists)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / f"ndif_position_offsets{args.tag}.png", dpi=150)
    plt.close(fig)
    print("Wrote ndif_position_offsets.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
