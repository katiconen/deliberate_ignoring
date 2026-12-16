"""Is the Ignore / Do-not-ignore difference shared across lists? Same gate wording vs different wording.

For each matched pair (one base list run as Ignore and as Do-not-ignore), the difference vector at a position
is  delta = a_ignore - a_dont_ignore  (residual stream, per layer). Two lists share the effect to the extent
their delta vectors point the same way: this script takes the cosine similarity of delta between every two
different lists (Pearson correlation over the 4096 dimensions gives the same numbers to two decimals),
and averages it over list pairs (from different base lists: two wordings of one base list share its items
and positions, so they are left out) with the same wording number (both the Ignore and the Do-not-ignore gate
worded the same) or with different wording numbers. 95% CIs come from resampling base lists (1,000 times), keeping all wordings of a drawn base list.

Only lists with the gate listed first are used, at instruction lines in the prompt (instr_end), where the two
lists of a pair differ only in the gate line. Three comparisons:
  Target                     delta at the target in one list vs at the target in another
  Item before the target     the same for the item just before the target, which also comes after the gate
  Target vs item before      delta at the target in one list vs at the item before the target in another

Writes to --out-dir:
  ndif_shared_by_layer.png   mean similarity by layer, same vs different wording, the three comparisons
  ndif_shared_matrix.png     list-by-list similarity of the target's delta at a few layers, sorted by wording
  ndif_shared.csv            the numbers behind the first figure

Example:
    python scripts/plot_ndif_shared.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load, outcomes  # noqa: E402

COMPARISONS = [("target", "Target"), ("before", "Item before the target"),
               ("cross", "Target vs item before (different lists)")]
WORDINGS = [("same", "Same wording"), ("different", "Different wording")]


def deltas(idx, acts, offset):
    """delta [n_lists, n_layers, d] at the item `offset` from the target, gate-first lists, plus list info."""
    key = ["pair", "kind", "item"]
    ign = idx[idx["condition"] == "ignore"].reset_index().set_index(key)
    don = idx[idx["condition"] == "dont_ignore"].reset_index().set_index(key)["index"]
    ign = ign[(ign.index.get_level_values("kind") == "instr_end") & (ign["gate_pos"] < ign["target_pos"])]
    ign = ign[ign.index.get_level_values("item") == ign["target_pos"] + offset]
    ign = ign[ign.index.isin(don.index)]
    d = acts[ign["index"].to_numpy()].astype(np.float32) - acts[don.loc[ign.index].to_numpy()].astype(np.float32)
    info = ign.reset_index()[["pair", "base_list", "wording", "gate_pos", "target_pos", "gate_followed"]]
    return d, info


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def summarize(C, lists_a, lists_b, word_a, word_b, n_boot, rng):
    """Mean similarity over pairs of different base lists, same / different wording, with bootstrap CIs.
    C: [n_layers, n_a, n_b]."""
    out = {}
    symmetric = C.shape[1] == C.shape[2] and np.allclose(C, C.transpose(0, 2, 1), atol=1e-5)
    ua = np.unique(np.concatenate([lists_a, lists_b]))
    for wname, _ in WORDINGS:
        same = word_a[:, None] == word_b[None, :]
        mask = (lists_a[:, None] != lists_b[None, :]) & (same if wname == "same" else ~same)
        mean = C[:, mask].mean(1)
        boots = []
        for _ in range(n_boot):
            s = rng.choice(ua, size=len(ua), replace=True)
            ca = pd.Series(s).value_counts()  # how often each base list was drawn
            wa = np.array([ca.get(x, 0) for x in lists_a], dtype=float)
            wb = np.array([ca.get(x, 0) for x in lists_b], dtype=float)
            w = wa[:, None] * wb[None, :] * mask
            if w.sum() > 0:
                boots.append((C * w).sum((1, 2)) / w.sum())
        boots = np.array(boots)
        # A symmetric comparison counts each pair of lists twice (a vs b and b vs a).
        n = int(mask.sum()) // (2 if symmetric else 1)
        out[wname] = (mean, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), n)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", type=Path, default=Path("results/ndif_acts/ignore_full"))
    p.add_argument("--trials", type=Path, default=Path("results/ndif_ignore_full_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/full"))
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--matrix-layers", type=int, nargs="+", default=[0, 12, 31])
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    rng = np.random.default_rng(0)
    idx, acts, meta = load(args.acts)
    idx = idx.merge(outcomes(args.trials), on="pair", how="left")
    layers = meta["layers"]
    dt, it = deltas(idx, acts, 0)
    db, ib = deltas(idx, acts, -1)
    ut, ub = unit(dt).transpose(1, 0, 2), unit(db).transpose(1, 0, 2)  # [L, n, d]
    sims = {"target": (ut @ ut.transpose(0, 2, 1), it, it), "before": (ub @ ub.transpose(0, 2, 1), ib, ib),
            "cross": (ut @ ub.transpose(0, 2, 1), it, ib)}

    rows = []
    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(14, 4.6), sharey=True)
    for ax, (cname, ctitle) in zip(axes, COMPARISONS):
        C, ia, ib_ = sims[cname]
        res = summarize(C, ia["base_list"].to_numpy(), ib_["base_list"].to_numpy(),
                        ia["wording"].to_numpy(), ib_["wording"].to_numpy(), args.boot, rng)
        for k, (wname, wlabel) in enumerate(WORDINGS):
            m, lo, hi, n = res[wname]
            ax.fill_between(layers, lo, hi, color=SERIES_COLORS[k], alpha=0.15, linewidth=0)
            ax.plot(layers, m, color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=6, linewidth=2,
                    label=f"{wlabel} ({n} list pairs)")
            rows += [{"comparison": cname, "wording": wname, "layer": L, "mean": m[j], "lo": lo[j], "hi": hi[j],
                      "n_pairs": n} for j, L in enumerate(layers)]
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
        ax.set_title(ctitle, fontsize=10.5)
        ax.set_xticks(layers)
        ax.set_xlabel("Layer", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        _style_axes(ax)
    axes[0].set_ylabel("Cosine similarity of the\nIgnore - Do-not-ignore difference", fontsize=9)
    axes[0].set_ylim(-0.1, 1)
    fig.suptitle("Is the Ignore / Do-not-ignore difference shared across lists? (Llama 3.1 8B, gate listed first, "
                 f"instruction lines in the prompt; {len(it)} lists; 95% bootstrap CI over lists)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / "ndif_shared_by_layer.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(args.out_dir / "ndif_shared.csv", index=False)

    # List-by-list matrix for the target, sorted by wording, then gate and target position.
    order = it.sort_values(["wording", "gate_pos", "target_pos", "base_list"]).index.to_numpy()
    w = it.loc[order, "wording"].to_numpy()
    edges = [i for i in range(1, len(w)) if w[i] != w[i - 1]]
    mls = [L for L in args.matrix_layers if L in layers]
    fig, axes = plt.subplots(1, len(mls), figsize=(4.6 * len(mls) + 1, 4.8))
    for ax, L in zip(np.atleast_1d(axes), mls):
        C = sims["target"][0][layers.index(L)][np.ix_(order, order)].copy()
        np.fill_diagonal(C, np.nan)
        im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        for e in edges:
            ax.axhline(e - 0.5, color="#333", linewidth=0.8)
            ax.axvline(e - 0.5, color="#333", linewidth=0.8)
        centers = [(s + e) / 2 - 0.5 for s, e in zip([0] + edges, edges + [len(w)])]
        labels = [f"Wording {x}" for x in dict.fromkeys(w)]
        ax.xaxis.set_major_locator(FixedLocator(centers))
        ax.set_xticklabels(labels, fontsize=8)
        ax.yaxis.set_major_locator(FixedLocator(centers))
        ax.set_yticklabels(labels, fontsize=8, rotation=90, va="center")
        ax.set_title(f"Layer {L}", fontsize=10.5)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Cosine similarity")
    fig.suptitle("Similarity of the target's Ignore - Do-not-ignore difference between lists\n"
                 "(gate listed first; within a wording, sorted by gate then target position)", fontsize=11)
    fig.savefig(args.out_dir / "ndif_shared_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote two figures and ndif_shared.csv to", args.out_dir)


if __name__ == "__main__":
    main()
