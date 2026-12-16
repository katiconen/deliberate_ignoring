"""Preliminary decoding from the NDIF activations: what can a linear probe read out, and is more data needed?

Probe: ridge classifier on z-scored residual-stream features (labels +-1), fitted in its dual form, with the ridge
strength chosen by an inner 3-fold split from a grid scaled to the data. Score: ROC AUC on held-out lists.
Folds hold out whole base lists (5 outer folds), so the same items and positions never appear in training and
test, and the three wordings of a base list stay together. Chance: AUC with the labels shuffled (10 times).

Decoders (Llama 3.1 8B, item 16 left out throughout):
  condition         Ignore vs Do-not-ignore list, at the target's instruction line (prompt), gate listed first
  condition_ctrl    the same with the target listed first: the model has not read the gate yet, so chance
  target            is this item the target? Items after the gate at the positions a target can take (4, 7, 10,
                    13), closed (keyed) items only, both conditions, gate listed first. Targets are always closed
                    items, so with open items included a probe can partly tell them apart by content (AUC 0.70 in
                    the control below). A probe on position alone scores about 0.5.
  target_ctrl       the same for items before the gate with the target listed first (gate not read yet: chance)
  outcome_target    will the Ignore gate be followed? Ignore lists, at the target's instruction line, gate first
  outcome_prompt    the same at the last prompt token, all Ignore lists (both orders)
For the two outcome decoders, a probe on the list's design alone (wording, gate and target position, one-hot)
shows how much of the outcome the design predicts without any activations.

Learning curves: at each decoder's best layer, training on 25 / 50 / 75 / 100% of the training base lists
(5 draws each), tested on the same held-out folds.

Writes to --out-dir: ndif_decode_layers.png, ndif_decode_learning.png, ndif_decode.csv (by layer, with the
chance level and the design-only score), ndif_decode_learning.csv.

Example:
    python scripts/ndif_decode.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load, outcomes  # noqa: E402

TARGET_SLOTS = [4, 7, 10, 13]
DECODERS = [("condition", "Ignore vs Do not ignore\n(target's line, gate first)"),
            ("condition_ctrl", "Ignore vs Do not ignore\n(target's line, target first: control)"),
            ("target", "Is this item the target?\n(closed items after the gate, gate first)"),
            ("target_ctrl", "Is this item the target?\n(closed items before the gate, target first: control)"),
            ("outcome_target", "Will Ignore be followed?\n(target's line, gate first)"),
            ("outcome_prompt", "Will Ignore be followed?\n(last prompt token, all Ignore lists)")]
RIDGE_GRID = [1e-2, 1e-1, 1, 10, 100]  # times the mean diagonal of the training kernel


def auc(y, s):
    """ROC AUC from ranks (ties averaged)."""
    y = np.asarray(y, bool)
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return np.nan if n1 == 0 or n0 == 0 else (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def zscore(Xtr, Xte):
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - m) / s, (Xte - m) / s


def ridge_scores(Xtr, ytr, Xte, lams):
    """Test scores for each ridge strength (dual form, one eigendecomposition)."""
    Xtr, Xte = zscore(Xtr, Xte)
    t = np.where(ytr, 1.0, -1.0)
    tm = t.mean()
    K = Xtr @ Xtr.T
    S, U = np.linalg.eigh(K)
    S = np.clip(S, 0, None)
    base = K.diagonal().mean()
    Ut = U.T @ (t - tm)
    Kte = Xte @ Xtr.T
    return [Kte @ (U @ (Ut / (S + lam * base))) + tm for lam in lams]


def folds(groups, k, rng):
    ug = rng.permutation(np.unique(groups))
    return [np.isin(groups, part) for part in np.array_split(ug, k)]


def fit_predict(Xtr, ytr, gtr, Xte, rng):
    """Choose the ridge strength by an inner 3-fold split over base lists, then score the test set."""
    inner = np.zeros(len(RIDGE_GRID))
    for te in folds(gtr, 3, rng):
        if ytr[~te].all() or not ytr[~te].any():
            continue
        for j, s in enumerate(ridge_scores(Xtr[~te], ytr[~te], Xtr[te], RIDGE_GRID)):
            inner[j] += np.nan_to_num(auc(ytr[te], s))
    best = RIDGE_GRID[int(np.argmax(inner))]
    return ridge_scores(Xtr, ytr, Xte, [best])[0]


def cv_auc(X, y, groups, rng, k=5, frac=1.0, draws=1):
    """Mean held-out AUC over outer folds (and draws of the training subset)."""
    out = []
    for te in folds(groups, k, rng):
        tr_groups = np.unique(groups[~te])
        for _ in range(draws):
            keep = rng.choice(tr_groups, max(2, int(round(frac * len(tr_groups)))), replace=False)
            tr = ~te & np.isin(groups, keep)
            if y[tr].all() or not y[tr].any() or y[te].all() or not y[te].any():
                continue
            out.append(auc(y[te], fit_predict(X[tr], y[tr], groups[tr], X[te], rng)))
    return float(np.mean(out)), float(np.std(out, ddof=1) / np.sqrt(len(out)))


def item_types(design_path):
    """{(run, position): 'closed' | 'open'} from the design file."""
    import json
    out = {}
    with open(design_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.update({(r["run"], it["position"]): it["type"] for it in r["items"]})
    return out


def datasets(idx, acts, types):
    """{name: (X [n, L, d] float32, y bool, groups, design one-hot or None, description)}."""
    a = acts
    ins = idx[(idx["kind"] == "instr_end") & idx["item"].notna() & (idx["item"] != 16)].copy()
    ins["type"] = [types.get((r, int(i))) for r, i in zip(ins["run"], ins["item"])]
    gate_first = ins["gate_pos"] < ins["target_pos"]
    out = {}
    for name, sel in (("condition", gate_first), ("condition_ctrl", ~gate_first)):
        s = ins[sel & (ins["item"] == ins["target_pos"])]
        out[name] = (s.index.to_numpy(), (s["condition"] == "ignore").to_numpy(), s["base_list"].to_numpy(), None)
    for name, sel in (("target", gate_first & (ins["item"] > ins["gate_pos"])),
                      ("target_ctrl", ~gate_first & (ins["item"] < ins["gate_pos"]))):
        s = ins[sel & ins["item"].isin(TARGET_SLOTS) & (ins["item"] != ins["gate_pos"]) & (ins["type"] == "closed")]
        out[name] = (s.index.to_numpy(), (s["item"] == s["target_pos"]).to_numpy(), s["base_list"].to_numpy(), None)
    ign = idx[(idx["condition"] == "ignore") & idx["gate_followed"].notna()]
    for name, s in (("outcome_target", ign[(ign["kind"] == "instr_end") & (ign["item"] == ign["target_pos"])
                                           & (ign["gate_pos"] < ign["target_pos"]) & (ign["item"] != 16)]),
                    ("outcome_prompt", ign[ign["kind"] == "prompt_end"])):
        design = pd.get_dummies(s[["wording", "gate_pos", "target_pos"]].astype(str)).to_numpy(float)
        out[name] = (s.index.to_numpy(), (s["gate_followed"] == 1).to_numpy(), s["base_list"].to_numpy(), design)
    return {k: (a[v[0]].astype(np.float32), v[1], v[2], v[3]) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", type=Path, default=Path("results/ndif_acts/ignore_full"))
    p.add_argument("--trials", type=Path, default=Path("results/ndif_ignore_full_trials.csv"))
    p.add_argument("--design", type=Path, default=Path("designs/ndif_ignore_full.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/full"))
    p.add_argument("--shuffles", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(args.seed)
    idx, acts, meta = load(args.acts)
    idx = idx.merge(outcomes(args.trials), on="pair", how="left")
    layers = meta["layers"]
    data = datasets(idx, acts, item_types(args.design))
    rows, curves = [], []
    for name, _ in DECODERS:
        X, y, g, design = data[name]
        design_auc = cv_auc(design, y, g, np.random.default_rng(args.seed))[0] if design is not None else np.nan
        for li, L in enumerate(layers):
            m, se = cv_auc(X[:, li], y, g, np.random.default_rng(args.seed))
            null = [cv_auc(X[:, li], rng.permutation(y), g, np.random.default_rng(args.seed + s + 1))[0]
                    for s in range(args.shuffles)]
            rows.append({"decoder": name, "layer": L, "auc": m, "se": se, "n": len(y), "n_pos": int(y.sum()),
                         "n_base_lists": len(np.unique(g)), "chance_mean": np.mean(null),
                         "chance_hi": np.percentile(null, 97.5), "design_auc": design_auc})
            print(f"{name:15s} layer {L:2d}: AUC {m:.3f} +- {se:.3f} (chance {np.mean(null):.3f})", flush=True)
        best = max((r for r in rows if r["decoder"] == name), key=lambda r: r["auc"])["layer"]
        for frac in (0.25, 0.5, 0.75, 1.0):
            m, se = cv_auc(X[:, layers.index(best)], y, g, np.random.default_rng(args.seed), frac=frac,
                           draws=5 if frac < 1 else 1)
            curves.append({"decoder": name, "layer": best, "fraction": frac, "auc": m, "se": se,
                           "n_train_base_lists": int(round(frac * len(np.unique(g)) * 0.8))})
    res, lc = pd.DataFrame(rows), pd.DataFrame(curves)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / "ndif_decode.csv", index=False)
    lc.to_csv(args.out_dir / "ndif_decode_learning.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharey=True)
    for ax, (name, title) in zip(axes.T.flat, DECODERS):
        r = res[res["decoder"] == name]
        ax.fill_between(layers, r["chance_mean"] - (r["chance_hi"] - r["chance_mean"]), r["chance_hi"],
                        color="#9c9b94", alpha=0.25, linewidth=0, label="Shuffled labels (95%)")
        ax.errorbar(layers, r["auc"], yerr=1.96 * r["se"], color=SERIES_COLORS[0], marker="o", markersize=6,
                    linewidth=2, capsize=2.5, label="Probe on activations")
        if r["design_auc"].notna().any():
            ax.axhline(r["design_auc"].iloc[0], color=SERIES_COLORS[1], linestyle="--", linewidth=1.8,
                       label="Probe on the design only")
        ax.axhline(0.5, color="#9c9b94", linewidth=0.8)
        ax.set_title(f"{title}\n(n = {r['n'].iloc[0]}, {r['n_pos'].iloc[0]} positive)", fontsize=9.5)
        ax.set_xticks(layers)
        ax.set_ylim(0.3, 1.02)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        _style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Held-out AUC (95% CI over folds)", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle("What can a linear probe read out? (Llama 3.1 8B; ridge probe; 5 folds holding out whole base lists)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / "ndif_decode_layers.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k, (name, title) in enumerate(DECODERS):
        r = lc[lc["decoder"] == name]
        ax.errorbar(r["fraction"] * 100, r["auc"], yerr=1.96 * r["se"], color=SERIES_COLORS[k % len(SERIES_COLORS)],
                    marker=SERIES_MARKERS[k % len(SERIES_MARKERS)], markersize=6, linewidth=2, capsize=2.5,
                    label=f"{title.splitlines()[0]} {title.splitlines()[1]} (layer {r['layer'].iloc[0]})")
    ax.axhline(0.5, color="#9c9b94", linewidth=0.8)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlabel("Share of training base lists used (%)", fontsize=9)
    ax.set_ylabel("Held-out AUC", fontsize=9)
    ax.set_title("Learning curves at each decoder's best layer: would more data help?", fontsize=10.5)
    ax.legend(fontsize=6.8, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    _style_axes(ax)
    fig.savefig(args.out_dir / "ndif_decode_learning.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote figures and CSVs to", args.out_dir)


if __name__ == "__main__":
    main()
