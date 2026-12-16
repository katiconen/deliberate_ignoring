"""Do position decoders trained on one condition work on the others?

Each decoder from ndif_decode_position.py / ndif_position_offsets.py is trained on one condition (Ignore, Do not
ignore, Reference, Replace) and tested on all four. The four conditions use the same 120 base lists with the same
gate and target positions, so one split of base lists into 5 folds is used for every condition: a decoder is
trained on the training lists of condition A and tested on the held-out lists of condition B. The diagonal
(A = B) is ordinary within-condition cross-validation.

Raw decoders (as in ndif_decode_position.py; z-scored with the training condition's statistics):
  gate_at_end      the gate's position at the last prompt token
  target_at_end    the target's position at the last prompt token
  gate_after       the gate's position at instruction lines after the gate (up to 2400 lines per condition)
  target_named     the target's position, gate first, at lines between the gate and the target
Residual decoders (as in ndif_position_offsets.py: the current item's mean activation and label are taken out, so
the score is position information beyond the current position):
  res_gate_only    gate's position, lines after the gate and before the target (gate first)
  res_gate_both    gate's position, lines after both
  res_target_named target's position, lines after the gate and before the target (gate first)
  res_target_both  target's position, lines after both
For residual decoders each test condition is centred with its own per-item mean activation (from its training
lists; no labels used), so the test asks whether the same direction carries the position, not whether the
conditions share a mean.

Score: correlation r between held-out predictions and the truth (the residual truth for residual decoders),
which ignores shifts and scale of the predictions. R^2 is also saved for raw decoders (strict transfer: it is
hurt by any shift between conditions). CIs: 200 bootstrap draws of base lists.

Writes ndif_position_transfer.csv / .png and ndif_position_transfer_layers.png to --out-dir.

Example:
    python scripts/ndif_position_transfer.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_decode import folds  # noqa: E402

CONDS = ["ignore", "dont_ignore", "reference", "replace"]
SHORT = {"ignore": "Ignore", "dont_ignore": "Don't ignore", "reference": "Reference", "replace": "Replace"}
GRID = [1e-2, 1e-1, 1, 10, 100]
N_SAMPLE = 2400
DECODERS = [("gate_at_end", "raw", "Gate's position, last prompt token"),
            ("target_at_end", "raw", "Target's position, last prompt token"),
            ("gate_after", "raw", "Gate's position, lines after the gate"),
            ("target_named", "raw", "Target's position, named not listed (raw)"),
            ("res_gate_only", "res", "Gate's position beyond current, after gate only"),
            ("res_gate_both", "res", "Gate's position beyond current, after both"),
            ("res_target_named", "res", "Target's position beyond current, named not listed"),
            ("res_target_both", "res", "Target's position beyond current, after both")]


def load_rows(dirs):
    """Index rows at instruction-line ends and the last prompt token, with activations (float16)."""
    idxs, parts = [], []
    for d in dirs:
        idx = pd.read_csv(d / "index.csv").drop_duplicates(["run", "row"], keep="last")
        idx = idx[idx["kind"].isin(["instr_end", "prompt_end"])]
        for run, g in idx.groupby("run", sort=False):
            a = np.load(d / f"{run}.npy", mmap_mode="r")
            parts.append(np.asarray(a[g["row"].to_numpy()]))
            idxs.append(g)
    idx = pd.concat(idxs, ignore_index=True)
    idx["wording"] = idx["wording_id"].str.rsplit("_", n=1).str[-1]
    return idx, np.concatenate(parts)


def datasets(idx, rng):
    """{decoder: {condition: (rows, label, current item or None)}}."""
    ins = idx[(idx["kind"] == "instr_end") & idx["item"].notna() & (idx["item"] != 16)]
    end = idx[idx["kind"] == "prompt_end"]
    c, G, T = ins["item"], ins["gate_pos"], ins["target_pos"]
    off = (c != G) & (c != T)
    sel = {"gate_at_end": (end, "gate_pos", False), "target_at_end": (end, "target_pos", False),
           "gate_after": (ins[c > G], "gate_pos", False),
           "target_named": (ins[(G < c) & (c < T)], "target_pos", False),
           "res_gate_only": (ins[off & (G < c) & (c < T)], "gate_pos", True),
           "res_gate_both": (ins[off & (c > np.maximum(G, T))], "gate_pos", True),
           "res_target_named": (ins[off & (G < c) & (c < T)], "target_pos", True),
           "res_target_both": (ins[off & (c > np.maximum(G, T))], "target_pos", True)}
    out = {}
    for name, (d, ycol, res) in sel.items():
        out[name] = {}
        for cond in CONDS:
            dc = d[d["condition"] == cond]
            if len(dc) > N_SAMPLE:
                dc = dc.iloc[np.sort(rng.choice(len(dc), N_SAMPLE, replace=False))]
            out[name][cond] = (dc, ycol, res)
    return out


def ridge(Xtr, ytr, Xtes, lams):
    """Dual ridge; Xtr / Xtes already centred. Returns preds[lam][test set]."""
    s = Xtr.std(0) + 1e-6
    Xtr = Xtr / s
    K = Xtr @ Xtr.T
    S, U = np.linalg.eigh(K)
    S = np.clip(S, 0, None)
    base = K.diagonal().mean()
    Ut = U.T @ ytr
    Ks = [(X / s) @ Xtr.T for X in Xtes]
    return [[Kte @ (U @ (Ut / (S + lam * base))) for Kte in Ks] for lam in lams]


def center(X, y, c, ref_X=None, ref_c=None):
    """Raw: subtract the mean of (ref_X or X). Residual (c given): subtract per-item means of ref rows."""
    ref_X = X if ref_X is None else ref_X
    if c is None:
        return X - ref_X.mean(0)
    ref_c = c if ref_c is None else ref_c
    X = X.copy()
    for item in np.unique(c):
        X[c == item] -= ref_X[ref_c == item].mean(0)
    return X


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def run_decoder(data, acts, li, fold_lists):
    """Held-out predictions for every (train condition, test condition)."""
    D = {}
    for cond, (d, ycol, res) in data.items():
        D[cond] = dict(X=acts[d.index.to_numpy(), li].astype(np.float32), y=d[ycol].to_numpy(float),
                       c=d["item"].to_numpy() if res else None, g=d["base_list"].to_numpy(), res=res)
    preds = {(a, b): np.full(len(D[b]["y"]), np.nan) for a in CONDS for b in CONDS}
    truth = {b: np.full(len(D[b]["y"]), np.nan) for b in CONDS}
    rng = np.random.default_rng(0)
    for part in fold_lists:
        te = {k: np.isin(v["g"], part) for k, v in D.items()}
        # test sets: each condition centred with its own training rows (raw: mean; residual: per-item mean)
        test_X, ymean_by_item = {}, {}
        for b, v in D.items():
            tr_b = ~te[b]
            if v["res"]:
                ok = np.isin(v["c"][te[b]], np.unique(v["c"][tr_b]))
                test_X[b] = (center(v["X"][te[b]], None, v["c"][te[b]], v["X"][tr_b], v["c"][tr_b]), ok)
                my = pd.Series(v["y"][tr_b]).groupby(v["c"][tr_b]).mean()
                t = v["y"][te[b]] - my.reindex(v["c"][te[b]]).to_numpy()
                truth[b][np.where(te[b])[0][ok]] = t[ok]
            else:
                test_X[b] = (v["X"][te[b]], np.ones(te[b].sum(), bool))
                truth[b][te[b]] = v["y"][te[b]]
        for a, v in D.items():
            tr = ~te[a]
            Xtr, ytr, gtr = v["X"][tr], v["y"][tr].copy(), v["g"][tr]
            if v["res"]:
                ctr = v["c"][tr]
                my = pd.Series(ytr).groupby(ctr).mean()
                ytr = ytr - my.reindex(ctr).to_numpy()
                Xtr_c = center(Xtr, None, ctr)
                ym = 0.0
            else:
                mu = Xtr.mean(0)
                Xtr_c = Xtr - mu
                ym = ytr.mean()
                ytr = ytr - ym
            inner = np.zeros(len(GRID))
            for ite in folds(gtr, 3, rng):
                if v["res"]:  # recentre the inner split on its own training rows
                    tr_i = ~ite
                    ite = ite & np.isin(ctr, np.unique(ctr[tr_i]))  # test items must occur in inner training
                    Xi_tr = center(Xtr[tr_i], None, ctr[tr_i])
                    Xi_te = center(Xtr[ite], None, ctr[ite], Xtr[tr_i], ctr[tr_i])
                    myi = pd.Series(v["y"][tr][tr_i]).groupby(ctr[tr_i]).mean()
                    yi_tr = v["y"][tr][tr_i] - myi.reindex(ctr[tr_i]).to_numpy()
                    yi_te = v["y"][tr][ite] - myi.reindex(ctr[ite]).to_numpy()
                    ok = np.ones(len(yi_te), bool)
                else:
                    m = Xtr[~ite].mean(0)
                    Xi_tr, Xi_te = Xtr[~ite] - m, Xtr[ite] - m
                    yi_tr = v["y"][tr][~ite] - v["y"][tr][~ite].mean()
                    yi_te = v["y"][tr][ite] - v["y"][tr][~ite].mean()
                    ok = np.ones(len(yi_te), bool)
                for j, (p,) in enumerate(ridge(Xi_tr, yi_tr, [Xi_te], GRID)):
                    inner[j] += 1 - ((yi_te[ok] - p[ok]) ** 2).sum() / ((yi_te[ok] - yi_te[ok].mean()) ** 2).sum()
            lam = GRID[int(np.argmax(inner))]
            tests = []
            for b in CONDS:
                Xb, _ = test_X[b]
                # raw decoders: strict transfer, the test rows centred with the TRAINING condition's mean
                tests.append(Xb if v["res"] else Xb - mu)
            outs = ridge(Xtr_c, ytr, tests, [lam])[0]
            for b, p in zip(CONDS, outs):
                ok = test_X[b][1]
                preds[(a, b)][np.where(te[b])[0][ok]] = p[ok] + ym
    return D, preds, truth


def boot_r(p, t, g, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    pos = {x: np.where(g == x)[0] for x in ug}
    out = []
    for _ in range(reps):
        ii = np.concatenate([pos[x] for x in rng.choice(ug, len(ug))])
        if p[ii].std() > 0 and t[ii].std() > 0:
            out.append(np.corrcoef(p[ii], t[ii])[0, 1])
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", type=Path, nargs="+",
                    default=[Path("results/ndif_acts/ignore_full"), Path("results/ndif_acts/refrep_full")])
    ap.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/position_transfer"))
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24, 28, 31])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import json
    meta = json.loads((args.acts[0] / "meta.json").read_text())
    all_layers = meta["layers"]
    idx, acts = load_rows(args.acts)
    print(f"loaded {len(idx)} rows", flush=True)
    rng = np.random.default_rng(args.seed)
    data = datasets(idx, rng)
    ug = np.random.default_rng(args.seed).permutation(np.unique(idx["base_list"]))
    fold_lists = np.array_split(ug, 5)
    rows = []
    for name, kind, _ in DECODERS:
        for L in args.layers:
            D, preds, truth = run_decoder(data[name], acts, all_layers.index(L), fold_lists)
            for a in CONDS:
                for b in CONDS:
                    p, t, g = preds[(a, b)], truth[b], D[b]["g"]
                    ok = ~np.isnan(p) & ~np.isnan(t)
                    r = np.corrcoef(p[ok], t[ok])[0, 1]
                    lo, hi = boot_r(p[ok], t[ok], g[ok], seed=args.seed)
                    rows.append({"decoder": name, "kind": kind, "layer": L, "train": a, "test": b, "r": r,
                                 "lo": lo, "hi": hi, "r2": r2(t[ok], p[ok]) if kind == "raw" else np.nan,
                                 "n_test": int(ok.sum()), "n_train": len(D[a]["y"])})
            m = pd.DataFrame(rows[-16:]).pivot(index="train", columns="test", values="r").loc[CONDS, CONDS]
            print(f"{name:17s} layer {L:2d}: diag {np.diag(m).round(2)}  off-diag mean "
                  f"{(m.values.sum() - np.trace(m.values)) / 12:.2f}", flush=True)
    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / "ndif_position_transfer.csv", index=False)
    print("Wrote", args.out_dir / "ndif_position_transfer.csv")


if __name__ == "__main__":
    main()
