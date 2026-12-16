"""Follow-up checks on plot_ndif_lens_ignore.py (run that first: it writes pairs.pkl). Prints, for word answers and the
mean over layers 20-28: effects by gate wording, followed vs not followed, the within-list link between a weaker answer
and stronger skip words, and how often an answer token and a skip word are both in the top 5 at the same token.

Example:
    python scripts/ndif_lens_ignore_checks.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_ndif_lens_ignore import contrasts  # noqa: E402

DIR, STEP1 = Path("results/ndif_lens/full_both"), Path("results/ndif_lens/full")
BAND = slice(20, 29)
rng = np.random.default_rng(0)


def ci(x, g, f=np.mean, reps=4000):
    """f over rows, CI from resampling base lists. x: array or tuple of arrays."""
    xs = x if isinstance(x, tuple) else (x,)
    ug = np.unique(g)
    pos = [np.where(g == u)[0] for u in ug]
    b = []
    for _ in range(reps):
        i = np.concatenate([pos[k] for k in rng.integers(len(ug), size=len(ug))])
        with np.errstate(all="ignore"):
            b.append(f(*[a[i] for a in xs]))
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return f"{f(*xs):.2f} [{lo:.2f}, {hi:.2f}] (n {len(xs[0])}, {len(ug)} base lists)"


d = pd.read_pickle(DIR / "pairs.pkl")
d = d[d["type"] == "word"]
meta = json.loads((DIR / "meta.json").read_text(encoding="utf-8"))
cells = [("line_end", "gate first"), ("gate_end", "target first")]
for site, order in cells:
    c = d[(d["site"] == site) & (d["order"] == order)]
    print(f"\n=== {site}, {order}")
    for w in "123":
        g = c[(c["outcome"] == "followed") & (c["wording"] == w)]
        out = []
        for m in ("answer", "skip", "skip_ignore", "skip_skip", "skip_nothing"):
            X, b = contrasts(g, m)["target, diff"]
            out.append(f"{m} {ci(X[:, BAND].mean(1), b)}")
        print(f" wording {w}:", " | ".join(out))
    t = c[c["target"] & c["outcome"].isin(["followed", "not followed"])]
    A = np.stack(t["answer"].to_numpy())[:, :, BAND].mean(2)
    S = np.stack(t["skip"].to_numpy())[:, :, BAND].mean(2)
    f, g = (t["outcome"] == "followed").to_numpy(), t["base_list"].to_numpy()
    for label, v in (("answer diff", A[:, 0] - A[:, 1]), ("answer, Ignore", A[:, 0]), ("skip diff", S[:, 0] - S[:, 1])):
        print(f" {label}: followed {ci(v[f], g[f])}; not {ci(v[~f], g[~f])}; gap "
              + ci((v, f), g, lambda a, b: a[b].mean() - a[~b].mean()))
    print(" r(answer diff, skip diff), followed:", ci((A[f, 0] - A[f, 1], S[f, 0] - S[f, 1]), g[f],
                                                      lambda a, b: np.corrcoef(a, b)[0, 1]))
    tr = pd.read_csv("results/ndif_ignore_full_trials.csv")
    run = {(str(b) + "_" + w[-1], k): r for b, w, k, r in zip(tr["base_list"], tr["wording_id"], tr["condition"], tr["run"])}
    skip = {x for k in ("ignore", "skip", "nothing") for x in meta["skip"][k]}
    for cond in ("ignore", "dont_ignore"):
        res, tops = [], Counter()
        for r in t[f].itertuples():
            z = np.load(DIR / f"{run[(r.pair, cond)]}.npz")
            j = np.where((z["site"] == site) & (z["item"] == r.target_pos))[0][0]
            top = z["top"][j, BAND]
            own = set(meta["variants"][str(r.item_id)])
            a = np.array([bool(own & set(x.tolist())) for x in top])
            s = np.array([bool(skip & set(x.tolist())) for x in top])
            res.append([a.any(), s.any(), (a & s).any()])
            tops[int(z["top"][j, 24, 0])] += 1
        res = np.array(res, float)
        print(f" {cond}: in top 5 at any of layers 20-28: answer {res[:, 0].mean():.2f}, skip word {res[:, 1].mean():.2f}, "
              f"both at the same layer {res[:, 2].mean():.2f}")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(meta["model_id"])
        print("   top token at layer 24:", [(tok.decode([k]), n) for k, n in tops.most_common(10)])

m1 = json.loads((STEP1 / "meta.json").read_text(encoding="utf-8"))
i1 = [m1["candidates"].index(t) for t in m1["candidates"]]
i2 = [meta["candidates"].index(t) for t in m1["candidates"]]
diff = [np.abs(np.load(p)["lp"][:, :, i1].astype(float) - np.load(DIR / p.name)["lp"][:, :, i2]).mean()
        for p in sorted(STEP1.glob("*.npz"))[::12]]
print(f"\nrerun vs step 1 (Don't ignore): mean |log-prob difference| {np.mean(diff):.3f}, max over lists {np.max(diff):.3f}")
