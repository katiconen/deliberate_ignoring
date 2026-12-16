"""Follow-up checks on plot_ndif_lens_reply.py (run that and plot_ndif_lens_ignore.py first: they write pairs.pkl).
Prints, for word answers: layer-by-layer values at the "." after the target's number, the layers where the Ignore - Do
not ignore gaps open, whether the answer rises and then falls within Ignore lists, the within-list link between answer
and skip words, and the link between the weakening at the target's line (or gate line) and in the reply.

Example:
    python scripts/ndif_lens_reply_checks.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_lens_ignore_checks import ci  # noqa: E402
from plot_ndif_lens_ignore import boot  # noqa: E402

BAND = slice(20, 29)
corr = lambda a, b: np.corrcoef(a, b)[0, 1]  # noqa: E731
d = pd.read_pickle("results/ndif_lens/reply/pairs.pkl")
d = d[(d["type"] == "word") & d["target"] & (d["prefix"] == "dont")]
s2 = pd.read_pickle("results/ndif_lens/full_both/pairs.pkl")
s2 = s2[s2["target"]].set_index(["site", "pair"])
print("\n######## reply checks (Don't-ignore prefix)")
for order in ("gate first", "target first"):
    for out in ("followed", "not followed"):
        for site in ("resp_number", "resp_dot"):
            t = d[(d["order"] == order) & (d["outcome"] == out) & (d["site"] == site)]
            g = t["base_list"].to_numpy()
            A, S, M = (np.stack(t[m].to_numpy()) for m in ("answer", "skip", "margin"))
            print(f"\n== {site}, {order}, {out} (n {len(t)})")
            print(pd.DataFrame({"ans_ign": A[:, 0].mean(0), "ans_dni": A[:, 1].mean(0), "skip_ign": S[:, 0].mean(0),
                                "skip_dni": S[:, 1].mean(0), "margin_ign": M[:, 0].mean(0)},
                               )[10:].T.round(1).to_string())
            for name, X, sign in (("answer", A, -1), ("skip", S, 1)):
                r = boot(X[:, 0] - X[:, 1], g)
                away = r[1] > 0 if sign > 0 else r[2] < 0
                on = next((L for L in range(32) if away[L:min(L + 3, 32)].all()), None)
                print(f"  {name} gap: first layer clear of 0 for 3 layers: {on}")
            if site == "resp_dot":
                peak = A[:, 0, 14:].max(1) - A[:, 0, 31]
                peakd = A[:, 1, 14:].max(1) - A[:, 1, 31]
                print("  drop from the peak layer to layer 31: Ignore", ci(peak, g), "| Don't", ci(peakd, g))
                print("  share with answer > 3 nats at any of layers 16-28, Ignore:", round(float((A[:, 0, 16:29].max(1) > 3).mean()), 2))
                a, s = ((X[:, 0] - X[:, 1])[:, BAND].mean(1) for X in (A, S))
                print("  r(answer diff, skip diff):", ci((a, s), g, corr))
                early = "line_end" if order == "gate first" else "gate_end"
                k = [(early, p) in s2.index for p in t["pair"]]
                e = np.stack([s2.loc[(early, p), "answer"] for p in t["pair"][k]])
                e = (e[:, 0] - e[:, 1])[:, BAND].mean(1)
                print(f"  r(answer diff at {early}, answer diff at the '.'):", ci((e, a[k]), g[k], corr))
    # what separates followed from not followed at the ".", at each layer
    t = d[(d["order"] == order) & (d["site"] == "resp_dot") & d["outcome"].isin(["followed", "not followed"])]
    f = (t["outcome"] == "followed").to_numpy()
    for m in ("answer", "skip"):
        X = np.stack(t[m].to_numpy())[:, 0]
        print(f"\n{order}: followed - not under Ignore, {m}, by layer:",
              {L: round(float(X[f, L].mean() - X[~f, L].mean()), 1) for L in range(14, 32, 1)})
