"""Offline analysis of results/ndif_mark/numbers (see ndif_mark_numbers.py).

numbers   number-specific named / ignore vectors (prompt number token): agreement between numbers by distance, split-half within a number,
          and spill-over (how much naming item g marks item j, by g - j) from the single-prompt grid at L12
reply     named and ignore in the Do-not-ignore reply (teacher forced) at the line break before each later item's number, the number and ".":
          length, cosine with the prompt vectors, part along them, by layer
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_steer_main as M  # noqa: E402
from ndif_mark_numbers import OUT, RL  # noqa: E402

u = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731


def load(layer, tok, part="p"):
    it = pd.read_csv(OUT / "items.csv")
    X = np.load(OUT / f"cells_{part}.npy", mmap_mode="r")
    x = np.asarray(X[:, :, layer, tok]).astype(np.float32)  # [item, cell, d]
    return it, {"named": x[:, 0] - x[:, 1], "ignore": x[:, 2] - x[:, 0], "unnamed": x[:, 3] - x[:, 1]}, x


def numbers():
    for L in (8, 12, 16):
        it, v, _ = load(L, 0)
        ks = sorted(k for k, n in it.j.value_counts().items() if n >= 30)
        rows = []
        for kind in ("named", "ignore"):
            half = {(k, h): v[kind][((it.j == k) & (it.base % 2 == h)).to_numpy()].mean(0) for k in ks for h in (0, 1)}
            m = {k: v[kind][(it.j == k).to_numpy()].mean(0) for k in ks}
            pool = v[kind].mean(0)
            for a in ks:
                within = u(half[(a, 0)]) @ u(half[(a, 1)])
                rows.append(dict(kind=kind, k=a, n=int((it.j == a).sum()), d=0, cos=within, specific=np.linalg.norm(m[a] - pool) / np.linalg.norm(m[a])))
                for b in ks:
                    if b != a:  # halves from different bases, so noise is like within
                        rows.append(dict(kind=kind, k=a, d=abs(a - b), cos=np.mean([u(half[(a, h)]) @ u(half[(b, 1 - h)]) for h in (0, 1)])))
        t = pd.DataFrame(rows)
        print(f"\n== L{L}, prompt number: cosine between number-specific vectors (split halves), by distance (d=0: same number)")
        print(t.groupby(["kind", "d"]).cos.mean().unstack().round(2).to_string())
        print("part of each number's vector that is not the pooled one (length ratio):",
              t[t.d.eq(0)].groupby("kind").specific.mean().round(2).to_dict(), "numbers:", ks)
    # spill-over from the grid, L12, prompt number (0) and reply number (1)
    gr = pd.read_csv(OUT / "grid.csv")
    G = np.load(OUT / "grid.npy", mmap_mode="r")
    it, v, x = load(12, 0)
    for t_, name in ((0, "prompt number"), (1, "reply number")):
        if t_ == 1:
            it, v, x = load(RL.index(12), 1, "r")
        un, ui = u(v["named"].mean(0)), u(v["ignore"].mean(0))
        g = np.asarray(G[:, t_]).astype(np.float32)
        key = pd.MultiIndex.from_frame(gr[["pair", "j"]])
        idx = pd.Series(range(len(it)), index=pd.MultiIndex.from_frame(it[["pair", "j"]])).reindex(key).to_numpy()
        B = x[idx, 1]
        d = gr.assign(dist=gr.g - gr.j, pn=(g - B) @ un, scale=(x[idx, 0] - B) @ un)
        dd, ig = d[d.cond == "dont"].reset_index(), d[d.cond == "ignore"].reset_index()
        m = dd.merge(ig[["pair", "g", "j", "index"]], on=["pair", "g", "j"], suffixes=("", "_i"))
        m["pi"] = ((g[m.index_i] - g[m["index"]]) @ ui) / ((x[idx[m["index"]], 2] - x[idx[m["index"]], 0]) @ ui)
        m["pn_rel"] = m.pn / m.scale
        rows = []
        for k, y in m.groupby("dist"):
            if len(y) >= 40:
                rows.append(dict(g_minus_j=k, n=len(y), named="%.2f [%.2f, %.2f]" % M.ci(y.pn_rel, y.base), ignore="%.2f [%.2f, %.2f]" % M.ci(y.pi, y.base)))
        print(f"\n== spill-over at the {name}, L12: item j when the gate names item g, along the pooled direction, relative to g = j"
              " (named: Do not ignore, minus B; ignore: Ignore - Do not ignore)")
        print(pd.DataFrame(rows).to_string(index=False))


def reply():
    it = pd.read_csv(OUT / "items.csv")
    P = np.load(OUT / "cells_p.npy", mmap_mode="r")
    R = np.load(OUT / "cells_r.npy", mmap_mode="r")
    rows = []
    for a, L in enumerate(RL):
        r = np.asarray(R[:, :, a]).astype(np.float32)  # [item, cell, 3, d]
        p = np.asarray(P[:, :, min(L, 16), 0]).astype(np.float32) if L <= 16 else None
        for kind, (c1, c0) in (("named", (0, 1)), ("ignore", (2, 0))):
            pv = (p[:, c1] - p[:, c0]).mean(0) if p is not None else None
            for t_, tn in enumerate(("line break", "number", ".")):
                d = r[:, c1, t_] - r[:, c0, t_]
                m = d.mean(0)
                row = dict(layer=L, kind=kind, token=tn, length=np.linalg.norm(m), noise=np.linalg.norm(d, axis=-1).mean() / np.sqrt(len(d)))
                if pv is not None:
                    along = d @ u(pv) / np.linalg.norm(pv)
                    row |= dict(cos_prompt=u(m) @ u(pv), along="%.2f [%.2f, %.2f]" % M.ci(along, it.base), prompt_len=np.linalg.norm(pv))
                rows.append(row)
    t = pd.DataFrame(rows).round(2)
    for kind, y in t.groupby("kind", sort=False):
        print(f"\n== {kind} in the reply (Do-not-ignore reply forced); along = part along the prompt-number vector of the same layer, 1 = its full length")
        print(y.drop(columns="kind").fillna("").to_string(index=False))
    # later reply layers: cosine between reply layers' vectors at the number and the reply vector at L16
    return t


if __name__ == "__main__":
    {"numbers": numbers, "reply": reply}[sys.argv[1]]()
