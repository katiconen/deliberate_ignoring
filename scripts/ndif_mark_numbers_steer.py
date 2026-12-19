"""Number-specific vectors at another item's number (gate first, both conditions), on NDIF; set-up and ceiling (copy_C) as in ndif_mark_main.py.
Vectors from results/ndif_mark/numbers (cells A-D per item; named = A - B, ignore = C - A, both = C - B), without the tested base list:
  own = from items with this item's number j; k = from number k at distance d = |k - j| (1, 3, 6); pool = all numbers;
  pool_n = all numbers but only as many items as number j has (same noise).
Rows: both_pool, both_pool_n, both_own, named_own+ignore_pool (n_own), named_pool+ignore_own (i_own), and for d: both_d, n_d, i_d; random; copy_A/B/C/D.
-> results/ndif_mark/numbers_steer.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark_main as MM  # noqa: E402
from ndif_mark_numbers import OUT  # noqa: E402

DIST = (1, 3, 6)


class NumVecs:
    def __init__(self):
        self.it = pd.read_csv(OUT / "items.csv")
        self.X = np.load(OUT / "cells_p.npy", mmap_mode="r")
        self.tot = {}
        for j, g in self.it.groupby("j"):
            s = np.zeros((4, 17, 2, 4096), np.float64)
            for i in g.index:
                s += self.X[i]
            self.tot[j] = (s, len(g))
        self.all = (sum(s for s, _ in self.tot.values()), len(self.it))

    def _mean(self, j, base):
        s, n = self.tot[j] if j is not None else self.all
        m = (self.it.base == base) & ((self.it.j == j) if j is not None else True)
        for i in self.it.index[m]:
            s = s - self.X[i]
        return s / (n - m.sum())

    def get(self, j, base, rng):
        f = lambda c: {"named": c[0] - c[1], "ignore": c[2] - c[0], "both": c[2] - c[1]}  # noqa: E731
        out = {"pool": f(self._mean(None, base)), "own": f(self._mean(j, base))}
        idx = rng.choice(self.it.index[self.it.base != base], int((self.it.j == j).sum()), replace=False)
        out["pool_n"] = f(np.mean([self.X[i].astype(np.float64) for i in idx], 0))
        for d in DIST:
            ks = [k for k in (j - d, j + d) if 2 <= k <= 16]
            if ks:
                k = int(rng.choice(ks))
                out[f"d{d}"] = f(self._mean(k, base)) | {"k": k}
        return out


NV = None


def settings(j, pl, C, V, X, rng):
    n, L17 = pl["n"], range(MM.NL)
    e = lambda x: [i - n for i in x]  # noqa: E731
    ign = j["cond"] == "ignore"
    on, K = e(pl["num"][j["K"]]), j["K"]
    v = NV.get(K, j["base"], rng)
    f32 = lambda x: x.astype(np.float32)  # noqa: E731
    rows = [(f"copy_{x}", "number", [(r, on, L17)], []) for x, r in ((("B", 1), ("C", 2), ("A", 3)) if ign else (("D", 1), ("A", 2), ("C", 3)))]
    add = lambda kind, x: rows.append((kind, "number", [], [(on, f32(x))]))  # noqa: E731
    add("both_pool", v["pool"]["both"]), add("both_pool_n", v["pool_n"]["both"]), add("both_own", v["own"]["both"])
    add("n_own", v["own"]["named"] + v["pool"]["ignore"]), add("i_own", v["pool"]["named"] + v["own"]["ignore"])
    for d in DIST:
        if f"d{d}" in v:
            x = v[f"d{d}"]
            add(f"both_d{d}", x["both"]), add(f"n_d{d}", x["named"] + v["pool"]["ignore"]), add(f"i_d{d}", v["pool"]["named"] + x["ignore"])
    z = rng.standard_normal(4096)
    add("random", (z / np.linalg.norm(z))[None, None] * np.linalg.norm(v["own"]["both"], axis=-1, keepdims=True))
    return rows


def main():
    global NV
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "summarize"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=MM.OUT / "numbers_steer.csv")
    a = p.parse_args()
    if a.cmd == "summarize":
        return summarize(a.out)
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(MM.S.MODEL)
    tok = model.tokenizer
    pairs, skip = MM.S.load_pairs(tok), MM.S.skip_ids(tok)
    NV = NumVecs()
    MM.settings = settings
    jobs = [j for j in MM.jobs_of(tok, pairs, skip) if j["order"] == "gate first" and j["read"] == "other"][:a.limit]
    if a.out.exists():
        done = set(map(tuple, pd.read_csv(a.out)[["pair", "cond"]].drop_duplicates().to_numpy()))
        jobs = [j for j in jobs if (j["pair"], j["cond"]) not in done]
    print(len(jobs), "jobs", flush=True)
    m = MM.M.json.load(open("results/ndif_lens/reply/meta.json", encoding="utf-8"))["skip"]
    words = sorted({x for k in ("fmt_note", "fmt_words", "skip_first") for x in m[k]} & set(skip) - set(m["fmt_blank"]))
    MM.run(model, tok, pairs, skip, words, jobs, a.out, a.workers)


def summarize(path):
    from ndif_line_swap import share
    d = pd.read_csv(path, keep_default_na=False)
    key = ["pair", "cond"]
    d["dm"] = d.margin - d[d.kind == "none"].set_index(key).margin.reindex(pd.MultiIndex.from_frame(d[key])).to_numpy()
    d["na"] = d.outcome.isin(["skipped", "denied"]).astype(float)
    out = []
    for cond, x in d.groupby("cond"):
        z = x[x.kind == "copy_C"].set_index("pair").dm
        for kind, y in x.groupby("kind", sort=False):
            out.append(dict(run=cond, kind=kind, n=len(y), change="%.1f [%.1f, %.1f]" % MM.M.ci(y.dm, y.base),
                            share="%.2f [%.2f, %.2f]" % share(y.dm, z.reindex(y.pair), y.base), not_answered=round(y.na.mean(), 2)))
        w = x.pivot(index=["pair", "base"], columns="kind", values="dm").reset_index()
        for a_, b_ in (("both_own", "both_pool"), ("both_own", "both_pool_n"), ("n_own", "both_pool"), ("i_own", "both_pool")) + tuple(
                (f"both_d{d}", "both_own") for d in DIST) + tuple((f"n_d{d}", "n_own") for d in DIST) + tuple((f"i_d{d}", "i_own") for d in DIST):
            y = w.dropna(subset=[a_, b_])
            print(cond, f"{a_} - {b_}: %.2f [%.2f, %.2f], n={len(y)}" % (*MM.M.ci(y[a_] - y[b_], y.base),))
    t = pd.DataFrame(out)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
