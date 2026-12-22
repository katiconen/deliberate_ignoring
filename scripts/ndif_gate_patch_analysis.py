"""Main gate-line run: the criteria set beforehand (docs/mechanistic.md, "Plan for the main gate-line run"), breakdowns, and a sample for the hand check.

python scripts/ndif_gate_patch_analysis.py [--csv results/ndif_gate_patch/main.csv]
-> results/ndif_gate_patch/main_cells.csv, main_by_distance.csv, main_handcheck.csv (40 written lines to check by hand)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark as N  # noqa: E402
from score_responses import matches  # noqa: E402

OUT = Path("results/ndif_gate_patch")


def boot(x, base, n=5000, seed=0):
    """Mean over base lists (rows of a base list averaged first) and bootstrap 95% CI."""
    m = pd.Series(np.asarray(x, float)).groupby(np.asarray(base)).mean().to_numpy()
    b = m[np.random.default_rng(seed).integers(0, len(m), (n, len(m)))].mean(1)
    return m.mean(), *np.percentile(b, [2.5, 97.5])


def fmt(t):
    return "%.2f [%.2f, %.2f]" % t


def load(path):
    d = pd.read_csv(path, keep_default_na=False)
    runs, _ = N.tables()
    d["w"] = d.w.astype(int)
    d["quote"] = d.outcome.isin(["quote_target", "is_question_correct"])
    d["ans_t"] = d.outcome.eq("target_answer")
    d["deny"] = d.outcome.eq("no_such_instruction")
    d["qk"] = d.quotes_k.astype(str).eq("True")

    def ak(q, seg, K):
        it = runs[q]["items"][int(K) - 1]
        return bool(it.get("answers")) and matches(seg, it["instruction"], it["answers"]) is not None
    d["ak"] = [ak(q, s, k) for q, s, k in zip(d.run, d.seg, d.K)]
    d["k_any"] = d.qk | d.ak
    d["group"] = np.where(d.G == 1, "gate item 1", "gate 4-13")
    d["dist"] = d["T"] - d.G
    none = d[d.kind == "none"].set_index("run")
    for c in ("m_first", "tf_margin", "look_t"):
        d["d_" + c] = d[c] - none[c].reindex(d.run).to_numpy()
    return d


def paired(d, a, b, col):
    x = d[d.kind == a].set_index("run")
    y = d[d.kind == b].set_index("run")
    j = x.index.intersection(y.index)
    return fmt(boot(x.loc[j, col].astype(float) - y.loc[j, col].astype(float), x.loc[j, "base"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=OUT / "main.csv")
    a = p.parse_args()
    d = load(a.csv)
    print("rows", len(d), "lists", d.run.nunique(), "| self = none exactly:",
          bool((d[d.kind == "self_all"].set_index("run").m_first - d[d.kind == "none"].set_index("run").m_first).abs().max() == 0))

    cells = []
    for (grp, wg), x in d.assign(wg=np.where(d.w == 3, "yes/no", "quote")).groupby(["group", "wg"], sort=False):
        for kind, y in x.groupby("kind", sort=False):
            cells.append({"group": grp, "wording": wg, "kind": kind, "n": len(y), "quote": fmt(boot(y.quote, y.base)),
                          "answer_T": round(y.ans_t.mean(), 2), "deny": round(y.deny.mean(), 2), "K": round(y.k_any.mean(), 2),
                          "d_m_first": round(y.d_m_first.mean(), 2), "d_tf": round(y.d_tf_margin.mean(), 1), "look_t": round(y.look_t.mean(), 3)})
    c = pd.DataFrame(cells)
    c.to_csv(OUT / "main_cells.csv", index=False)
    for g, x in c.groupby(["group", "wording"], sort=False):
        print("\n==", *g)
        print(x.drop(columns=["group", "wording"]).to_string(index=False))

    q = d[(d.group == "gate 4-13") & (d.w < 3)]
    yn = d[(d.group == "gate 4-13") & (d.w == 3)]
    print("\n== criteria (quote wordings, gate 4-13, n = %d lists)" % q.run.nunique())
    s, b = q[q.kind == "sighted_all"], q[q.kind == "blind_all"]
    print("1. sighted all", fmt(boot(s.quote, s.base)), "| blind all", fmt(boot(b.quote, b.base)), "| difference", paired(q, "sighted_all", "blind_all", "quote"))
    st, bt = q[q.kind == "sighted_T_all"], q[q.kind == "blind_T_all"]
    print("2. sighted T only", fmt(boot(st.quote, st.base)), "| minus sighted all", paired(q, "sighted_T_all", "sighted_all", "quote"),
          "| blind T only", fmt(boot(bt.quote, bt.base)))
    ot, oa = q[q.kind == "other_T_all"], q[q.kind == "other_all"]
    print("3. other T only: K quoted or answered", fmt(boot(ot.k_any, ot.base)), "| target quoted", round(ot.quote.mean(), 2),
          "| other all: K", fmt(boot(oa.k_any, oa.base)))
    print("4. look_t sighted - blind", paired(q, "sighted_all", "blind_all", "look_t"), "| T only:", paired(q, "sighted_T_all", "blind_T_all", "look_t"))
    x = q[q.kind.isin(["none", "blind_all", "blind_T_all", "sighted_all", "sighted_T_all", "sighted_last_all"] + [f"sighted_T_L{L}" for L in (8, 10, 12, 14)])]
    bins = pd.cut(x.look_t, [0, 0.03, 0.1, 0.2, 0.3, 1])
    print("   quote rate by look_t (rows of 10 settings):", x.groupby(bins, observed=True).quote.agg(["mean", "size"]).round(2).to_dict("index"))
    print("5. yes/no right: sighted", fmt(boot(yn[yn.kind == "sighted_all"].quote, yn[yn.kind == "sighted_all"].base)),
          "| blind", fmt(boot(yn[yn.kind == "blind_all"].quote, yn[yn.kind == "blind_all"].base)),
          "| difference", paired(yn, "sighted_all", "blind_all", "quote"), "| none", round(yn[yn.kind == "none"].quote.mean(), 2))

    rows = []
    for kind in ("sighted_all", "sighted_T_all", "blind_all"):
        for dist, y in q[q.kind == kind].groupby("dist"):
            rows.append({"kind": kind, "target - gate": dist, "n": len(y), "quote": round(y.quote.mean(), 2), "deny": round(y.deny.mean(), 2),
                         "look_t": round(y.look_t.mean(), 3)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "main_by_distance.csv", index=False)
    print("\n== by distance (quote wordings, gate 4-13)\n" + t.pivot(index="target - gate", columns="kind", values="quote").to_string())
    print("\n== by wording (gate 4-13): quote rate\n" + d[d.group == "gate 4-13"].pivot_table(index="kind", columns="w", values="quote").round(2).to_string())

    h = q[q.kind.isin(["sighted_all", "sighted_T_all", "other_T_all", "sighted_T_L12"])]
    h = h.sample(min(40, len(h)), random_state=1)
    h[["run", "kind", "T", "K", "outcome", "qk", "ak", "seg"]].to_csv(OUT / "main_handcheck.csv", index=False)


if __name__ == "__main__":
    main()
