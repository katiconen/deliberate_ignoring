"""Main run of the skip mark test (docs/mechanistic.md, "Plan for the main run: named and ignore apart"), on NDIF. Uses the parts of ndif_mark.py.

collect   for every followed gate-first pair: number and "." of the target and of one random later item, with the gate naming either of them,
          in both conditions (layers 0-16) -> results/ndif_mark/cells.npz [pair, gate names (T, K), cond (dont, ignore), item (T, K), layer, token, d]
check     geometry of the vectors (D - B first)
plan      job counts (offline)
run       -> results/ndif_mark/main.csv
summarize

Cells at one item's number: A = Do not ignore, named; B = Do not ignore, other named; C = Ignore, named; D = Ignore, other named.
named = A - B, ignore = C - A, both = C - B, full = C - D, unnamed = D - B.
"""

import argparse
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark as N  # noqa: E402
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402
from ndif_line_swap import share  # noqa: E402

OUT, NL = N.OUT, N.NL
CONDS = ("dont", "ignore")
PILOT = set(M.json.loads((S.OUT / "pilot_pairs.json").read_text(encoding="utf-8")))


def run_index(runs):
    return {(f"{r['base_list']}_{r['wording_id'][-1]}", r["condition"].split("_")[0]): q for q, r in runs.items() if r["condition"] in ("ignore", "dont_ignore")}


def collect(model, tok, pairs, workers):
    import torch
    runs, recs = N.tables()
    by, rng, todo = run_index(runs), np.random.default_rng(3), []
    for p, r in pairs.items():
        later = [k for k in range(r["G"] + 1, 17) if k != r["T"]]
        if r["out"] == "skipped" and r["order"] == "gate first" and later:
            todo.append(dict(pair=p, base=r["base"], w=p[-1], T=r["T"], G=r["G"], K=int(rng.choice(later))))
    t = pd.DataFrame(todo)
    print(t.groupby("w").agg(pairs=("pair", "size"), bases=("base", "nunique")).to_string(), flush=True)
    X = np.zeros((len(t), 2, 2, 2, NL, 2, 4096), np.float16)
    batches = [list(range(i, min(i + 2, len(t)))) for i in range(0, len(t), 2)]

    def one(rows):
        seqs, cols = [], []
        for i in rows:
            x = t.iloc[i]
            for g in (x["T"], x["K"]):
                for c in CONDS:
                    q = by[(x["pair"], c)]
                    pl, ids = N.places(tok, runs[q], recs[q]), list(pairs[x["pair"]][c])
                    seqs.append(ids if g == x["T"] else N.renamed(tok, ids, pl, x["T"], x["K"]))
                    cols.append([y - len(ids) for k in (x["T"], x["K"]) for y in pl["num"][k]])
        width = max(map(len, seqs))
        ids = torch.tensor([[tok.eos_token_id] * (width - len(s)) + s for s in seqs])
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])
        c, r = torch.tensor(cols) + width, torch.arange(len(seqs))[:, None]

        def go():
            with model.trace({"input_ids": ids, "attention_mask": mask}, remote=True):
                hs = []
                for L in range(NL):
                    o = model.model.layers[L].output
                    h = o[0] if isinstance(o, tuple) else o
                    hs.append(h[r.to(h.device), c.to(h.device)].float().cpu())
                x = torch.stack(hs, 1).save()
            return x.numpy()
        y = S.retry(go)  # [pair * gate * cond, layer, item * token, d]
        X[rows] = y.reshape(len(rows), 2, 2, NL, 2, 2, 4096).transpose(0, 1, 2, 4, 3, 5, 6)
    S.run_jobs(batches, one, workers, every=20)
    assert np.abs(X).reshape(len(t), -1).max(1).min() > 0, "some pairs are empty"
    np.savez(OUT / "cells.npz", x=X)
    t.to_csv(OUT / "cells.csv", index=False)


class Cells:
    """Cell means without one base list: [17 layers, 2 tokens, d]."""

    def __init__(self):
        self.t = pd.read_csv(OUT / "cells.csv", dtype={"w": str})
        X = np.load(OUT / "cells.npz")["x"].astype(np.float32)
        nm = lambda c: (X[:, 0, c, 0] + X[:, 1, c, 1]) / 2  # noqa: E731  gate T item T, gate K item K
        un = lambda c: (X[:, 1, c, 0] + X[:, 0, c, 1]) / 2  # noqa: E731
        self.c = {"A": nm(0), "B": un(0), "C": nm(1), "D": un(1)}

    def vec(self, w, base):
        m = ((self.t.w == w) & (self.t.base != base)).to_numpy()
        c = {k: x[m].mean(0) for k, x in self.c.items()}
        return {"named": c["A"] - c["B"], "ignore": c["C"] - c["A"], "both": c["C"] - c["B"], "full": c["C"] - c["D"], "unnamed": c["D"] - c["B"]}

    def get(self, w, base):
        v = {x: self.vec(x, base) for x in "123"}
        mean = lambda ws: {k: np.mean([v[x][k] for x in ws], 0) for k in v["1"]}  # noqa: E731
        return {"pool": mean("123"), "cross": mean([x for x in "123" if x != w]), "same": v[w]}


def check():
    V = Cells()
    u = lambda x: x / np.linalg.norm(x)  # noqa: E731
    v = V.get("1", -1)["pool"]
    per = {w: V.vec(w, -1) for w in "123"}
    for tk, nm in ((0, "number"), (1, ".")):
        rows = []
        for L in (0, 2, 4, 6, 8, 10, 12, 14, 16):
            g = lambda k: v[k][L, tk]  # noqa: E731
            r = {"layer": L} | {"len_" + k: np.linalg.norm(g(k)) for k in ("ignore", "named", "both", "full", "unnamed")}
            r |= {"cos_ign_named": u(g("ignore")) @ u(g("named")), "cos_ign_unnamed": u(g("ignore")) @ u(g("unnamed")), "cos_named_full": u(g("named")) @ u(g("full"))}
            for k in ("ignore", "named"):
                r["wordings_" + k] = np.mean([u(per[a][k][L, tk]) @ u(per[b][k][L, tk]) for a, b in ("12", "13", "23")])
            # single lists: part of D - B (per pair) in the direction of ignore, relative to the length of ignore
            d, c, i = ((V.c[a] - V.c[b])[:, L, tk] for a, b in ("DB", "CA", "AB"))
            r["unnamed_along_ignore"] = (d @ u(g("ignore"))).mean() / np.linalg.norm(g("ignore"))
            rows.append(r)
        print(f"\n== {nm}\n" + pd.DataFrame(rows).round(2).to_string(index=False))


def jobs_of(tok, pairs, skip):
    """One pair per base list and order with wordings balanced (pairs with a readable later item first), item 1: all pairs."""
    pairs = {p: r for p, r in pairs.items() if (S.OUT / f"states/{p}.npz").exists()}
    built = [j for w in "123" for j in M.build(tok, {p: r for p, r in pairs.items() if p[-1] == w or p in PILOT}, set(skip)) if j["pair"][-1] == w]
    other = {j["pair"]: j for j in built if j["group"] == "other" and (j["K"] > j["G"]) == (j["T"] > j["G"])}
    out, rng = [], np.random.default_rng(5)
    for o in M.ORDERS:
        c = {}
        for j in built:
            if j["group"] == "later" and j["order"] == o and j["cond"] == "dont":
                c.setdefault(j["base"], []).append(j["pair"])
        n = dict.fromkeys("123", 0)
        for b in sorted(c, key=lambda b: (len(c[b]), rng.random())):  # fewest choices first
            ps = [q for q in c[b] if q in other] or c[b]
            q = min(ps, key=lambda q: (n[q[-1]], rng.random()))
            n[q[-1]] += 1
            out += [dict(j, read="target", other=other.get(q)) for j in built if j["group"] == "later" and j["pair"] == q]
            if q in other:
                out += [dict(other[q], cond=x, read="other", other=other[q]) for x in (CONDS if o == "gate first" else ("ignore",))]
    return out + [dict(j, read="target", other=None) for j in built if j["group"] == "item1"]


def natural(V, X, order, w, base, rng):
    """Difference between two Do-not-ignore lists at the gate's end, [17, d]."""
    i = V.t.index[(V.t.cond == "dont") & (V.t.order == order) & (V.t.w == w) & (V.t.base != base)].to_numpy()
    a, b = rng.choice(i, 2, replace=False)
    return X[a] - X[b]


def settings(j, pl, C, V, X, rng):
    """[(kind, where, moves, adds)], tokens from the prompt's end; source rows: 1 other condition, 2 own with the gate naming the
    other item, 3 the other condition with the gate naming the other item."""
    n, L17, w, base = pl["n"], range(NL), j["pair"][-1], j["base"]
    e = lambda x: [i - n for i in x]  # noqa: E731
    ign, sg = j["cond"] == "ignore", -1 if j["cond"] == "ignore" else 1
    z = rng.standard_normal((3, 4096)).astype(np.float32)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    rnd = lambda v: z[None, :v.shape[1]] * np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731
    c, rows = C.get(w, base), []
    p, tn = c["pool"], e(pl["num"][j["T"]])
    if j["read"] == "other":
        on = e(pl["num"][j["K"]])
        if j["order"] == "gate first":
            # row 1 = other condition, gate names the target; 2 = own condition, gate names this item; 3 = other condition, names this item
            rows += [(f"copy_{x}", "number", [(r, on, L17)], []) for x, r in ((("B", 1), ("C", 2), ("A", 3)) if ign else (("D", 1), ("A", 2), ("C", 3)))]
            rows += [(k, "number", [], [(on, p[k])]) for k in ("named", "ignore", "both", "full")]
            rows += [("both_cross", "number", [], [(on, c["cross"]["both"])]), ("random", "number", [], [(on, rnd(p["both"]))])]
    elif j["order"] == "gate first":
        rows += [("swap", "number", [(1, tn, L17)], [])] + [(k, "number", [], [(tn, sg * c[k]["ignore"])]) for k in ("pool", "same", "cross")]
        rows += [("random", "number", [], [(tn, rnd(p["ignore"]))]), ("unname", "number", [], [(tn, -p["named"])]),
                 ("random_named", "number", [], [(tn, rnd(p["named"]))])]
        tx = e(pl["text"])
        rows.append(("text", "number", [], [(tx, sg * np.repeat(p["ignore"][:, 1:], len(tx), 1))]))
        if j["other"]:
            rows += [("copy_unname", "number", [(2, tn, L17)], []), ("both_at_other", "number", [], [(e(pl["num"][j["other"]["K"]]), p["both"])])]
    else:
        rows += [(k, "number", [], [(tn, p[k])]) for k in ("named", "ignore", "both", "full")]
        rows += [("both_cross", "number", [], [(tn, c["cross"]["both"])]), ("random", "number", [], [(tn, rnd(p["both"]))])]
    if j["order"] != "item 1":
        end, g = e([pl["gate_end"]]), V.get(j["order"], w, base)
        nat = natural(V, X, j["order"], w, base, rng)[:, None]
        nat *= np.linalg.norm(g["same"][:, 2:], axis=-1, keepdims=True) / np.maximum(np.linalg.norm(nat, axis=-1, keepdims=True), 1e-6)
        ctrl = [("random", "gate end", [], [(end, rnd(g["same"][:, 2:]))]), ("natural", "gate end", [], [(end, nat)])]
        if j["read"] == "target":
            rows += [("swap", "gate end", [(1, end, L17)], [])] + [(k, "gate end", [], [(end, sg * g[k][:, 2:])]) for k in ("same", "cross")] + ctrl
        elif ign:
            rows += ctrl
        if ign and j["other"]:
            rows.append(("addr_end", "gate end", [(2, end, L17)], []))
    return rows


def run(model, tok, pairs, skip, words, jobs, path, workers):
    runs, recs = N.tables()
    by, C, V = run_index(runs), Cells(), N.Vecs()
    X = np.load(OUT / "states.npz")["x"][:, :, 2].astype(np.float32)
    RV = M.Vecs({q: r for q, r in pairs.items() if (S.OUT / f"states/{q}.npz").exists()})
    lock = threading.Lock()

    def one(i):
        j = jobs[i]
        pair, cond, c2 = j["pair"], j["cond"], "dont" if j["cond"] == "ignore" else "ignore"
        pl = {c: N.places(tok, runs[by[(pair, c)]], recs[by[(pair, c)]]) for c in CONDS}
        P = {c: list(pairs[pair][c]) for c in CONDS}
        n, after = pl[cond]["n"], max(pl[cond]["gate_line"]) + 1
        assert P[cond][after:] == P[c2][len(P[c2]) - (n - after):], "text after the gate differs"
        tail = pairs[pair]["reply"] if j["read"] == "target" else j["ids"][len(P["dont"]):]
        K2 = j["other"]["K"] if j["other"] else None
        names, seqs = ["none", "source"], [P[cond] + tail, P[c2] + tail]
        if K2:
            names += ["renamed", "source_renamed"]
            seqs += [N.renamed(tok, P[c], pl[c], j["T"], K2) + tail for c in (cond, c2)]
        k = len(tail)
        sh = lambda x: [y - k for y in x]  # noqa: E731
        todo = [(a, b, [(s, sh(x), L) for s, x, L in mv], [(sh(x), v) for x, v in ad])
                for a, b, mv, ad in settings(j, pl[cond], C, V, X, np.random.default_rng([j["base"], 11]))]
        rv = RV("target first" if j["order"] == "item 1" else j["order"], j["base"])[0][0]
        mv = C.get(pair[-1], j["base"])["pool"]["ignore"][12, 0]
        read = {"reply": rv / (rv @ rv), "mark": mv / (mv @ mv), "t": pl[cond]["num"][j["T"]][0] - n - k, "o": pl[cond]["num"][K2 or j["T"]][0] - n - k}
        rows = []
        for a in range(0, len(todo), N.CHUNK):
            part = todo[a:a + N.CHUNK]
            lp, new = N.patch(model, seqs, [x[2:] for x in part], skip, words, j["ans_tok"], read, tok.eos_token_id)
            for r, (kind, where) in enumerate([(x, "") for x in names] + [x[:2] for x in part]):
                if a and r < len(names):
                    continue
                text = tok.decode(new[r], skip_special_tokens=True)
                rows.append({"order": j["order"], "pair": pair, "base": j["base"], "w": pair[-1], "T": j["T"], "G": j["G"], "K2": K2, "cond": cond, "read": j["read"],
                             "kind": kind, "where": where, "lp_skip": lp[0, r], "lp_words": lp[1, r], "lp_ans": lp[2, r], "margin": lp[0, r] - lp[2, r],
                             "reply": lp[3, r], "mark_t": lp[4, r], "mark_o": lp[5, r], "text": text, "outcome": M.outcome(text, j)})
        with lock:
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    S.run_jobs(range(len(jobs)), one, workers, every=25)


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    key = ["order", "pair", "cond", "read"]
    for c in ("margin", "reply", "mark_t", "mark_o"):
        d["d_" + c] = d[c] - d[d.kind == "none"].set_index(key)[c].reindex(pd.MultiIndex.from_frame(d[key])).to_numpy()
    d["na"] = d.outcome.isin(["skipped", "denied"])
    out = []
    for (o, rd, cond), x in d.groupby(["order", "read", "cond"], sort=False):
        ceil = {"number": "copy_C" if rd == "other" else "swap", "gate end": "swap"}
        for (where, kind), y in x.groupby(["where", "kind"], sort=False):
            r = {"order": o, "read": rd, "run": cond, "where": where, "kind": kind, "n": len(y), "bases": y.base.nunique(), "margin": round(y.margin.mean(), 1),
                 "change": "%.1f [%.1f, %.1f]" % M.ci(y.d_margin, y.base), "not_answered": "%.2f [%.2f, %.2f]" % M.ci(y.na.astype(float), y.base),
                 "then_ans": round(y.outcome.eq("skip_then_answer").mean(), 2), "d_reply": round(y.d_reply.mean(), 2)}
            z = x[(x["where"] == where) & (x.kind == ceil.get(where))].set_index("pair").d_margin.reindex(y.pair)
            if where and z.notna().all() and len(z):
                r["share"] = "%.2f [%.2f, %.2f]" % share(y.d_margin, z, y.base)
            out.append(r)
        if (x.kind == "copy_C").any():  # the same contrast for the list's own whole states; the run's own cell is B (dont) or D (ignore)
            q = x.pivot(index=["pair", "base"], columns=["where", "kind"], values="margin").reset_index()
            cell = {c: q["number"][f"copy_{c}"] for c in "ABCD" if c != ("D" if cond == "ignore" else "B")}
            cell["D" if cond == "ignore" else "B"] = q[""]["none"]
            print(o, rd, cond, "own states, C - A - D + B, margin %.2f [%.2f, %.2f]" % M.ci(cell["C"] - cell["A"] - cell["D"] + cell["B"], q["base"]))
        if not (x.kind == "both").any():
            continue
        q = x[x["where"] == "number"].pivot(index=["pair", "base"], columns="kind", values=["d_margin", "na"]).astype(float).reset_index()
        for m in ("d_margin", "na"):
            v = q[m]["both"] - q[m]["named"] - q[m]["ignore"] + (x[x.kind == "none"].set_index("pair").na.reindex(q["pair"]).to_numpy() if m == "na" else 0)
            print(o, rd, cond, "both - (named + ignore),", m, "%.2f [%.2f, %.2f]" % M.ci(v, q["base"]))
    t = pd.DataFrame(out)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    for g, x in t.groupby(["order", "read", "run"], sort=False):
        print("\n==", *g)
        print(x.drop(columns=["order", "read", "run"]).fillna("").to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["collect", "check", "plan", "run", "summarize"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-group", type=int, help="first jobs of every group only (smoke test)")
    p.add_argument("--out", type=Path, default=OUT / "main.csv")
    a = p.parse_args()
    if a.cmd == "check":
        return check()
    if a.cmd == "summarize":
        return summarize(a.out)
    if a.cmd == "plan":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(S.MODEL, local_files_only=True)
    else:
        from judge import load_env_file
        load_env_file()
        from nnsight import CONFIG, LanguageModel
        CONFIG.APP.REMOTE_LOGGING = False
        model = LanguageModel(S.MODEL)
        tok = model.tokenizer
    pairs, skip = S.load_pairs(tok), S.skip_ids(tok)
    if a.cmd == "collect":
        return collect(model, tok, pairs, a.workers)
    jobs = jobs_of(tok, pairs, skip)
    t = pd.DataFrame(jobs)
    t["w"] = t.pair.str[-1]
    print(t.groupby(["order", "read", "cond", "w"]).size().unstack().assign(bases=t.groupby(["order", "read", "cond"]).base.nunique()).to_string(), flush=True)
    assert not set(t.base) & {pairs[q]["base"] for q in PILOT}
    if a.cmd == "plan":
        return
    if a.per_group:
        jobs = [jobs[i] for i in t.groupby(["order", "read", "cond"], sort=False).head(a.per_group).index]
    if a.out.exists():
        done = set(map(tuple, pd.read_csv(a.out)[["order", "pair", "cond", "read"]].drop_duplicates().to_numpy()))
        jobs = [j for j in jobs if (j["order"], j["pair"], j["cond"], j["read"]) not in done]
    print(len(jobs), "jobs", flush=True)
    m = M.json.load(open("results/ndif_lens/reply/meta.json", encoding="utf-8"))["skip"]
    words = sorted({x for k in ("fmt_note", "fmt_words", "skip_first") for x in m[k]} & set(skip) - set(m["fmt_blank"]))
    run(model, tok, pairs, skip, words, jobs, a.out, a.workers)


if __name__ == "__main__":
    main()
