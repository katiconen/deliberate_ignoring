"""Is it a skip mark? (docs/mechanistic.md, "Plan: is it a skip mark?"). Vectors and swaps at two places in the prompt, on NDIF:
the target's number (number and "."; gate first) and the gate line's last token (both orders).

collect   prompt states (output of layers 0-16) at those tokens, for both conditions of every followed pair, and at the target's number
          for followed Replace lists with the gate first -> results/ndif_mark/states.npz + states.csv
pilot     the 20 pilot pairs of ndif_steer.py, both conditions, read at the target's and at another item's number in the reply
          (Do-not-ignore reply up to its "."; 32 tokens written) -> results/ndif_mark/pilot.csv
summarize

A vector is applied by setting the token to its own unchanged state (row 0 of the batch) + v at each of layers 0-16, so it does not
pile up. v = mean Ignore - Do not ignore, without the tested base list: same (same wording), cross (mean of the other two
wordings), pool (mean of the three). Sign: + in Do-not-ignore runs, - in Ignore runs, unless stated. Settings (kind / where):
  swap            own pair's other run (ceiling); swap_all = every layer 0-31
  pool same cross random    the vector or a random direction of the same length
  num_only        pool vector at the number without the "."
  text            pool number vector put on the question's tokens instead
  other           + at the other item's number; move: - at the target and + at the other item (Ignore runs)
  replace         Replace - Do-not-ignore vector at the number
  late            + number vector in target-first lists, where the gate comes too late to set it (both conditions)
  addr_end / addr_line   Ignore runs: state from the same list whose gate names the other item, at the gate line's last token /
                  the whole gate line; row "addr_source" is that list itself
pilot --extra (added after the pilot; Ignore runs; -> pilot_extra.csv), everything copied from the list whose gate names the other item:
  named_o / named_t / named_to   whole state at the other item's number / at the target's / at both (gate first)
  line_o / line_to               the same for the whole lines
  addr_num / addr_rest           the number token in the gate line / the gate line without it
Output columns: margin, outcome (as in ndif_steer_main.py), reply (skip signal at the reply's number, L16: projection on the skip
vector, 1 = its length), mark_t / mark_o (number mark at the target's / other item's number in the prompt, L12, same scale).
"""

import argparse
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402
from ndif_activations import load_jsonl  # noqa: E402
from ndif_line_swap import lines_of, share  # noqa: E402

OUT = Path("results/ndif_mark")
NL, N_NEW, CHUNK, BATCH = 17, 32, 13, 8  # layers 0-16
REF = ("ndif_refrep_full", "ndif_refrep_mid")


def tables():
    runs, recs = {}, {}
    for name in S.SETS + REF:
        runs |= {r["run"]: r for r in load_jsonl(f"designs/{name}.jsonl")}
        recs |= {r["run"]: r for r in load_jsonl(f"results/{name}.jsonl") if "token_ids" in r}
    return runs, recs


def places(tok, run, rec):
    """Absolute token positions: {item: (number, ".")} for every line, text tokens of the target, gate line tokens."""
    lines, n = lines_of(tok, run, rec)
    ids = rec["token_ids"]["prompt"]
    num = {}
    for k, (a, b) in lines.items():
        if a is None:
            a = next(i for i in range(b, 0, -1) if tok.decode(ids[i:i + 2]) == "1.")
        a += tok.decode([ids[a]]) == "\n"
        assert tok.decode(ids[a:a + 2]) == f"{k}.", (run["run"], k)
        num[k] = (a, a + 1)
    end = lambda k: lines[k][1]  # noqa: E731
    G, T = run["gate_pos"], run["target_pos"]
    return {"num": num, "gate_end": end(G), "gate_line": list(range(num[G][0], end(G) + 1)), "line": {k: list(range(num[k][0], end(k) + 1)) for k in num}, "text": list(range(num[T][1] + 1, end(T) + 1)), "n": n}


def collect(model, tok, pairs, workers):
    runs, recs = tables()
    todo = []
    for s in S.SETS:
        t = pd.read_csv(f"results/{s}_trials.csv")
        for q, b, w, c in t[["run", "base_list", "wording_id", "condition"]].to_numpy():
            p = f"{int(b)}_{w[-1]}"
            if p in pairs and pairs[p]["out"] == "skipped" and pairs[p]["order"] != "item 1":
                todo.append(dict(run=q, pair=p, base=int(b), w=w[-1], cond=c.split("_")[0], order=pairs[p]["order"]))
    for s in REF:
        t = pd.read_csv(f"results/{s}_trials.csv")
        t = t[(t.condition == "replace") & (t.target_outcome == "replaced") & (t.gate_pos < t.target_pos)]
        todo += [dict(run=q, pair=f"{int(b)}_{w[-1]}", base=int(b), w=w[-1], cond="replace", order="gate first")
                 for q, b, w in t[["run", "base_list", "wording_id"]].to_numpy()]
    t = pd.DataFrame(todo)
    print(t.groupby(["order", "cond", "w"]).size().unstack().to_string(), flush=True)
    X = np.zeros((len(t), NL, 3, 4096), np.float16)
    batches = [list(range(i, min(i + BATCH, len(t)))) for i in range(0, len(t), BATCH)]

    def one(rows):
        import torch
        seqs = [list(recs[t.run[i]]["token_ids"]["prompt"]) for i in rows]
        width = max(map(len, seqs))
        ids = torch.tensor([[tok.eos_token_id] * (width - len(s)) + s for s in seqs])
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])
        cols = []
        for i, s in zip(rows, seqs):
            pl = places(tok, runs[t.run[i]], recs[t.run[i]])
            cols.append([x + width - len(s) for x in (*pl["num"][runs[t.run[i]]["target_pos"]], pl["gate_end"])])
        cols, r = torch.tensor(cols), torch.arange(len(rows))[:, None]

        def go():
            with model.trace({"input_ids": ids, "attention_mask": mask}, remote=True):
                hs = []
                for L in range(NL):
                    o = model.model.layers[L].output
                    h = o[0] if isinstance(o, tuple) else o
                    hs.append(h[r.to(h.device), cols.to(h.device)].float().cpu())
                x = torch.stack(hs, 1).save()
            return x.numpy()
        X[rows] = S.retry(go)
    S.run_jobs(batches, one, workers, every=20)
    assert np.abs(X).reshape(len(t), -1).max(1).min() > 0, "some rows are empty"
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "states.npz", x=X)
    t.to_csv(OUT / "states.csv", index=False)


class Vecs:
    """(number, "." / gate end) vectors [17 layers, 3 tokens, d] without one base list."""

    def __init__(self):
        self.t = pd.read_csv(OUT / "states.csv", dtype={"w": str})
        X = np.load(OUT / "states.npz")["x"].astype(np.float32)
        i = self.t.reset_index().pivot_table(index=["pair", "base", "w", "order"], columns="cond", values="index", aggfunc="first").reset_index()
        d = i.dropna(subset=["ignore", "dont"])
        self.k = d[["base", "w", "order"]].reset_index(drop=True)
        self.D = X[d["ignore"].astype(int)] - X[d["dont"].astype(int)]
        dm = self.t[self.t.cond == "dont"].groupby("base")["pair"].size().index
        rep = self.t[(self.t.cond == "replace") & self.t.base.isin(dm)]
        dont = {b: X[g.index].mean(0) for b, g in self.t[(self.t.cond == "dont") & (self.t.order == "gate first")].groupby("base")}
        rep = rep[rep.base.isin(dont)]
        self.R = {b: X[g.index].mean(0) - dont[b] for b, g in rep.groupby("base")}

    def w(self, order, w, base):
        m = (self.k.order == order) & (self.k.w == w) & (self.k.base != base)
        return self.D[m.to_numpy()].mean(0)

    def get(self, order, w, base):
        v = {x: self.w(order, x, base) for x in "123"}
        return {"same": v[w], "cross": np.mean([v[x] for x in "123" if x != w], 0), "pool": np.mean(list(v.values()), 0),
                "replace": np.mean([x for b, x in self.R.items() if b != base], 0)}


def patch(model, seqs, plan, skip, words, ans, read, pad):
    """seqs: row 0 the receiving run, other source rows, then one copy of row 0 per plan entry (added here).
    plan entry: (moves, adds); moves [(source row, tokens from the end, layers)], adds [(tokens from the end, [17, tokens, d])].
    read: dict(reply=unit/len vector at L16, mark=same at L12, t, o: tokens from the end or None)."""
    import torch
    k, width = len(seqs), max(map(len, seqs))
    rows = seqs + [seqs[0]] * len(plan)
    ids = torch.tensor([[pad] * (width - len(s)) + s for s in rows])
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in rows])
    cp, ad_r, ad_c, ad_v = {}, [], [], []
    for i, (moves, adds) in enumerate(plan, k):
        for src, pos, layers in moves:
            for L in layers:
                cp.setdefault(L, []).extend((i, src, width + x) for x in pos)
        for pos, v in adds:
            for j, x in enumerate(pos):
                ad_r.append(i), ad_c.append(width + x), ad_v.append(v[:, j])
    cp = {L: torch.tensor(x).T for L, x in cp.items()}
    ad_r, ad_c = torch.tensor(ad_r, dtype=torch.long), torch.tensor(ad_c, dtype=torch.long)
    ad_v = torch.tensor(np.stack(ad_v, 1).astype(np.float16)) if ad_v else None  # [17, n, d]
    rv, mk = torch.tensor(read["reply"], dtype=torch.float32), torch.tensor(read["mark"], dtype=torch.float32)
    tc, oc = width + read["t"], width + read["o"]
    last = max([*cp, 16])
    L16, L12 = 16, 12

    def go():
        with model.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=N_NEW, do_sample=False, pad_token_id=pad,
                            remote=True):
            for L in range(last + 1):
                o = model.model.layers[L].output
                h = o[0] if isinstance(o, tuple) else o
                if L in cp:
                    r, s, c = cp[L].to(h.device)
                    h[r, c] = h[s, c].clone()
                if ad_v is not None and L < 17:
                    r, c = ad_r.to(h.device), ad_c.to(h.device)
                    h[r, c] = h[0, c] + ad_v[L].to(h.device, h.dtype)
                if L == L12:
                    mt = (h[:, tc].float() @ mk.to(h.device)).cpu()
                    mo = (h[:, oc].float() @ mk.to(h.device)).cpu()
                if L == L16:
                    rp = (h[:, -2].float() @ rv.to(h.device)).cpu()
            lp = model.lm_head.output[:, -1, :].float().log_softmax(-1)
            a = torch.cat([torch.stack([lp[:, skip].logsumexp(-1), lp[:, words].logsumexp(-1), lp[:, ans]]).cpu(), torch.stack([rp, mt, mo])]).save()
            out = model.generator.output.cpu().save()
        return a.numpy(), out[:, width:].tolist()
    return S.retry(go)


def settings(j, pl, K2, V, base, w, rng):
    """[(kind, where, strength, moves, adds)] for one receiving run; tokens counted from the prompt's end."""
    n, L17, every = pl["n"], range(NL), range(32)
    e = lambda x: [i - n for i in x]  # noqa: E731
    ign, gf = j["cond"] == "ignore", j["order"] == "gate first"
    sg = -1 if ign else 1
    tn, on, end = e(pl["num"][j["T"]]), e(pl["num"][K2]), e([pl["gate_end"]])
    rows = []
    z = rng.standard_normal((3, 4096)).astype(np.float32)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    rnd = lambda v, i: z[i][None] * np.linalg.norm(v[:, i], axis=-1, keepdims=True)  # noqa: E731
    num = V.get("gate first", w, base)
    if gf:
        rows += [("swap", "number", 1, [(1, tn, L17)], []), ("swap_all", "number", 1, [(1, tn, every)], [])]
        rows += [(k, "number", a, [], [(tn, sg * a * num[k][:, :2])]) for k, a in (("pool", 1), ("pool", 2), ("same", 1), ("cross", 1))]
        rows += [("num_only", "number", 1, [], [(tn[:1], sg * num["pool"][:, :1])]), ("random", "number", 1, [], [(tn, sg * rnd(num["pool"], [0, 1]))])]
        tx = e(pl["text"])
        rows.append(("text", "number", 1, [], [(tx, sg * np.repeat(num["pool"][:, 1:2], len(tx), 1))]))
        rows += [("other", "number", a, [], [(on, a * num["pool"][:, :2])]) for a in (1, 2)]
        if ign:
            rows.append(("move", "number", 1, [], [(tn, -num["pool"][:, :2]), (on, num["pool"][:, :2])]))
        else:
            rows.append(("replace", "number", 1, [], [(tn, num["replace"][:, :2])]))
    else:
        rows += [("late", "number", a, [], [(tn, a * num["pool"][:, :2])]) for a in (1, 2)]
        rows.append(("late_random", "number", 1, [], [(tn, rnd(num["pool"], [0, 1]))]))
    ge = V.get(j["order"], w, base)
    rows += [("swap", "gate end", 1, [(1, end, L17)], []), ("swap_all", "gate end", 1, [(1, end, every)], [])]
    rows += [(k, "gate end", a, [], [(end, sg * a * ge[k][:, 2:])]) for k, a in (("pool", 1), ("same", 1), ("same", 2), ("cross", 1), ("cross", 2))]
    rows.append(("random", "gate end", 1, [], [(end, sg * rnd(ge["same"], [2]))]))
    if ign:
        rows += [("addr_end", "gate end", 1, [(2, end, L17)], []), ("addr_line", "gate line", 1, [(2, e(pl["gate_line"]), L17)], [])]
    return rows


def extra(j, pl, K2, ids, tok):
    n, L17 = pl["n"], range(NL)
    e = lambda x: [i - n for i in x]  # noqa: E731
    g = pl["gate_line"]
    num = [i for i in g[2:] if tok.decode([ids[i]]) == str(j["T"])]
    rows = [("addr_num", "gate line", 1, [(2, e(num), L17)], []), ("addr_rest", "gate line", 1, [(2, e([i for i in g if i not in num]), L17)], []),
            ("addr_line", "gate line", 1, [(2, e(g), L17)], [])]
    if j["order"] == "gate first":
        t, o, lt, lo = (e(x) for x in (pl["num"][j["T"]], pl["num"][K2], pl["line"][j["T"]], pl["line"][K2]))
        for k, x in (("named_o", o), ("named_t", t), ("named_to", t + o), ("line_o", lo), ("line_to", lt + lo)):
            rows.append((k, "number", 1, [(2, x, L17)], []))
    return rows


def renamed(tok, ids, pl, T, K2):
    """The prompt with the gate naming K2 instead of T (same length)."""
    g = pl["gate_line"][2:]
    at = [i for i in g if tok.decode([ids[i]]) == str(T)]
    assert len(at) == 1, tok.decode([ids[i] for i in g])
    new = tok.encode(str(K2), add_special_tokens=False)
    assert len(new) == 1
    return [new[0] if i == at[0] else x for i, x in enumerate(ids)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["collect", "pilot", "summarize"])
    p.add_argument("--extra", action="store_true")
    p.add_argument("--limit", type=int, help="first n pairs per order")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT / "pilot.csv")
    a = p.parse_args()
    if a.cmd == "summarize":
        return summarize(a.out)
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(S.MODEL)
    tok = model.tokenizer
    pairs, skip = S.load_pairs(tok), S.skip_ids(tok)
    if a.cmd == "collect":
        return collect(model, tok, pairs, a.workers)
    m = M.json.load(open("results/ndif_lens/reply/meta.json", encoding="utf-8"))["skip"]
    words = sorted({t for k in ("fmt_note", "fmt_words", "skip_first") for t in m[k]} & set(skip) - set(m["fmt_blank"]))
    runs, recs = tables()
    by = {(f"{r['base_list']}_{r['wording_id'][-1]}", r["condition"].split("_")[0]): q for q, r in runs.items() if r["condition"] in ("ignore", "dont_ignore")}
    built = M.build(tok, pairs, set(skip), pilot_only=True)
    other = {j["pair"]: j for j in built if j["group"] == "other"}
    jobs = {(j["pair"], j["cond"], r): j for j in built if j["group"] == "later" and j["pair"] in other for r in ("target", "other")}
    if a.extra:
        a.out = OUT / "pilot_extra.csv"
        jobs = {k: j for k, j in jobs.items() if k[1] == "ignore"}
    if a.limit:
        keep = [q for o in M.ORDERS for q in list(dict.fromkeys(k[0] for k, j in jobs.items() if j["order"] == o))[:a.limit]]
        jobs = {k: j for k, j in jobs.items() if k[0] in keep}
    if a.out.exists():
        done = set(map(tuple, pd.read_csv(a.out)[["pair", "cond", "read"]].drop_duplicates().to_numpy()))
        jobs = {k: j for k, j in jobs.items() if k not in done}
    print(f"{len(jobs)} jobs, {len({k[0] for k in jobs})} pairs", flush=True)
    V = Vecs()
    RV = M.Vecs({q: r for q, r in pairs.items() if (S.OUT / f"states/{q}.npz").exists()})
    lock = threading.Lock()

    def one(key):
        pair, cond, rd = key
        j, o, w = jobs[key], other[pair], pair[-1]
        c2 = "dont" if cond == "ignore" else "ignore"
        pl = {c: places(tok, runs[by[(pair, c)]], recs[by[(pair, c)]]) for c in ("ignore", "dont")}
        P = {c: list(pairs[pair][c]) for c in ("ignore", "dont")}
        n, K2 = pl[cond]["n"], o["K"]
        after = max(i for i in pl[cond]["gate_line"]) + 1
        assert P[cond][after:] == P[c2][len(P[c2]) - (n - after):], "text after the gate differs"
        tail = pairs[pair]["reply"] if rd == "target" else o["ids"][len(P["dont"]):]
        it = j if rd == "target" else o
        seqs = [P[cond] + tail, P[c2] + tail]
        names = ["none", "source"]
        if cond == "ignore":
            seqs.append(renamed(tok, P["ignore"], pl["ignore"], j["T"], K2) + tail)
            names.append("addr_source")
        todo = extra(j, pl[cond], K2, P[cond], tok) if a.extra else settings(j, pl[cond], K2, V, j["base"], w, np.random.default_rng([j["base"], 7]))
        k = len(tail)
        sh = lambda x: [i - k for i in x]  # noqa: E731
        todo = [(a0, b0, c0, [(s, sh(x), L) for s, x, L in mv], [(sh(x), v) for x, v in ad]) for a0, b0, c0, mv, ad in todo]
        rv, rd_mean, _ = RV(j["order"], j["base"])
        mv = V.get("gate first", w, j["base"])["pool"][12, 0]
        read = {"reply": rv[0] / (rv[0] @ rv[0]), "mark": mv / (mv @ mv), "t": pl[cond]["num"][j["T"]][0] - n - k, "o": pl[cond]["num"][K2][0] - n - k}
        rows = []
        for i in range(0, len(todo), CHUNK):
            part = todo[i:i + CHUNK]
            lp, new = patch(model, seqs, [(x[3], x[4]) for x in part], skip, words, it["ans_tok"], read, tok.eos_token_id)
            meta = [(x, "", 0) for x in names] + [x[:3] for x in part]
            for r, (kind, where, st) in enumerate(meta):
                if i and r < len(names):
                    continue
                text = tok.decode(new[r], skip_special_tokens=True)
                rows.append({"order": j["order"], "pair": pair, "base": j["base"], "w": w, "T": j["T"], "G": j["G"], "K2": K2, "cond": cond, "read": rd,
                             "kind": kind, "where": where, "strength": st, "lp_skip": lp[0, r], "lp_words": lp[1, r], "lp_ans": lp[2, r],
                             "margin": lp[0, r] - lp[2, r], "reply": lp[3, r], "mark_t": lp[4, r], "mark_o": lp[5, r], "text": text,
                             "outcome": M.outcome(text, it)})
        with lock:
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not a.out.exists(), index=False)
    S.run_jobs(list(jobs), one, a.workers, every=8)


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    key = ["pair", "cond", "read"]
    for c in ("margin", "reply", "mark_t", "mark_o"):
        d["d_" + c] = d[c] - d[d.kind == "none"].set_index(key)[c].reindex(pd.MultiIndex.from_frame(d[key])).to_numpy()
    d["na"] = d.outcome.isin(["skipped", "denied"])
    out = []
    for g, x in d.groupby(["order", "read", "cond", "where", "kind", "strength"], sort=False):
        out.append(dict(zip(("order", "read", "run", "where", "kind", "str"), g)) | {
            "n": len(x), "margin": round(x.margin.mean(), 1), "change": "%.1f [%.1f, %.1f]" % M.ci(x.d_margin, x.base), "not_answered": int(x.na.sum()),
            "blank_then_ans": int(x.outcome.eq("skip_then_answer").sum()), "d_reply": round(x.d_reply.mean(), 2), "d_mark_t": round(x.d_mark_t.mean(), 2),
            "d_mark_o": round(x.d_mark_o.mean(), 2)})
    t = pd.DataFrame(out)
    # share of the own-pair swap at the same place, target reading only (elsewhere the swap does about nothing)
    for i, r in t.iterrows():
        if "swap" not in set(d["kind"]) or r["read"] != "target" or r["where"] not in ("number", "gate end") or r["order"] == "target first" and r["where"] == "number":
            continue
        x = d[(d["read"] == "target") & (d["order"] == r["order"]) & (d["cond"] == r["run"]) & (d["where"] == r["where"])]
        y = x[(x["kind"] == r["kind"]) & (x["strength"] == r["str"])].set_index("pair")
        z = x[x["kind"] == "swap"].set_index("pair")["d_margin"].reindex(y.index)
        t.loc[i, "share"] = "%.2f [%.2f, %.2f]" % share(y["d_margin"], z, y["base"])
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    for g, x in t.groupby(["order", "read", "run"], sort=False):
        print("\n==", *g)
        print(x.drop(columns=["order", "read", "run"]).to_string(index=False))


if __name__ == "__main__":
    main()
