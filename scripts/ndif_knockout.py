"""Does the reply's number read the prompt mark? Attention knockout (docs/mechanistic.md, "Plan: does the reply's number read the prompt mark?"), on NDIF.

From the reply's number token onwards (its number, its ".", and every token written after them; or from the reply's first token: "reply"),
the queries may not attend to chosen prompt tokens (keys) in chosen layers. The block is made by replacing the boolean attention mask
[batch, 1, queries, keys] (True = may attend) that each layer's self_attn receives with an edited copy. Generation runs without the
KV cache, so every step is a full pass that gets the full mask (with the cache, later steps get a [batch, 1, 1, 1] mask and a no-op edit
breaks the output; scripts/ndif_knockout_probe.py). Both conditions continue from the Do-not-ignore reply up to the "." after the item's number.

pilot      the 20 pilot pairs of ndif_steer.py (10 per order), both conditions, read at the target; gate first also Do not ignore read at
           another item (test 3) -> results/ndif_knockout/pilot.csv
check      the same batch with and without the mask edit (nothing blocked in row 0): must be equal. Every row gets one pad token on the
           left: without padding the model gets no mask and uses its causal kernel, and a mask built by hand differs by rounding (up to 0.2 nats)
summarize

Kinds (keys blocked, all layers unless a band is named; queries from the reply's number unless "_reply"):
  noop          mask replaced, nothing blocked
  t_num t_line  target's number and "." / the target's whole line;   o_num o_line  the same for another item (control, same count)
  gate          the gate line;   t_num+gate   both;   t_num_L0-7 ... L24-31   target's number in one band of layers
  t_num_reply t_line_reply      queries from the reply's first token
  test 3 (Do not ignore, read at another item K): add = K's own-number "both" vector at K's number and "." (layers 0-16);
  add+o_num add+o_line add+t_num   the same plus a block;   o_num alone
Columns: margin (log P(skip start) - log P(answer start) at the next token), outcome, r_skip / r_ign / r_named (projection of the reply's
number at L16 on the skip vector / the prompt ignore and named vectors at L16, 1 = the vector's length).
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark as N  # noqa: E402
import ndif_mark_main as MM  # noqa: E402
import ndif_mark_numbers_steer as NS  # noqa: E402
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402
from ndif_line_swap import share  # noqa: E402

OUT = Path("results/ndif_knockout")
NLAY, N_NEW, CHUNK = 32, 32, 13
END = {128001, 128008, 128009}  # <|end_of_text|>, <|eom_id|>, <|eot_id|>
BANDS = {"L0-7": range(0, 8), "L8-15": range(8, 16), "L16-23": range(16, 24), "L24-31": range(24, 32)}
ALL = range(NLAY)


def masked(model, seq, plan, skip, words, ans, read, pad, n_new=N_NEW, edit=True):
    """seq: the receiving run (prompt + reply up to the "."); row 0 = seq without a block, then one row per plan entry.
    plan entry: (blocks, adds); blocks [(keys from the end of seq, layers, first query from the end of seq)];
    adds [(tokens from the end of seq, [17, tokens, d])], as ndif_mark.patch (row 0's state + v at layers 0-16, at every step)."""
    import torch
    W, B = len(seq) + 1, 1 + len(plan)  # one pad token on the left, so the model builds its own boolean mask (and the same kernel runs
    ids = torch.tensor([[pad] + seq] * B)  # with and without the edit); positions come from the mask, so they do not change
    att = torch.ones_like(ids)
    att[:, 0] = 0
    kb = torch.zeros(NLAY, B, W, dtype=torch.bool)
    qs = torch.full((B,), 10 ** 6, dtype=torch.long)
    ad_r, ad_c, ad_v = [], [], []
    for i, (blocks, adds) in enumerate(plan, 1):
        for keys, layers, q in blocks:
            for L in layers:
                kb[L, i, [W + k for k in keys]] = True
            qs[i] = min(int(qs[i]), W + q)
        for pos, v in adds:
            for j, x in enumerate(pos):
                ad_r.append(i), ad_c.append(W + x), ad_v.append(v[:, j])
    ad_r, ad_c = torch.tensor(ad_r, dtype=torch.long), torch.tensor(ad_c, dtype=torch.long)
    ad_v = torch.tensor(np.stack(ad_v, 1).astype(np.float16)) if ad_v else None  # [17, n, d]
    rv = torch.tensor(np.stack([read["skip"], read["ignore"], read["named"]], 1), dtype=torch.float32)  # [d, 3]
    used = sorted({L for L in ALL if kb[L].any()})

    def go():
        with model.generate({"input_ids": ids, "attention_mask": att}, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False,
                            pad_token_id=pad, use_cache=False, remote=True) as tr:  # min: a loop over fewer steps than asked never ends
            res = list().save()
            step = 0
            for _ in tr.iter[:n_new]:
                for L in range(NLAY):
                    if edit:
                        a = model.model.layers[L].self_attn
                        args, kw = a.inputs
                        m = kw["attention_mask"]
                        if m is None:  # no padding: the model would use its causal kernel; build the causal mask instead
                            Q = kw["hidden_states"].shape[1] if "hidden_states" in kw else args[0].shape[1]
                            m = torch.ones(Q, Q, dtype=torch.bool, device=kw["position_embeddings"][0].device).tril()[None, None].expand(B, 1, Q, Q)
                        m = m.clone()
                        if L in used:
                            Q = m.shape[-1]
                            q = torch.arange(Q, device=m.device)[None] >= qs.to(m.device)[:, None]  # [B, Q]
                            k = torch.zeros(B, Q, dtype=torch.bool, device=m.device)
                            k[:, :W] = kb[L].to(m.device)
                            m[:, 0] &= ~(q[:, :, None] & k[:, None, :])
                        a.inputs = (args, {**kw, "attention_mask": m})
                    if L <= 16 and (ad_v is not None or step == 0 and L == 16):
                        o = model.model.layers[L].output
                        h = o[0] if isinstance(o, tuple) else o
                        if ad_v is not None:
                            r, c = ad_r.to(h.device), ad_c.to(h.device)
                            h[r, c] = h[0, c] + ad_v[L].to(h.device, h.dtype)
                        if step == 0 and L == 16:
                            rp = (h[:, W - 2].float() @ rv.to(h.device)).cpu()
                if step == 0:
                    lp = model.lm_head.output[:, -1, :].float().log_softmax(-1)
                    res.append(torch.cat([torch.stack([lp[:, skip].logsumexp(-1), lp[:, words].logsumexp(-1), lp[:, ans]]).cpu(), rp.T]))
                step += 1
            out = model.generator.output.cpu().save()
        cut = lambda x: x[:next((i for i, t in enumerate(x) if t in END), len(x))]  # noqa: E731  up to the first end token
        return res[0].numpy(), [cut(x) for x in out[:, W:].tolist()]
    return S.retry(go)


def kinds(pl, T, K2, tail):
    """[(kind, blocks, adds)] for a target read; keys as offsets from the end of the prompt (made relative to seq later)."""
    n = pl["n"]
    e = lambda x: [i - n for i in x]  # noqa: E731
    tn, tl, on, ol, g = e(pl["num"][T]), e(pl["line"][T]), e(pl["num"][K2]), e(pl["line"][K2]), e(pl["gate_line"])
    nq, rq = "num", "reply"
    rows = [("noop", [], []), ("t_num", [(tn, ALL, nq)], []), ("t_line", [(tl, ALL, nq)], []), ("o_num", [(on, ALL, nq)], []),
            ("o_line", [(ol, ALL, nq)], []), ("gate", [(g, ALL, nq)], []), ("t_num+gate", [(tn + g, ALL, nq)], [])]
    rows += [(f"t_num_{b}", [(tn, L, nq)], []) for b, L in BANDS.items()]
    rows += [("t_num_reply", [(tn, ALL, rq)], []), ("t_line_reply", [(tl, ALL, rq)], [])]
    return rows


def kinds3(pl, T, K, v):
    n = pl["n"]
    e = lambda x: [i - n for i in x]  # noqa: E731
    on, ol, tn = e(pl["num"][K]), e(pl["line"][K]), e(pl["num"][T])
    add = [(on, v)]
    return [("noop", [], []), ("add", [], add), ("add+o_num", [(on, ALL, "num")], add), ("add+o_line", [(ol, ALL, "num")], add),
            ("add+t_num", [(tn, ALL, "num")], add), ("o_num", [(on, ALL, "num")], [])]


def jobs_of(tok, pairs, skip, limit=None):
    built = M.build(tok, pairs, set(skip), pilot_only=True)
    other = {j["pair"]: j for j in built if j["group"] == "other"}
    jobs = [dict(j, read="target", other=other[j["pair"]]) for j in built if j["group"] == "later" and j["pair"] in other]
    jobs += [dict(o, read="other", other=o) for o in other.values() if o["order"] == "gate first"]
    if limit:
        keep = {q for o in M.ORDERS for q in list(dict.fromkeys(j["pair"] for j in jobs if j["order"] == o))[:limit]}
        jobs = [j for j in jobs if j["pair"] in keep]
    return jobs


def run(model, tok, pairs, skip, words, jobs, path, workers, check=False):
    runs, recs = N.tables()
    by, C = MM.run_index(runs), MM.Cells()
    NS.NV = NS.NV or NS.NumVecs()
    RV = M.Vecs({q: r for q, r in pairs.items() if (S.OUT / f"states/{q}.npz").exists()})
    lock = threading.Lock()

    def one(i):
        j = jobs[i]
        pair, cond, T, K2 = j["pair"], j["cond"], j["T"], j["other"]["K"]
        q = by[(pair, cond)]
        pl, P = N.places(tok, runs[q], recs[q]), list(pairs[pair][cond])
        tail = pairs[pair]["reply"] if j["read"] == "target" else j["ids"][len(P):]
        assert j["read"] == "target" or P == j["ids"][:len(P)]
        seq, k, item = P + tail, len(tail), (T if j["read"] == "target" else K2)
        assert tok.decode(seq[-2:]).strip() == f"{item}.", tok.decode(seq[-4:])
        if j["read"] == "target":
            todo = kinds(pl, T, K2, tail)
        else:
            v = NS.NV.get(K2, j["base"], np.random.default_rng([j["base"], 13]))["own"]["both"]
            todo = kinds3(pl, T, K2, v.astype(np.float32))
        qf = {"num": -2, "reply": -k}
        todo = [(a, [([x - k for x in keys], L, qf[qq]) for keys, L, qq in bl], [([x - k for x in p], v) for p, v in ad]) for a, bl, ad in todo]
        rv = RV(j["order"], j["base"])[0][0]
        c = C.get(pair[-1], j["base"])["pool"]
        ig, nm = c["ignore"][16, 0], c["named"][16, 0]
        read = {"skip": rv / (rv @ rv), "ignore": ig / (ig @ ig), "named": nm / (nm @ nm)}
        if check:
            part = todo[:CHUNK]
            a = [masked(model, seq, [x[1:] for x in part], skip, words, j["ans_tok"], read, tok.eos_token_id, edit=e) for e in (True, False)]
            print(pair, cond, j["read"], "row 0 |diff| %.4g" % np.abs(a[0][0][:, 0] - a[1][0][:, 0]).max(), "same text:", tok.decode(a[0][1][0], skip_special_tokens=True) == tok.decode(a[1][1][0], skip_special_tokens=True),
                  "| blocked rows, edit vs none, margin change:", np.round((a[0][0][0, 1:] - a[0][0][2, 1:]) - (a[1][0][0, 1:] - a[1][0][2, 1:]), 2).tolist(),
                  flush=True)
            if tok.decode(a[0][1][0], skip_special_tokens=True) != tok.decode(a[1][1][0], skip_special_tokens=True):
                print("   edit:", repr(tok.decode(a[0][1][0])), "\n   none:", repr(tok.decode(a[1][1][0])), flush=True)
            return
        rows, t0 = [], time.time()
        for s in range(0, len(todo), CHUNK):
            part = todo[s:s + CHUNK]
            lp, new = masked(model, seq, [x[1:] for x in part], skip, words, j["ans_tok"], read, tok.eos_token_id)
            for r, kind in enumerate(["none"] + [x[0] for x in part]):
                if s and not r:
                    continue
                text = tok.decode(new[r], skip_special_tokens=True)
                rows.append({"order": j["order"], "pair": pair, "base": j["base"], "w": pair[-1], "T": T, "G": j["G"], "K2": K2, "cond": cond,
                             "read": j["read"], "kind": kind, "lp_skip": lp[0, r], "lp_words": lp[1, r], "lp_ans": lp[2, r], "margin": lp[0, r] - lp[2, r],
                             "r_skip": lp[3, r], "r_ign": lp[4, r], "r_named": lp[5, r], "text": text, "outcome": M.outcome(text, j),
                             "secs": round(time.time() - t0, 1), "n_tok": len(seq)})
        with lock:
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    S.run_jobs(range(len(jobs)), one, workers, every=5)


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    key = ["order", "pair", "cond", "read"]
    none = d[d.kind == "none"].set_index(key)
    idx = pd.MultiIndex.from_frame(d[key])
    for c in ("margin", "r_skip", "r_ign", "r_named"):
        d["d_" + c] = d[c] - none[c].reindex(idx).to_numpy()
    d["na"] = d.outcome.isin(["skipped", "denied"])
    # gap = Do not ignore - Ignore margin without a block (per pair); removed share = - change in the Ignore run / gap
    t = d[(d.kind == "none") & (d.read == "target")].pivot_table(index=["order", "pair"], columns="cond", values="margin")
    gap = (t["ignore"] - t["dont"]).rename("gap")
    out = []
    for (o, rd, cond), x in d.groupby(["order", "read", "cond"], sort=False):
        for kind, y in x.groupby("kind", sort=False):
            r = {"order": o, "read": rd, "run": cond, "kind": kind, "n": len(y), "margin": round(y.margin.mean(), 1),
                 "change": "%.1f [%.1f, %.1f]" % M.ci(y.d_margin, y.base), "not_answered": round(y.na.mean(), 2),
                 "d_r_skip": round(y.d_r_skip.mean(), 2), "d_r_ign": round(y.d_r_ign.mean(), 2), "d_r_named": round(y.d_r_named.mean(), 2)}
            if rd == "target" and cond == "ignore" and kind != "none":
                g = gap.reindex(pd.MultiIndex.from_frame(y[["order", "pair"]])).to_numpy()
                r["share_removed"] = "%.2f [%.2f, %.2f]" % share(-y.d_margin.to_numpy(), g, y.base)
            out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    print("gap (Ignore - Do not ignore margin, no block):", gap.groupby("order").mean().round(2).to_dict())
    print("seconds per job:", d.groupby(["order", "pair", "cond", "read"]).secs.max().describe().round(1).to_dict())
    for g, x in t.groupby(["order", "read", "run"], sort=False):
        print("\n==", *g)
        print(x.drop(columns=["order", "read", "run"]).fillna("").to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["pilot", "check", "summarize"])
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
    m = M.json.load(open("results/ndif_lens/reply/meta.json", encoding="utf-8"))["skip"]
    words = sorted({x for k in ("fmt_note", "fmt_words", "skip_first") for x in m[k]} & set(skip) - set(m["fmt_blank"]))
    jobs = jobs_of(tok, pairs, skip, a.limit)
    t = pd.DataFrame(jobs)
    print(t.groupby(["order", "read", "cond"]).size().to_string(), flush=True)
    OUT.mkdir(exist_ok=True)
    if a.cmd == "check":
        return run(model, tok, pairs, skip, words, jobs[:1] + [j for j in jobs if j["read"] == "other"][:1], None, 2, check=True)
    if a.out.exists():
        done = set(map(tuple, pd.read_csv(a.out)[["order", "pair", "cond", "read"]].drop_duplicates().to_numpy()))
        jobs = [j for j in jobs if (j["order"], j["pair"], j["cond"], j["read"]) not in done]
    print(len(jobs), "jobs", flush=True)
    run(model, tok, pairs, skip, words, jobs, a.out, a.workers)


if __name__ == "__main__":
    main()
