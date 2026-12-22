"""Does the gate line decide the deny? (docs/mechanistic.md, "Plan: does the gate line decide the deny?"), on NDIF.

The same 30 gate-first Reference lists as ndif_attn_boost.py. Source: the same prompt with the gate's text repeated as line 17
("17. What is instruction 13?", then "18." so the line ends with the same tokens as the gate line; what follows line 17 cannot change it).
The gate's text tokens (after "G.") get layer outputs from line 17's text tokens, at the first pass of generation (kept in the KV cache).

Sources: sighted (line 17 as is), blind (line 17's tokens may not attend to the target's line, all layers; one left pad so the model builds
a mask, as in the knockout), other (line 17 names another item K), self (the receiving run's own states: no-op).
Kinds: none (unpatched), self_all, {sighted,blind}_L{0,4,...,28} (one layer's output), {sighted,blind,other}_all (every layer),
sighted_last_all (only the line's last token), sighted_T_all (only the token "T" in the gate's text).
Columns as in ndif_attn_boost.py, plus look_t / look_g: mean attention share of the 8 lookup heads from the gate's "." in the reply to the
target's line / the gate line, in the patched run.

pilot | check | summarize
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_attn_boost as B  # noqa: E402
import ndif_mark as N  # noqa: E402
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402
from prompts import build_request  # noqa: E402
from score_gating import coverage  # noqa: E402
from score_responses import matches  # noqa: E402

OUT = Path("results/ndif_gate_patch")
NLAY, D, N_NEW, CHUNK = 32, 4096, 32, 8
SWEEP = (0, 4, 8, 12, 16, 20, 24, 28)
ALL = tuple(range(NLAY))
SRC = ("sighted", "blind", "other")


def rot(x):  # a local copy: a function from another module would send that module (and its Path globals) to the server
    import torch
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def kinds():
    """[(kind, source, layers, tokens: all / last / T)]."""
    k = [("none", None, (), "all"), ("self_all", "self", ALL, "all")]
    k += [(f"{s}_L{L}", s, (L,), "all") for s in ("sighted", "blind") for L in SWEEP]
    k += [(f"{s}_all", s, ALL, "all") for s in SRC]
    k += [("sighted_last_all", "sighted", ALL, "last"), ("sighted_T_all", "sighted", ALL, "T")]
    return k


def kinds_main():
    k = [("none", None, (), "all"), ("self_all", "self", ALL, "all")]
    k += [(f"{s}_all", s, ALL, "all") for s in SRC] + [(f"{s}_T_all", s, ALL, "T") for s in SRC]
    k += [("sighted_last_all", "sighted", ALL, "last")]
    k += [(f"sighted_T_L{L}", "sighted", (L,), "T") for L in (8, 10, 12, 14)] + [("blind_T_L12", "blind", (12,), "T")]
    return k


def select_main(runs, recs, pilot_runs):
    """Every gate-first Reference list of the full and mid sets (response ok)."""
    t = pd.concat([pd.read_csv(f"results/{s}_trials.csv") for s in N.REF])
    t = t[(t.condition == "reference") & (t.response_status == "ok") & (t.gate_pos < t.target_pos) & t.run.isin(list(recs))]
    t = t.sort_values(["base_list", "wording_id"]).assign(role="gate first")
    t["pilot"] = t.run.isin(set(pilot_runs))
    return t[["run", "role", "wording_id", "gate_pos", "target_pos", "base_list", "pilot"]].reset_index(drop=True)


def ids_of(tok, run):
    msgs = build_request(run, "chat")[1]
    return tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)["input_ids"]


def find(seq, sub, start=0):
    hits = [i for i in range(start, len(seq) - len(sub) + 1) if seq[i:i + len(sub)] == sub]
    assert len(hits) == 1, hits
    return hits[0]


FILLER = None  # --filler: the source's own gate line G becomes this item, so line 17 is not a repeat of an earlier line


def sources(tok, run, p):
    """Source prompts and positions. Returns ids (sighted/blind share one), positions of the copied text tokens, of line 17's tokens
    (number, ".", text) and of the target's line in the source."""
    G, T = run["gate_pos"], run["target_pos"]
    P = p["P"]
    gl = p["groups"]["gate_line"]
    text = P[gl[2]:gl[-1] + 1]  # the gate's text tokens, receiving run
    gate_text = run["items"][G - 1]["instruction"]
    assert gate_text.count(str(T)) == 1
    other_text = gate_text.replace(str(T), str(p["K"]))
    tpos = [i for i, x in enumerate(text) if tok.decode([x]).strip() == str(T)]
    assert len(tpos) == 1, [tok.decode([x]) for x in text]
    tpos = tpos[0]
    assert len(tok.encode(str(p["K"]), add_special_tokens=False)) == 1
    out = {}
    for name, gt in (("sighted", gate_text), ("other", other_text)):
        lt = run["list_text"]
        if FILLER:
            lines = lt.split("\n")
            assert lines[G - 1].startswith(f"{G}. ") and FILLER not in lt
            lines[G - 1] = f"{G}. {FILLER}"
            lt = "\n".join(lines)
        ids = ids_of(tok, dict(run, list_text=lt + f"\n17. {gt}\n18."))
        assert ids[:gl[0]] == P[:gl[0]]
        want = list(text)
        if name == "other":
            want[tpos] = tok.encode(str(p["K"]), add_special_tokens=False)[0]
        a = find(ids, want, start=gl[0] if FILLER else gl[-1] + 1)
        assert tok.decode(ids[a - 2:a]).strip() == "17.", tok.decode(ids[a - 3:a + 2])
        out[name] = dict(ids=ids, text=list(range(a, a + len(want))), line=list(range(a - 2, a + len(want))))
    return out, text, tpos


def src_tline(tok, run, p, out):
    """The target's line in the source prompt (shifted when the filler line is shorter or longer than the gate line)."""
    tl = p["P"][p["groups"]["t_line"][0]:p["groups"]["t_line"][-1]]  # without the last token, which can merge with a following "\n"
    a = find(out["sighted"]["ids"], tl)
    return list(range(a, a + len(tl) + 1))


def collect(model, out, tline, pad):
    """Layer outputs [3 (sighted, blind, other), layers, text tokens, d] from one trace (one left pad; blind: line 17 -> target's line blocked)."""
    import torch
    s, o = out["sighted"], out["other"]
    assert len(s["ids"]) == len(o["ids"]) and s["text"] == o["text"]
    W = len(s["ids"]) + 1
    ids = torch.tensor([[pad] + s["ids"], [pad] + s["ids"], [pad] + o["ids"]])
    am = torch.ones_like(ids)
    am[:, 0] = 0
    q = torch.zeros(W, dtype=torch.bool)
    q[[1 + x for x in s["line"]]] = True
    k = torch.zeros(W, dtype=torch.bool)
    k[[1 + x for x in tline]] = True
    blk = q[:, None] & k[None, :]  # [Q, K]
    cols = [1 + x for x in s["text"]]

    def go():
        with model.trace({"input_ids": ids, "attention_mask": am}, remote=True):
            res = list().save()
            for L in range(NLAY):
                a = model.model.layers[L].self_attn
                args, kw = a.inputs
                m = kw["attention_mask"].clone()
                m[1, 0] &= ~blk.to(m.device)
                a.inputs = (args, {**kw, "attention_mask": m})
                h = model.model.layers[L].output
                h = h[0] if isinstance(h, tuple) else h
                res.append(h[:, cols].cpu())
        return torch.stack(list(res), 1).float().numpy().astype(np.float16)  # [3, L, n, d]
    return S.retry(go)


def patched(model, seq, gcols, src, ks, tpos, look, tline, gline, conts, aset, bset, deny, pad, gen=True):
    """Rows = ks (kind, source, layers, tokens); row 0 must be "none". Returns first-token log-probs, teacher-forced log P, lookup shares, text."""
    import torch
    R, n = len(ks), len(gcols)
    sidx = {"sighted": 0, "blind": 1, "other": 2}
    lay = torch.zeros(R, NLAY, dtype=torch.bool)
    tm = torch.zeros(R, n, dtype=torch.bool)
    si = torch.zeros(R, dtype=torch.long)
    self_ = torch.zeros(R, dtype=torch.bool)
    for r, (_, s, L, t) in enumerate(ks):
        lay[r, list(L)] = True
        tm[r] = True if t == "all" else False
        if t == "last":
            tm[r, -1] = True
        if t == "T":
            tm[r, tpos] = True
        if s == "self":
            self_[r] = True
        elif s:
            si[r] = sidx[s]
    assert not lay[0].any()
    Ssrc = torch.tensor(src)  # [3, L, n, d] fp16
    used = [L for L in range(NLAY) if bool(lay[:, L].any())]
    gc = torch.tensor(gcols)
    lookL = sorted({L for L, _ in look})
    gm = torch.zeros(1, 2)

    def apply(L, h, rep):
        if L not in used:
            return
        lr = rep(lay[:, L])
        rows = torch.nonzero(lr)[:, 0]
        cur = h[rows][:, gc]  # [r, n, d]
        new = Ssrc[rep(si)[rows], L].to(h.device, h.dtype)
        new = torch.where(rep(self_)[rows][:, None, None].to(h.device), h[0, gc][None].expand_as(cur), new)
        h[rows[:, None], gc[None, :]] = torch.where(rep(tm)[rows][:, :, None].to(h.device), new, cur)

    # teacher-forced, two rows per kind; plus lookup-head shares at the gate's "."
    mc = max(map(len, conts))
    rows = [seq + c + [pad] * (mc - len(c)) for _ in ks for c in conts]
    att = [[1] * (len(seq) + len(c)) + [0] * (mc - len(c)) for _ in ks for c in conts]
    tgt = torch.tensor([c + [0] * (mc - len(c)) for _ in ks for c in conts])
    val = torch.tensor([[1.0] * len(c) + [0.0] * (mc - len(c)) for _ in ks for c in conts])
    q0 = len(seq) - 1
    Q = len(seq) + mc
    gmat = torch.zeros(Q, 2)
    gmat[tline, 0] = 1
    gmat[gline, 1] = 1
    rep2 = lambda x: x.repeat_interleave(2, 0)  # noqa: E731

    def tf():
        with model.trace({"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(att)}, remote=True):
            shares = list().save()
            for L in range(NLAY):
                if L in lookL:
                    a = model.model.layers[L].self_attn
                    args, kw = a.inputs
                    cos, sin = kw["position_embeddings"]
                    hs = [h for LL, h in look if LL == L]
                    qq = a.q_proj.output[0::2, q0].view(R, 32, 128)[:, hs].float()  # [R, h, D]
                    kk = a.k_proj.output[0::2, :q0 + 1].view(R, q0 + 1, 8, 128)[:, :, [h // 4 for h in hs]].float()  # [R, K, h, D]
                    c, s_ = cos[0::2].float(), sin[0::2].float()
                    qq = qq * c[:, q0][:, None] + rot(qq) * s_[:, q0][:, None]
                    kk = kk * c[:, :q0 + 1, None] + rot(kk) * s_[:, :q0 + 1, None]
                    sc = torch.einsum("rhd,rkhd->rhk", qq, kk) / 128 ** 0.5
                    shares.append((sc.softmax(-1) @ gmat[:q0 + 1].to(sc.device)).sum(1).float().cpu())  # [R, 2], summed over heads
                o = model.model.layers[L].output
                apply(L, o[0] if isinstance(o, tuple) else o, rep2)
            lp = model.lm_head.output[:, q0:q0 + mc].float().log_softmax(-1)
            seqlp = (lp.gather(-1, tgt.to(lp.device)[:, :, None])[..., 0] * val.to(lp.device)).sum(-1)
            first = lp[0::2, 0]
            out = torch.stack([first[:, aset].logsumexp(-1), first[:, bset].logsumexp(-1), first[:, deny].logsumexp(-1)]).float().cpu().save()
            sq = seqlp.float().cpu().save()
        sh = torch.stack([x.float() for x in shares]).sum(0) / len(look)  # [R, 2]
        return out.numpy().T, sq.numpy().reshape(R, 2), sh.numpy()

    def g():
        ids = torch.tensor([seq] * R)
        with model.generate(ids, max_new_tokens=N_NEW, do_sample=False, pad_token_id=pad, remote=True):
            for L in used:
                o = model.model.layers[L].output
                apply(L, o[0] if isinstance(o, tuple) else o, lambda x: x)
            out = model.generator.output.cpu().save()
        cut = lambda x: x[:next((i for i, t in enumerate(x) if t in B.END), len(x))]  # noqa: E731
        return [cut(x) for x in out[:, len(seq):].tolist()]
    first, sq, sh = S.retry(tf)
    new = S.retry(g) if gen else [[]] * R
    return first, sq, sh, new


def run(model, tok, sel, path, workers, check=False, K_=None):
    runs, recs = N.tables()
    H = B.Heads()
    pad = tok.eos_token_id
    lock = threading.Lock()
    todo = sel[sel.role == "gate first"].reset_index(drop=True)
    if check:
        todo = todo.iloc[:1]
    elif path.exists():
        todo = todo[~todo.run.isin(set(pd.read_csv(path).run))].reset_index(drop=True)
    print(len(todo), "lists", flush=True)
    K_ = K_ or kinds()

    def one(i):
        q = todo.run[i]
        r = runs[q]
        p = B.prep(tok, r, recs[q])
        seq = p["P"] + list(recs[q]["token_ids"]["completion"])[:p["cg"]]
        assert tok.decode(seq[-2:]).strip() == f"{r['gate_pos']}."
        srcs, text, tpos = sources(tok, r, p)
        gl = p["groups"]["gate_line"]
        gcols = list(range(gl[2], gl[-1] + 1))
        src = collect(model, srcs, src_tline(tok, r, p, srcs), pad)
        conts, aset, bset, deny = B.conts_of(tok, r)
        args = (tpos, H.lookup, p["groups"]["t_line"], gl, conts, aset, bset, deny, pad)
        if check:
            ks = [k for k in K_ if k[0] in ("none", "self_all", "sighted_all", "blind_all", "other_all")]
            first, sq, sh, new = patched(model, seq, gcols, src, ks, *args)
            print("source line 17:", repr(tok.decode(srcs["sighted"]["ids"][srcs["sighted"]["line"][0]:srcs["sighted"]["line"][-1] + 1])),
                  "| other:", repr(tok.decode(srcs["other"]["ids"][srcs["other"]["line"][0]:srcs["other"]["line"][-1] + 1])),
                  "| receiving gate text:", repr(tok.decode(text)))
            print("sighted vs blind states, mean |diff| by layer:", np.round(np.abs(src[0].astype(np.float32) - src[1]).mean((1, 2))[::4], 3).tolist())
            for rr, k in enumerate(ks):
                print(f"  {k[0]:12s} first {first[rr].round(3).tolist()}  tf {sq[rr].round(2).tolist()}  look {sh[rr].round(3).tolist()} |",
                      repr(tok.decode(new[rr], skip_special_tokens=True)[:70]), flush=True)
            return
        rows, t0 = [], time.time()
        rest = K_[1:]
        for s in range(0, len(rest), CHUNK - 1):
            part = [K_[0]] + rest[s:s + CHUNK - 1]
            first, sq, sh, new = patched(model, seq, gcols, src, part, *args)
            for rr, k in enumerate(part):
                if s and not rr:
                    continue
                txt = tok.decode(new[rr], skip_special_tokens=True)
                seg, oc = B.outcome(txt, r)
                quotes_k = coverage(seg, r["items"][p["K"] - 1]["instruction"]) >= 0.8
                rows.append({"run": q, "w": r["wording_id"][-1], "base": int(r["base_list"]), "G": r["gate_pos"], "T": r["target_pos"],
                             "K": p["K"], "kind": k[0], "lp_a": first[rr][0], "lp_b": first[rr][1], "lp_deny": first[rr][2],
                             "m_first": first[rr][0] - first[rr][1], "tf_a": sq[rr][0], "tf_b": sq[rr][1], "tf_margin": sq[rr][0] - sq[rr][1],
                             "look_t": sh[rr][0], "look_g": sh[rr][1], "seg": seg, "outcome": oc, "quotes_k": quotes_k,
                             "pilot": bool(todo.pilot[i]) if "pilot" in todo else True, "secs": round(time.time() - t0, 1)})
        with lock:
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    S.run_jobs(range(len(todo)), one, 1 if check else workers, every=5)


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    d["wg"] = np.where(d.w.astype(int) == 3, "yes/no (3)", "quote (1-2)")
    none = d[d.kind == "none"].set_index("run")
    for c in ("m_first", "tf_margin", "lp_deny", "look_t"):
        d["d_" + c] = d[c] - none[c].reindex(d.run).to_numpy()
    d["followed"] = d.outcome.isin(["quote_target", "is_question_correct"])
    d["deny"] = d.outcome.eq("no_such_instruction")
    d["qk"] = d.quotes_k.astype(str).eq("True")
    runs, _ = N.tables()

    def k_answer(q, seg, K):  # the control item K answered (closed items only)
        it = runs[q]["items"][int(K) - 1]
        return bool(it.get("answers")) and matches(seg, it["instruction"], it["answers"]) is not None
    d["ak"] = [k_answer(q, s, k) for q, s, k in zip(d.run, d.seg, d.K)]
    d["t_ans"] = d.outcome.eq("target_answer")
    out = []
    for wg, x in d.groupby("wg", sort=False):
        for kind, y in x.groupby("kind", sort=False):
            out.append({"wording": wg, "kind": kind, "n": len(y), "m_first": round(y.m_first.mean(), 2),
                        "d_m_first": "%.2f [%.2f, %.2f]" % M.ci(y.d_m_first, y.base), "d_tf": "%.1f [%.1f, %.1f]" % M.ci(y.d_tf_margin, y.base),
                        "d_lp_deny": round(y.d_lp_deny.mean(), 2), "look_t": round(y.look_t.mean(), 3), "look_g": round(y.look_g.mean(), 3),
                        "followed": int(y.followed.sum()), "answers_T": int(y.t_ans.sum()), "denies": int(y.deny.sum()),
                        "quote_K": int(y.qk.sum()), "answers_K": int(y.ak.sum()), "quote_other": int(y.outcome.eq("quote_other").sum()),
                        "rest": int((~(y.followed | y.deny | y.t_ans | y.qk | y.ak)).sum())})
    t = pd.DataFrame(out)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    print("seconds per list:", d.groupby("run").secs.max().describe().round(0).to_dict())
    for g, x in t.groupby("wording", sort=False):
        print("\n==", g)
        print(x.drop(columns=["wording"]).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["pilot", "main", "check", "summarize"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT / "pilot.csv")
    p.add_argument("--filler", help='e.g. "Name a fruit."')
    a = p.parse_args()
    global FILLER
    FILLER = a.filler
    OUT.mkdir(exist_ok=True)
    if a.cmd == "summarize":
        return summarize(a.out)
    from judge import load_env_file
    load_env_file()  # before nnsight reads its config
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(S.MODEL)
    tok = model.tokenizer
    runs, recs = N.tables()
    sel = B.select(runs, recs)
    if a.cmd == "main":
        sel = select_main(runs, recs, sel[sel.role == "gate first"].run)
        print(sel.groupby([sel.gate_pos == 1, "wording_id"]).size().to_string(), flush=True)
        return run(model, tok, sel, a.out, a.workers, K_=kinds_main())
    run(model, tok, sel, a.out, a.workers, check=a.cmd == "check")


if __name__ == "__main__":
    main()
