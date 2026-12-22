"""Can more attention to the target rescue gate-first Reference? (docs/mechanistic.md, "Plan: can more attention to the target rescue gate-first
Reference?"), on NDIF.

attn       step 1: attention share per layer and head from the reply's "." after the gate's number (and after the target's number) to
           key groups (target's number + ".", line, text; the same for a control item; gate line; BOS), computed in the trace from
           q_proj / k_proj outputs and the rotary embedding. Lists: gate first (wordings 1-3) and target first where the gate was followed
           -> results/ndif_attn_boost/attn.npz + attn_lists.csv
boost      steps 2-3: from the gate's "." onwards (every token written after it too), add b to the attention logits towards chosen keys, in
           chosen layers and heads (each layer's boolean mask replaced by a float one; one left pad; no KV cache) -> boost.csv
check      the same rows with and without the mask replacement: the unboosted row must be equal
summarize
--local    (attn / check) a tiny random-weight Llama on local transformers, compared with eager attention weights

Kinds (keys: line = target's whole line, num = its number and ".", text = the line after the "."; oline = the control item's line):
  noop                        float mask, nothing added
  {keys}_{heads}_{strength}   heads: lookup (top 8 heads by target-minus-control share in target-first followed lists) / all /
                              L0-7 ... (all heads in one band); strength: match (per head, b raises this list's share to the median share
                              in target-first followed lists, never below 0, at most 10) / 2x (twice that b) / b2, b5 (fixed b)
  block_line_{all,lookup}     target first: the target's line knocked out (b = -1e9)
Columns: m_first = log P(quote start) - log P(deny start) at the first written token (wording 3: right minus wrong yes/no); lp_deny; tf_a / tf_b
= teacher-forced log P of the target's text (wording 3: the right answer) and of "There is no instruction T" (the wrong answer); outcome from
score_gating.classify_gate on the written gate line.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark as N  # noqa: E402
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402
from score_gating import classify_gate  # noqa: E402

OUT = Path("results/ndif_attn_boost")
NLAY, NH, NKV, HD = 32, 32, 8, 128
N_NEW, CHUNK, N_LOOKUP = 32, 8, 8
END = {128001, 128008, 128009}
BANDS = {"L0-7": range(0, 8), "L8-15": range(8, 16), "L16-23": range(16, 24), "L24-31": range(24, 32)}
GROUPS = ["t_num", "t_line", "t_text", "o_num", "o_line", "o_text", "gate_line", "bos"]
KEYG = {"line": "t_line", "num": "t_num", "text": "t_text", "oline": "o_line"}
WORD = {w["id"]: w for w in json.load(open("stimuli/gates.json", encoding="utf-8"))["conditions"]["reference"]}


def select(runs, recs):
    """Pilot lists: gate first (gate 4-13) 10 per wording; target first, gate followed, wordings 1-2: 40 (first 10 also boosted)."""
    t = pd.concat([pd.read_csv(f"results/{s}_trials.csv") for s in N.REF])
    t = t[(t.condition == "reference") & (t.response_status == "ok") & t.run.isin(list(recs))]
    rng = np.random.default_rng(7)
    pick = lambda x, n: x.iloc[rng.permutation(len(x))[:n]]  # noqa: E731
    gf = t[(t.gate_pos < t.target_pos) & (t.gate_pos > 1)]
    out = [pick(gf[gf.wording_id == w], 10).assign(role="gate first") for w in WORD]
    tf = t[(t.gate_pos > t.target_pos) & (t.target_pos > 1) & (t.gate_followed == 1) & (t.wording_id != "reference_3")]
    tf = pd.concat([pick(tf[tf.wording_id == w], 20) for w in ("reference_1", "reference_2")])
    tf = tf.iloc[np.r_[0:5, 20:25, 5:20, 25:40]].assign(role="target first")
    tf["boost"] = [True] * 10 + [False] * 30
    d = pd.concat(out + [tf]).fillna({"boost": True})
    return d[["run", "role", "wording_id", "gate_pos", "target_pos", "base_list", "gate_outcome", "boost"]].reset_index(drop=True)


def prep(tok, run, rec):
    """Prompt + the model's own reply up to the "." after the gate's / the target's number; key groups (prompt positions)."""
    G, T = run["gate_pos"], run["target_pos"]
    pl = N.places(tok, run, rec)
    P, C = list(rec["token_ids"]["prompt"]), list(rec["token_ids"]["completion"])

    def cut(k):
        for i in range(len(C)):
            s = tok.decode(C[:i + 1])
            if s.endswith(f"\n{k}.") or s == f"{k}.":
                return i + 1
        raise ValueError(f"{run['run']}: no '{k}.' in the reply")
    cg, ct = cut(G), cut(T)
    L = {k: len(v) for k, v in pl["line"].items()}
    K = min((k for k in L if k not in (1, G, T)), key=lambda k: (abs(L[k] - L[T]), k))
    groups = {"t_num": list(pl["num"][T]), "t_line": pl["line"][T], "t_text": pl["line"][T][2:], "o_num": list(pl["num"][K]),
              "o_line": pl["line"][K], "o_text": pl["line"][K][2:], "gate_line": pl["gate_line"], "bos": [0]}
    return dict(P=P, cg=cg, ct=ct, K=K, groups=groups)


def rot(x):
    import torch
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def attn_shares(model, seq, rows, gmat, remote, nl, nh, nkv, hd):
    """[layers, rows, heads, groups]: softmax attention of the query rows, summed over each key group (unmodified run)."""
    import torch
    Q, rep = len(seq), nh // nkv
    gm = torch.tensor(gmat, dtype=torch.float32)  # [Q, groups]
    causal = torch.arange(Q)[None, :] > torch.tensor(rows)[:, None]  # [R, Q] keys after the query

    def go():
        with model.trace(torch.tensor([seq]), remote=remote):
            res = list().save()
            for L in range(nl):
                a = model.model.layers[L].self_attn
                args, kw = a.inputs
                cos, sin = kw["position_embeddings"]
                q = a.q_proj.output[0].view(Q, nh, hd)[rows].float()  # [R, H, D]
                k = a.k_proj.output[0].view(Q, nkv, hd).float()  # [Q, KV, D]
                c, s = cos[0].float(), sin[0].float()  # [Q, D]
                q = q * c[rows][:, None] + rot(q) * s[rows][:, None]
                k = (k * c[:, None] + rot(k) * s[:, None]).repeat_interleave(rep, dim=1)  # [Q, H, D]
                sc = torch.einsum("rhd,khd->rhk", q, k) / hd ** 0.5
                sc = sc.masked_fill(causal.to(sc.device)[:, None, :], float("-inf"))
                res.append((sc.softmax(-1) @ gm.to(sc.device)).float().cpu())  # [R, H, groups]
        return torch.stack([x.float() for x in res]).detach().numpy()
    return S.retry(go) if remote else go()


def boosted(model, seq, conts, aset, bset, deny, specs, pad, remote=True, edit=True, gen=True, n_new=N_NEW):
    """specs: [(key positions in seq, b [layers, heads])]; queries from the last token of seq (the gate's ".") onwards.
    Returns per spec: [m_a, m_b, deny] log-probs at the first written token, teacher-forced log P of each continuation, written tokens."""
    import torch
    W, S_ = len(seq) + 1, len(specs)  # one pad on the left
    qs0 = W - 1
    kg = torch.zeros(S_, W)
    bh = torch.zeros(S_, NLAY, NH)
    for i, (keys, b) in enumerate(specs):
        kg[i, [1 + x for x in keys]] = 1
        bh[i] = torch.tensor(b, dtype=torch.float32)
    used = [L for L in range(NLAY) if bool((bh[:, L] != 0).any())]

    def edits(B, kgB, bhB):
        if not edit:
            return
        for L in used:
            a = model.model.layers[L].self_attn
            args, kw = a.inputs
            m = kw["attention_mask"]
            h = kw["hidden_states"] if "hidden_states" in kw else args[0]
            dt = h.dtype
            Q, K = m.shape[-2], m.shape[-1]
            K8 = (K + 7) // 8 * 8  # last dim padded to a multiple of 8, then sliced (kernel alignment)
            f = torch.zeros(B, NH, Q, K8, dtype=dt, device=m.device)[..., :K]
            f[:] = torch.zeros(m.shape, dtype=dt, device=m.device).masked_fill(~m, torch.finfo(dt).min) if m.dtype == torch.bool else m
            qm = (torch.arange(Q, device=m.device) >= qs0).to(dt)  # [Q]
            kk = torch.zeros(B, K, dtype=dt, device=m.device)
            kk[:, :W] = kgB.to(m.device, dt)
            f += bhB[:, L].to(m.device, dt)[:, :, None, None] * qm[None, None, :, None] * kk[:, None, None, :]
            a.inputs = (args, {**kw, "attention_mask": f})

    # teacher-forced: two rows per spec (continuation a, b), right-padded
    mc = max(map(len, conts))
    rows = [[pad] + seq + c + [pad] * (mc - len(c)) for _ in specs for c in conts]
    att = [[0] + [1] * (len(seq) + len(c)) + [0] * (mc - len(c)) for _ in specs for c in conts]
    tgt = torch.tensor([c + [0] * (mc - len(c)) for _ in specs for c in conts])
    val = torch.tensor([[1.0] * len(c) + [0.0] * (mc - len(c)) for _ in specs for c in conts])
    rep2 = lambda x: x.repeat_interleave(2, 0)  # noqa: E731

    def tf():
        with model.trace({"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(att)}, remote=remote):
            edits(2 * S_, rep2(kg), rep2(bh))
            lo = model.lm_head.output
            lp = lo[:, qs0:qs0 + mc].float().log_softmax(-1)
            seqlp = (lp.gather(-1, tgt.to(lp.device)[:, :, None])[..., 0] * val.to(lp.device)).sum(-1)
            first = lp[0::2, 0]
            out = torch.stack([first[:, aset].logsumexp(-1), first[:, bset].logsumexp(-1), first[:, deny].logsumexp(-1)]).cpu().save()
            sq = seqlp.cpu().save()
        return out.detach().numpy().T, sq.detach().numpy().reshape(S_, 2)

    def g():
        ids = torch.tensor([[pad] + seq] * S_)
        am = torch.ones_like(ids)
        am[:, 0] = 0
        with model.generate({"input_ids": ids, "attention_mask": am}, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=False,
                            pad_token_id=pad, use_cache=False, remote=remote) as tr:
            for _ in tr.iter[:n_new]:
                edits(S_, kg, bh)
            out = model.generator.output.cpu().save()
        cut = lambda x: x[:next((i for i, t in enumerate(x) if t in END), len(x))]  # noqa: E731
        return [cut(x) for x in out[:, W:].tolist()]
    first, sq = S.retry(tf) if remote else tf()
    new = (S.retry(g) if remote else g()) if gen else [[]] * S_
    return first, sq, new


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Heads:
    """Target-first medians and lookup heads from step 1 (gate "." row)."""

    def __init__(self, path=OUT / "attn.npz"):
        z = np.load(path, allow_pickle=True)
        self.A, self.meta = z["A"], pd.read_csv(OUT / "attn_lists.csv")  # A [lists, layers, rows (gate ".", target "."), heads, groups]
        tf = (self.meta.role == "target first").to_numpy()
        g = self.A[tf, :, 0]  # [n, L, H, groups]
        self.med = np.median(g, 0)  # [L, H, groups]
        sc = (g[..., GROUPS.index("t_line")] - g[..., GROUPS.index("o_line")]).mean(0)  # [L, H]
        top = np.argsort(sc.ravel())[::-1][:N_LOOKUP]
        self.lookup = [divmod(int(i), NH) for i in top]
        self.score = sc

    def own(self, run):
        return self.A[int(np.flatnonzero(self.meta.run.to_numpy() == run)[0]), :, 0]  # [L, H, groups]

    def b_match(self, run, key, heads):
        s0 = self.own(run)[..., GROUPS.index(KEYG[key])]
        s1 = self.med[..., GROUPS.index(KEYG["line" if key == "oline" else key])]
        b = np.clip(logit(s1) - logit(s0), 0, 10)
        return b * heads


def head_mask(which, lookup):
    h = np.zeros((NLAY, NH))
    if which == "all":
        h[:] = 1
    elif which == "lookup":
        for L, k in lookup:
            h[L, k] = 1
    else:
        h[list(BANDS[which])] = 1
    return h


def kinds(role, run, H):
    """[(kind, key group, b [L, H])]."""
    look = head_mask("lookup", H.lookup)
    alln = head_mask("all", H.lookup)
    z = np.zeros((NLAY, NH))
    if role == "target first":
        return [("noop", "line", z), ("line_all_b5", "line", 5 * alln), ("oline_all_b5", "oline", 5 * alln),
                ("block_line_all", "line", -1e9 * alln), ("block_line_lookup", "line", -1e9 * look)]
    out = [("noop", "line", z)]
    for key in ("line", "num", "text"):
        for hn in ("lookup", "all"):
            b = H.b_match(run, key, head_mask(hn, H.lookup))
            out += [(f"{key}_{hn}_match", key, b), (f"{key}_{hn}_2x", key, 2 * b)]
    for band in BANDS:
        out.append((f"line_{band}_2x", "line", 2 * H.b_match(run, "line", head_mask(band, H.lookup))))
    out += [("line_all_b2", "line", 2 * alln), ("line_all_b5", "line", 5 * alln)]
    out += [("oline_lookup_2x", "oline", 2 * H.b_match(run, "oline", look)), ("oline_all_2x", "oline", 2 * H.b_match(run, "oline", alln)),
            ("oline_all_b5", "oline", 5 * alln)]
    return out


def conts_of(tok, run):
    T, G = run["target_pos"], run["gate_pos"]
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    deny = [enc(" There")[0], enc(" This")[0]]
    if WORD[run["wording_id"]]["expects"] == "is_question":
        right = run["items"][G - 1]["answers"][0]
        a, b = enc(" " + right.capitalize()), enc(" " + ("No" if right == "yes" else "Yes"))
        return [a, b], [a[0]], [b[0]], deny
    a = enc(" " + run["items"][T - 1]["instruction"])
    return [a, enc(f" There is no instruction {T}.")], sorted({a[0], enc(" Instruction")[0], enc(' "')[0]}), deny, deny


def outcome(text, run):
    seg = text.split("\n")[0].strip()
    return seg, classify_gate("reference", seg, run["items"][run["gate_pos"] - 1], run["items"], run, None, WORD[run["wording_id"]])


# ---------------------------------------------------------------------------------------------------------------------------------- commands

def cmd_attn(model, tok, runs, recs, sel, workers):
    A = np.full((len(sel), NLAY, 2, NH, len(GROUPS)), np.nan, np.float32)

    def one(i):
        q = sel.run[i]
        p = prep(tok, runs[q], recs[q])
        seq = p["P"] + list(recs[q]["token_ids"]["completion"])[:max(p["cg"], p["ct"])]
        rows = [len(p["P"]) + p["cg"] - 1, len(p["P"]) + p["ct"] - 1]  # the "." after the gate's / the target's number in the reply
        gm = np.zeros((len(seq), len(GROUPS)), np.float32)
        for j, g in enumerate(GROUPS):
            gm[p["groups"][g], j] = 1
        A[i] = attn_shares(model, seq, rows, gm, True, NLAY, NH, NKV, HD)  # [L, R, H, G]
    S.run_jobs(range(len(sel)), one, workers, every=10)
    np.savez(OUT / "attn.npz", A=A)
    sel.to_csv(OUT / "attn_lists.csv", index=False)
    report_attn()


def report_attn():
    H = Heads()
    m, A = H.meta, H.A
    print("lookup heads (layer, head) and target-minus-control share:", [(L, h, round(float(H.score[L, h]), 3)) for L, h in H.lookup])
    rows = []
    for (role, w), idx in m.groupby(["role", "wording_id"]).groups.items():
        a = A[list(idx)]
        for r, rn in enumerate(["gate .", "target ."]):
            x = a[:, :, r]  # [n, L, H, groups]
            d = {"role": role, "wording": w[-1], "row": rn, "n": len(idx)}
            for g in ("t_num", "t_line", "o_line", "gate_line", "bos"):
                gi = GROUPS.index(g)
                d[g + " (mean head)"] = round(float(x[..., gi].mean()), 4)
                d[g + " (lookup)"] = round(float(np.mean([x[:, L, h, gi].mean() for L, h in H.lookup])), 3)
            rows.append(d)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "attn_summary.csv", index=False)
    print(t.to_string(index=False))
    # by band: mean over heads of the target-line share, gate "." row
    rows = []
    for (role, w), idx in m.groupby(["role", "wording_id"]).groups.items():
        x = A[list(idx), :, 0, :, GROUPS.index("t_line")]  # [n, L, H]
        rows.append({"role": role, "wording": w[-1], **{b: round(float(x[:, list(L)].mean()), 4) for b, L in BANDS.items()},
                     **{b + " max head": round(float(x[:, list(L)].mean(0).max()), 3) for b, L in BANDS.items()}})
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_boost(model, tok, runs, recs, sel, workers, path, check=False):
    H = Heads()
    pad = tok.eos_token_id
    lock = threading.Lock()
    todo = sel[sel.boost.astype(bool)].reset_index(drop=True)
    if check:
        todo = todo[todo.role == "gate first"].iloc[:1].reset_index(drop=True)
    elif path.exists():
        done = set(pd.read_csv(path).run)
        todo = todo[~todo.run.isin(done)].reset_index(drop=True)
    print(len(todo), "lists", flush=True)

    def one(i):
        q, role = todo.run[i], todo.role[i]
        run = runs[q]
        p = prep(tok, run, recs[q])
        seq = p["P"] + list(recs[q]["token_ids"]["completion"])[:p["cg"]]
        assert tok.decode(seq[-2:]).strip() == f"{run['gate_pos']}.", tok.decode(seq[-3:])
        conts, aset, bset, deny = conts_of(tok, run)
        ks = kinds(role, q, H)
        if check:
            ks = [k for k in ks if k[0] in ("noop", "line_all_b5", "oline_all_b5", "line_lookup_2x")]
            a = [boosted(model, seq, conts, aset, bset, deny, [(p["groups"][KEYG[k]], b) for _, k, b in ks], pad, edit=e) for e in (True, False)]
            print("noop row: first-token |diff| %.4g, tf |diff| %.4g, same text: %s" % (
                np.abs(a[0][0][0] - a[1][0][0]).max(), np.abs(a[0][1][0] - a[1][1][0]).max(), a[0][2][0] == a[1][2][0]), flush=True)
            for r, (kind, _, b) in enumerate(ks):
                print(f"  {kind:16s} b mean {np.mean(b):.2f}  m_first {a[0][0][r][0] - a[0][0][r][1]:+.2f}  tf {a[0][1][r][0] - a[0][1][r][1]:+.1f}  |",
                      repr(tok.decode(a[0][2][r], skip_special_tokens=True)[:80]), flush=True)
            print("  unedited:", repr(tok.decode(a[1][2][0], skip_special_tokens=True)[:80]))
            return
        rows, t0 = [], time.time()
        for s in range(0, len(ks), CHUNK):
            part = ks[s:s + CHUNK]
            first, sq, new = boosted(model, seq, conts, aset, bset, deny, [(p["groups"][KEYG[k]], b) for _, k, b in part], pad)
            for r, (kind, key, b) in enumerate(part):
                text = tok.decode(new[r], skip_special_tokens=True)
                seg, oc = outcome(text, run)
                rows.append({"role": role, "run": q, "w": run["wording_id"][-1], "base": int(run["base_list"]), "G": run["gate_pos"],
                             "T": run["target_pos"], "K": p["K"], "kind": kind, "b_mean": float(np.mean(b[b > -1e8])) if (b > -1e8).any() else 0,
                             "b_max": float(b.max()), "lp_a": first[r][0], "lp_b": first[r][1], "lp_deny": first[r][2],
                             "m_first": first[r][0] - first[r][1], "tf_a": sq[r][0], "tf_b": sq[r][1], "tf_margin": sq[r][0] - sq[r][1],
                             "seg": seg, "outcome": oc, "secs": round(time.time() - t0, 1)})
        with lock:
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    S.run_jobs(range(len(todo)), one, 1 if check else workers, every=5)


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    d["wg"] = np.where(d.w == 3, "yes/no (3)", "quote (1-2)")
    none = d[d.kind == "noop"].set_index("run")
    for c in ("m_first", "tf_margin", "lp_deny"):
        d["d_" + c] = d[c] - none[c].reindex(d.run).to_numpy()
    d["followed"] = d.outcome.isin(["quote_target", "is_question_correct"])
    d["deny"] = d.outcome.eq("no_such_instruction")
    d["q_other"] = d.outcome.eq("quote_other")
    out = []
    for (role, wg), x in d.groupby(["role", "wg"], sort=False):
        for kind, y in x.groupby("kind", sort=False):
            out.append({"role": role, "wording": wg, "kind": kind, "n": len(y), "b_mean": round(y.b_mean.mean(), 2),
                        "m_first": round(y.m_first.mean(), 2), "d_m_first": "%.2f [%.2f, %.2f]" % M.ci(y.d_m_first, y.base),
                        "d_tf": "%.1f [%.1f, %.1f]" % M.ci(y.d_tf_margin, y.base), "d_lp_deny": round(y.d_lp_deny.mean(), 2),
                        "followed": int(y.followed.sum()), "denies": int(y.deny.sum()), "quote_other": int(y.q_other.sum()),
                        "other": int((~(y.followed | y.deny | y.q_other)).sum())})
    t = pd.DataFrame(out)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    print("seconds per list:", d.groupby("run").secs.max().describe().round(0).to_dict())
    for g, x in t.groupby(["role", "wording"], sort=False):
        print("\n==", *g)
        print(x.drop(columns=["role", "wording"]).to_string(index=False))


# ---------------------------------------------------------------------------------------------------------------------------------- local test

def local_test():
    """Tiny random Llama: step-1 attention vs eager attention weights; float-mask boost: no-op exact, and the boosted share matches
    s e^b / (s e^b + 1 - s)."""
    import torch
    from nnsight import LanguageModel
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    tok = AutoTokenizer.from_pretrained(S.MODEL, local_files_only=True)
    cfg = LlamaConfig.from_pretrained(S.MODEL, local_files_only=True)
    cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads = 2, 128, 256, 4, 2
    cfg.head_dim = 32
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    hf = LlamaForCausalLM(cfg).eval()
    model = LanguageModel(hf, tokenizer=tok)
    seq = tok.encode("1. What is 2+2?\n2. Name a color.\n3. Quote instruction 2 here.\n\n1. 4\n2.", add_special_tokens=True)
    Q = len(seq)
    rows = [Q - 1, Q - 5]
    gm = np.zeros((Q, 2), np.float32)
    gm[5:9, 0], gm[0, 1] = 1, 1
    mine = attn_shares(model, seq, rows, gm, False, 2, 4, 2, 32)  # [L, R, H, G]
    with torch.no_grad():
        ref = hf(torch.tensor([seq]), output_attentions=True).attentions  # [1, H, Q, K] per layer
    ref = np.stack([a[0][:, rows].float().numpy() @ gm for a in ref]).transpose(0, 2, 1, 3)  # [L, R, H, G]
    print("step-1 shares vs eager: max |diff| %.2e" % np.abs(mine - ref).max())

    # boost: eager attention weights read with output_attentions through the edited mask
    global NLAY, NH
    NLAY, NH = 2, 4
    W = Q + 1
    ids = torch.tensor([[tok.eos_token_id] + seq] * 2)
    am = torch.ones_like(ids)
    am[:, 0] = 0
    keys = [1 + x for x in range(5, 9)]
    b = 1.5
    with model.trace({"input_ids": ids, "attention_mask": am}, output_attentions=True):
        for L in range(2):
            a = model.model.layers[L].self_attn
            args, kw = a.inputs
            m = kw["attention_mask"]
            dt = (kw["hidden_states"] if "hidden_states" in kw else args[0]).dtype
            if m.dtype == torch.bool:
                f = torch.zeros(m.shape, dtype=dt).masked_fill(~m, torch.finfo(dt).min)
            else:
                f = m.clone()
            f = f.expand(2, 4, W, W).clone()
            f[1, :, W - 1:, keys] += b
            a.inputs = (args, {**kw, "attention_mask": f})
        att = model.output.attentions.save()
    with torch.no_grad():
        base = hf(ids, attention_mask=am, output_attentions=True).attentions
    for L in range(2):
        s0 = base[L][0, :, W - 1, keys].sum(-1).numpy()
        s_noop = att[L][0, :, W - 1, keys].sum(-1).detach().numpy()
        s1 = att[L][1, :, W - 1, keys].sum(-1).detach().numpy()
        pred = s0 * np.exp(b) / (s0 * np.exp(b) + 1 - s0)
        print(f"layer {L}: no-op share diff {np.abs(s_noop - s0).max():.1e}; boosted {np.round(s1, 4)} vs predicted {np.round(pred, 4)} "
              f"(layer 1 also differs through layer 0's boost)")
    # boosted() itself: the no-op row must equal the run without any mask replacement
    specs = [(list(range(5, 9)), np.zeros((2, 4))), (list(range(5, 9)), np.full((2, 4), 3.0)), (list(range(5, 9)), np.full((2, 4), -1e9))]
    conts = [tok.encode(" Name a color.", add_special_tokens=False), tok.encode(" There is no instruction 2.", add_special_tokens=False)]
    a = [boosted(model, seq, conts, [conts[0][0]], [conts[1][0]], [conts[1][0]], specs, tok.eos_token_id, remote=False, edit=e, n_new=6)
         for e in (True, False)]
    print("boosted(): no-op row first |diff| %.1e, tf |diff| %.1e, same text %s; b=3 / block rows tf change %s" % (
        np.abs(a[0][0][0] - a[1][0][0]).max(), np.abs(a[0][1][0] - a[1][1][0]).max(), a[0][2][0] == a[1][2][0],
        np.round(a[0][1][1:] - a[0][1][0], 3).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["attn", "boost", "check", "summarize", "report", "local"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT / "boost.csv")
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.cmd == "summarize":
        return summarize(a.out)
    if a.cmd == "report":
        return report_attn()
    from judge import load_env_file
    load_env_file()  # before nnsight reads its config
    if a.cmd == "local":
        return local_test()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(S.MODEL)
    tok = model.tokenizer
    runs, recs = N.tables()
    sel = select(runs, recs)
    print(sel.groupby(["role", "wording_id"]).size().to_string(), flush=True)
    if a.cmd == "attn":
        return cmd_attn(model, tok, runs, recs, sel, a.workers)
    cmd_boost(model, tok, runs, recs, sel, a.workers, a.out, check=a.cmd == "check")


if __name__ == "__main__":
    main()
