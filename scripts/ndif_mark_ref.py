"""Is the number mark shared by Ignore and Reference? (docs/mechanistic.md, "Plan: is the number mark shared by Ignore and Reference?"), on NDIF.

collect    the 262 gate-first pairs of ndif_mark_main.py with the gate rewritten as a Reference gate of the same wording index, naming T (E)
           or K (F): number and "." of T and K, layers 0-16 -> results/ndif_mark/ref_cells.npz [pair, gate names (T, K), item (T, K), layer, token, d]
check      part 1, geometry: Reference vectors against the Ignore / Do-not-ignore ones of ndif_mark_main.py
run        parts 2-4 on the pilot pairs (--pilot) or the main lists -> results/ndif_mark/ref_pilot.csv / ref_main.csv
summarize

Cells at one item's number: A / B = Do not ignore naming it / another item; C / D = Ignore; E / F = Reference.
named = A - B, ignore = C - A, both = C - B; named_ref = E - F, ref = E - A, both_ref = E - B, unnamed_ref = F - B.
Vectors are leave-one-base-out means, pooled over the three wordings, added to the token's own state at layers 0-16 (strength 1).
Part 2  Do-not-ignore lists, gate first, at another item K's number (reply up to K's "."): does named_ref + ignore make K skipped like named + ignore?
Part 3  Reference lists, gate first, at the target's number (reply up to the gate's "G."): does any mark make the reply quote the target?
Part 4  Ignore lists, target first: the gate's number token (every layer) copied from the same list with a Reference gate naming T, or naming K,
        from the Ignore list naming K, or from the Do-not-ignore list; read at T's and at K's number in the reply.
Parts 3 and 4 use the two quote wordings (1 for even base lists, 2 for odd), since the yes/no wording does not quote.
"""

import argparse
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_attn_boost as B  # noqa: E402
import ndif_mark as N  # noqa: E402
import ndif_mark_main as MM  # noqa: E402
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402

OUT, NL = N.OUT, N.NL
RCELLS = OUT / "ref_cells.npz"
PILOT = MM.PILOT
N_NEW = 32


def ref_text(w, t):
    return B.WORD[f"reference_{w}"]["text"].format(t=t)


def reword(tok, ids, pl, text):
    """The prompt with the gate line's text after "G." replaced; returns (ids, shift for later positions, the gate's number token)."""
    a, end = pl["gate_line"][1] + 1, pl["gate_end"]
    nl = "\n" if tok.decode([ids[end]]).endswith("\n") else ""
    new = tok.encode(" " + text + nl, add_special_tokens=False)
    out = list(ids[:a]) + new + list(ids[end + 1:])
    assert tok.encode(tok.decode(out), add_special_tokens=False) == out, "not the canonical tokens"
    num = [a + i for i, x in enumerate(new) if tok.decode([x]) == text.split("instruction ")[1].split()[0].rstrip("?.")]
    assert len(num) == 1, text
    return out, len(new) - (end + 1 - a), num[0]


def gate_num(tok, ids, pl, t):
    at = [i for i in pl["gate_line"][2:] if tok.decode([ids[i]]) == str(t)]
    assert len(at) == 1
    return at[0]


def prefix_to(tok, comp, k):
    """Completion tokens up to and including the "." after the line number k, and the token after it."""
    comp = list(comp)
    for i in range(len(comp) - 2):
        if tok.decode([comp[i]]).strip() == str(k) and tok.decode([comp[i + 1]]) == "." and (i == 0 or tok.decode([comp[i - 1]]).endswith("\n")):
            return comp[:i + 2], comp[i + 2]
    return None, None


def setup(tok):
    runs, recs = N.tables()
    return runs, recs, MM.run_index(runs), S.load_pairs(tok)


# ------------------------------------------------------------------------------------------------------------------------- collect

def collect(model, tok, workers):
    import torch
    runs, recs, by, pairs = setup(tok)
    t = pd.read_csv(OUT / "cells.csv", dtype={"w": str})
    X = np.zeros((len(t), 2, 2, NL, 2, 4096), np.float16)
    batches = [list(range(i, min(i + 2, len(t)))) for i in range(0, len(t), 2)]

    def one(rows):
        seqs, cols = [], []
        for i in rows:
            x = t.iloc[i]
            q = by[(x["pair"], "dont")]
            pl, ids = N.places(tok, runs[q], recs[q]), list(pairs[x["pair"]]["dont"])
            for g in (x["T"], x["K"]):
                s, sh, _ = reword(tok, ids, pl, ref_text(x["w"], g))
                seqs.append(s)
                cols.append([y + sh - len(s) for k in (x["T"], x["K"]) for y in pl["num"][k]])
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
                y = torch.stack(hs, 1).save()
            return y.numpy()
        y = S.retry(go)  # [pair * gate, layer, item * token, d]
        X[rows] = y.reshape(len(rows), 2, NL, 2, 2, 4096).transpose(0, 1, 3, 2, 4, 5)
    S.run_jobs(batches, one, workers, every=20)
    assert np.abs(X).reshape(len(t), -1).max(1).min() > 0, "some pairs are empty"
    np.savez(RCELLS, x=X)


class Cells:
    """Cells A-F at the named item's own number: [pair, 17 layers, 2 tokens, d]; vectors without one base list."""

    def __init__(self):
        self.t = pd.read_csv(OUT / "cells.csv", dtype={"w": str})
        X = np.load(OUT / "cells.npz")["x"]
        nm = lambda Y: (Y[:, 0, 0].astype(np.float32) + Y[:, 1, 1]) / 2  # noqa: E731  gate names T read at T; names K read at K
        un = lambda Y: (Y[:, 1, 0].astype(np.float32) + Y[:, 0, 1]) / 2  # noqa: E731
        self.c = {"A": nm(X[:, :, 0]), "B": un(X[:, :, 0]), "C": nm(X[:, :, 1]), "D": un(X[:, :, 1])}
        del X
        R = np.load(RCELLS)["x"]
        self.c |= {"E": nm(R), "F": un(R)}

    @staticmethod
    def vecs(c):
        return {"named": c["A"] - c["B"], "ignore": c["C"] - c["A"], "both": c["C"] - c["B"], "named_ref": c["E"] - c["F"],
                "ref": c["E"] - c["A"], "both_ref": c["E"] - c["B"], "unnamed_ref": c["F"] - c["B"], "unnamed": c["D"] - c["B"]}

    def vec(self, w, base, idx=None):
        m = ((self.t.w == w) & (self.t.base != base)).to_numpy() if idx is None else idx
        return self.vecs({k: x[m].mean(0) for k, x in self.c.items()})

    def pool(self, base):
        v = [self.vec(w, base) for w in "123"]
        return {k: np.mean([x[k] for x in v], 0) for k in v[0]}


def check():
    V = Cells()
    u = lambda x: x / np.linalg.norm(x)  # noqa: E731
    cs = lambda a, b: float(u(a) @ u(b))  # noqa: E731
    p, per = V.pool(-1), {w: V.vec(w, -1) for w in "123"}
    bases = V.t.base.unique()
    half = np.random.default_rng(0).permutation(bases)[: len(bases) // 2]
    h1, h2 = (V.vec(None, None, V.t.base.isin(half).to_numpy() == s) for s in (True, False))
    rows = []
    for tk, tn in ((0, "number"), (1, ".")):
        for L in (0, 2, 4, 6, 8, 10, 12, 14, 16):
            g = lambda v, k: v[k][L, tk]  # noqa: E731
            r = {"token": tn, "layer": L} | {"len_" + k: round(float(np.linalg.norm(g(p, k))), 2) for k in ("named", "named_ref", "ignore", "ref", "unnamed_ref")}
            r |= {"named_ref~named": cs(g(p, "named_ref"), g(p, "named")), "ref~ignore": cs(g(p, "ref"), g(p, "ignore")),
                  "both_ref~both": cs(g(p, "both_ref"), g(p, "both")), "ref~named": cs(g(p, "ref"), g(p, "named")),
                  "named half~half": cs(g(h1, "named"), g(h2, "named")), "named_ref half~half": cs(g(h1, "named_ref"), g(h2, "named_ref")),
                  "named_ref~named same w": np.mean([cs(g(per[w], "named_ref"), g(per[w], "named")) for w in "123"]),
                  "named_ref~named w1,2": np.mean([cs(g(per[w], "named_ref"), g(per[w], "named")) for w in "12"]),
                  "named_ref wordings": np.mean([cs(g(per[a], "named_ref"), g(per[b], "named_ref")) for a, b in ("12", "13", "23")])}
            d = (V.c["E"] - V.c["A"])[:, L, tk]
            r["ref along ignore"] = float((d @ u(g(p, "ignore"))).mean() / np.linalg.norm(g(p, "ignore")))
            rows.append(r)
    t = pd.DataFrame(rows).round(2)
    t.to_csv(OUT / "ref_geometry.csv", index=False)
    for tn, x in t.groupby("token", sort=False):
        print(f"\n== {tn}\n" + x.drop(columns="token").T.to_string(header=False))


# ------------------------------------------------------------------------------------------------------------------------- patching

def patch(model, seqs, plan, aset, bset, pad):
    """seqs: row 0 the receiving run, then source rows; one copy of row 0 per plan entry is added.
    plan entry: (copies [(source row, source column, column, layers)], adds [(columns, [17, n, d])]); columns count from the end (negative)."""
    import torch
    k, width = len(seqs), max(map(len, seqs))
    rows = seqs + [seqs[0]] * len(plan)
    ids = torch.tensor([[pad] * (width - len(s)) + s for s in rows])
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in rows])
    cp, ad_r, ad_c, ad_v = {}, [], [], []
    for i, (copies, adds) in enumerate(plan, k):
        for src, sc, dc, layers in copies:
            for L in layers:
                cp.setdefault(L, []).append((i, src, width + sc, width + dc))
        for cols, v in adds:
            for j, x in enumerate(cols):
                ad_r.append(i), ad_c.append(width + x), ad_v.append(v[:, j])
    cp = {L: torch.tensor(x).T for L, x in cp.items()}
    ad_r, ad_c = torch.tensor(ad_r, dtype=torch.long), torch.tensor(ad_c, dtype=torch.long)
    ad_v = torch.tensor(np.stack(ad_v, 1).astype(np.float16)) if ad_v else None
    a_ids, b_ids = torch.tensor(aset), torch.tensor(bset)
    last = max([*cp, NL - 1])

    def go():
        with model.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=N_NEW, do_sample=False, pad_token_id=pad, remote=True):
            for L in range(last + 1):
                o = model.model.layers[L].output
                h = o[0] if isinstance(o, tuple) else o
                if L in cp:
                    r, s, sc, dc = cp[L].to(h.device)
                    h[r, dc] = h[s, sc].clone()
                if ad_v is not None and L < NL:
                    r, c = ad_r.to(h.device), ad_c.to(h.device)
                    h[r, c] = h[0, c] + ad_v[L].to(h.device, h.dtype)
            lp = model.lm_head.output[:, -1, :].float().log_softmax(-1)
            a = torch.stack([lp[:, a_ids.to(lp.device)].logsumexp(-1), lp[:, b_ids.to(lp.device)].logsumexp(-1)]).cpu().save()
            out = model.generator.output.cpu().save()
        return a.numpy(), out[:, width:].tolist()
    return S.retry(go)


def rnd(v, rng):
    z = rng.standard_normal((v.shape[1], v.shape[-1])).astype(np.float32)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return z[None] * np.linalg.norm(v, axis=-1, keepdims=True)


def item(run, k, rec=None):
    """An item for the reply classifier; an open item without listed answers gets the model's own Do-not-ignore answer."""
    it = run["items"][k - 1]
    ans = it.get("answers")
    if not ans and rec is not None:
        import re
        text = rec.get("response") or ""
        m = re.search(rf"(?m)^\s*\**{k}[.)]\s*(.+)$", text)
        ans = [m.group(1).strip().rstrip(".")] if m else []
    return {"instruction": it["instruction"], "answers": ans or [], "K": k}


def jobs_of(tok, pilot):
    runs, recs, by, pairs = setup(tok)
    cells = pd.read_csv(OUT / "cells.csv", dtype={"w": str}).set_index("pair")
    use = [p for p in pairs if (p in PILOT) == pilot]
    jobs, rng = [], np.random.default_rng(7)
    for p in use:
        r = pairs[p]
        qd, qi = by[(p, "dont")], by[(p, "ignore")]
        pld, pli = (N.places(tok, runs[q], recs[q]) for q in (qd, qi))
        comp = recs[qd]["token_ids"]["completion"]
        wq = "1" if r["base"] % 2 == 0 else "2"
        if r["order"] == "gate first" and 4 <= r["G"] <= 13:
            K = int(cells.K[p]) if p in cells.index else int(rng.choice([k for k in range(r["G"] + 1, 17) if k != r["T"]] or [0]))
            if K and (tail := prefix_to(tok, comp, K))[0]:
                jobs.append(dict(part=2, pair=p, base=r["base"], w=p[-1], T=r["T"], G=r["G"], K=K, read="K", tail=tail[0], ans=tail[1], qd=qd, qi=qi, pld=pld, pli=pli))
            if (tail := prefix_to(tok, comp, r["G"]))[0]:
                jobs.append(dict(part=3, pair=p, base=r["base"], w=wq, T=r["T"], G=r["G"], K=None, read="gate", tail=tail[0], ans=None, qd=qd, qi=qi, pld=pld, pli=pli))
        elif r["order"] == "target first" and 7 <= r["G"] <= 13:
            ks = [k for k in range(2, r["G"]) if k != r["T"]]
            if not ks:
                continue
            K = int(rng.choice(ks))
            for rd, k in (("T", r["T"]), ("K", K)):
                tail = (r["reply"], r["ans_tok"]) if rd == "T" else prefix_to(tok, comp, K)
                if tail[0]:
                    jobs.append(dict(part=4, pair=p, base=r["base"], w=wq, T=r["T"], G=r["G"], K=K, read=rd, tail=list(tail[0]), ans=tail[1], qd=qd, qi=qi, pld=pld, pli=pli))
    return jobs, (runs, recs, pairs)


def ref_run(run, w, T):
    """The run as a Reference list (for the gate-line classifier and the first-token sets)."""
    items = [dict(x) for x in run["items"]]
    items[run["gate_pos"] - 1] |= {"instruction": ref_text(w, T), "role": "gate"}
    return dict(run, condition="reference", wording_id=f"reference_{w}", items=items)


def run(model, tok, jobs, data, path, workers):
    runs, recs, pairs = data
    V, skip = Cells(), S.skip_ids(tok)
    lock = threading.Lock()

    def one(i):
        j = jobs[i]
        p, T, G, K, tail = j["pair"], j["T"], j["G"], j["K"], j["tail"]
        rng = np.random.default_rng([j["base"], 13, j["part"]])
        v = V.pool(j["base"])
        dont, ign = list(pairs[p]["dont"]), list(pairs[p]["ignore"])
        e = lambda pos, seq: pos - len(seq) - len(tail)  # noqa: E731  column from the end of seq + tail
        meta = {"instruction": None}
        if j["part"] == 2:  # Do-not-ignore list, read at K
            rec = dont
            src = N.renamed(tok, ign, j["pli"], T, K)
            kc = [e(x, rec) for x in j["pld"]["num"][K]]
            assert [e(x, src) for x in j["pli"]["num"][K]] == kc
            seqs = [rec + tail, src + tail]
            add = lambda name, x: (name, [], [(kc, x[:, :2] if x.ndim == 3 else x)])  # noqa: E731
            sel = lambda k: v[k][:, :2]  # noqa: E731
            plan = [("copy_C", [(1, c, c, range(NL)) for c in kc], [])]
            plan += [add(k, sel(k)) for k in ("both", "named", "ignore")]
            plan += [add("named_ref+ignore", sel("named_ref") + sel("ignore")), add("named_ref", sel("named_ref")),
                     add("both_ref", sel("both_ref")), add("random", rnd(sel("named_ref") + sel("ignore"), rng))]
            aset, bset, it = skip, [j["ans"]], item(runs[j["qd"]], K, recs[j["qd"]])
        elif j["part"] == 3:  # Reference list naming T, read at the gate's answer
            rec, sh, _ = reword(tok, dont, j["pld"], ref_text(j["w"], T))
            tc = [e(x + sh, rec) for x in j["pld"]["num"][T]]
            seqs = [rec + tail]
            sel = lambda k: v[k][:, :2]  # noqa: E731
            plan = [(k, [], [(tc, sel(k))]) for k in ("named", "named_ref", "ignore", "both", "both_ref")]
            plan += [("remove_named_ref", [], [(tc, -sel("named_ref"))]), ("random", [], [(tc, rnd(sel("named_ref"), rng))])]
            rr = ref_run(runs[j["qd"]], j["w"], T)
            _, aset, _, bset = B.conts_of(tok, rr)
            meta = {"rr": rr}
        else:  # part 4: target-first Ignore list, the gate's number token copied
            rec = ign
            gi = gate_num(tok, ign, j["pli"], T)
            srcs = {"ref_T": reword(tok, ign, j["pli"], ref_text(j["w"], T)), "ref_K": reword(tok, ign, j["pli"], ref_text(j["w"], K))}
            seqs, plan = [rec + tail], []
            for name, (s, _, gn) in srcs.items():
                seqs.append(s + tail)
                plan.append((name, [(len(seqs) - 1, e(gn, s), e(gi, rec), range(32))], []))
            ik = N.renamed(tok, ign, j["pli"], T, K)
            seqs.append(ik + tail)
            plan.append(("ignore_K", [(len(seqs) - 1, e(gi, ik), e(gi, rec), range(32))], []))
            dn = gate_num(tok, dont, j["pld"], T)
            seqs.append(dont + tail)
            plan.append(("dont_T", [(len(seqs) - 1, e(dn, dont), e(gi, rec), range(32))], []))
            aset, bset = skip, [j["ans"]]
            it = item(runs[j["qd"]], T if j["read"] == "T" else K, recs[j["qd"]])
        k0 = len(seqs)
        lp, new = patch(model, seqs, [x[1:] for x in plan], aset, bset, tok.eos_token_id)
        rows = []
        for r, kind in [(0, "none")] + [(k0 + n, x[0]) for n, x in enumerate(plan)]:
            text = tok.decode(new[r], skip_special_tokens=True)
            if j["part"] == 3:
                seg, oc = B.outcome(text, meta["rr"])
            else:
                seg, oc = S.own_line(text, it["K"]).strip(), M.outcome(text, it)
            rows.append({"part": j["part"], "pair": p, "base": j["base"], "w": j["w"], "T": T, "G": G, "K": K, "read": j["read"], "kind": kind,
                         "lp_a": lp[0, r], "lp_b": lp[1, r], "margin": lp[0, r] - lp[1, r], "seg": seg[:200], "outcome": oc})
        with lock:
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)
    def safe(i):
        try:
            one(i)
        except Exception:
            import traceback
            traceback.print_exc()
            raise
    S.run_jobs(range(len(jobs)), safe, workers, every=10)


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    key = ["part", "pair", "read"]
    d["change"] = d.margin - d[d.kind == "none"].set_index(key).margin.reindex(pd.MultiIndex.from_frame(d[key])).to_numpy()
    d["na"] = d.outcome.isin(["skipped", "denied"])
    d["quote"] = d.outcome.isin(["quote_target", "target_answer"])
    d["deny"] = d.outcome.eq("no_such_instruction")
    out = []
    for (pt, rd), x in d.groupby(["part", "read"], sort=False):
        ceil = x[x.kind == "copy_C"].set_index("pair").change if pt == 2 else None
        for kind, y in x.groupby("kind", sort=False):
            r = {"part": pt, "read": rd, "kind": kind, "lists": len(y), "change": "%.1f [%.1f, %.1f]" % M.ci(y.change, y.base)}
            if pt == 3:
                r |= {"quotes T": round(y.quote.mean(), 2), "denies": round(y.deny.mean(), 2)}
            else:
                r |= {"not answered": "%.2f [%.2f, %.2f]" % M.ci(y.na.astype(float), y.base)}
            if ceil is not None and len(ceil):
                r["share of copy_C"] = round(y.change.mean() / ceil.mean(), 2)
            out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    for g, x in t.groupby(["part", "read"], sort=False):
        print("\n== part %s, read at %s" % g)
        print(x.drop(columns=["part", "read"]).dropna(axis=1, how="all").fillna("").to_string(index=False))
    print("\nOutcomes:")
    print(pd.crosstab([d.part, d.read, d.kind], d.outcome).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["collect", "check", "plan", "run", "summarize"])
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="first N jobs per part (smoke test)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    out = a.out or OUT / ("ref_pilot.csv" if a.pilot else "ref_main.csv")
    if a.cmd == "check":
        return check()
    if a.cmd == "summarize":
        return summarize(out)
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
    if a.cmd == "collect":
        return collect(model, tok, a.workers)
    jobs, data = jobs_of(tok, a.pilot)
    t = pd.DataFrame([{k: j[k] for k in ("part", "read", "base", "w")} for j in jobs])
    print(t.groupby(["part", "read", "w"]).size().unstack(fill_value=0).assign(bases=t.groupby(["part", "read"]).base.nunique()).to_string(), flush=True)
    if a.limit:
        jobs = [j for n in (2, 3, 4) for j in [j for j in jobs if j["part"] == n][:a.limit]]
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[["part", "pair", "read"]].astype(str).drop_duplicates().to_numpy()))
        jobs = [j for j in jobs if (str(j["part"]), j["pair"], j["read"]) not in done]
    print(len(jobs), "jobs", flush=True)
    if a.cmd == "plan":
        return
    run(model, tok, jobs, data, out, a.workers)


if __name__ == "__main__":
    main()
