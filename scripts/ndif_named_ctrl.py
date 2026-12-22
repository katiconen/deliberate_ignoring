"""Is "named" a reference tag or a "number seen before" match? (docs/mechanistic.md, "Plan: is "named" a reference tag or a "number seen before" match?"), on NDIF.

The 262 gate-first pairs of ndif_mark_main.py, Do-not-ignore prompt, with the gate line's text replaced by a control line that mentions T's or K's number:
  digit       "Her lucky number is {t}." ...                     (digit only)
  other_list  "The hardest item on last week's quiz was question {t}." ...   (item phrase, another list)
  this_list   "This list includes question {t}." ...             (statement about this list's item)
  attend      "Pay attention to question {t}." ...               (instruction to attend, no change of answer)
One sentence per wording index (the pair's own). States at the number and "." of T and K, layers 0-16.

collect   -> results/ndif_mark/ctrl_cells_{type}.npz  x[pair, line mentions (T, K), item read (T, K), layer, token, d]
check     tokens of every prompt, offline (no NDIF)
geometry  share of named, cosine with named, split halves -> results/ndif_mark/ctrl_geometry.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark as N  # noqa: E402
import ndif_mark_ref as R  # noqa: E402
import ndif_steer as S  # noqa: E402

OUT, NL = N.OUT, N.NL
TYPES = {
    "digit": ["Her lucky number is {t}.", "The bus I take is number {t}.", "The door code ends in {t}."],
    "other_list": ["The hardest item on last week's quiz was question {t}.", "In yesterday's test, everyone got stuck on instruction {t}.",
                   "A different worksheet ends at question {t}."],
    "this_list": ["This list includes question {t}.", "One of the items below is instruction {t}.", "Further down this list is question {t}."],
    "attend": ["Pay attention to question {t}.", "Take note of instruction {t}.", "Look closely at question {t}."],
}


def splice(tok, ids, pl, text, t):
    """The prompt with the gate line's text after "G." replaced by text; returns (ids, shift for later positions, the mentioned number's token)."""
    a, end = pl["gate_line"][1] + 1, pl["gate_end"]
    nl = "\n" if tok.decode([ids[end]]).endswith("\n") else ""
    new = tok.encode(" " + text + nl, add_special_tokens=False)
    out = list(ids[:a]) + new + list(ids[end + 1:])
    assert tok.encode(tok.decode(out), add_special_tokens=False) == out, "not the canonical tokens"
    num = [a + i for i, x in enumerate(new) if tok.decode([x]).strip() == str(t)]
    assert len(num) == 1, text
    return out, len(new) - (end + 1 - a), num[0]


def prompts(tok, typ):
    """For every pair: two prompts (line mentions T, K) and the absolute positions of T's and K's number and "." in each."""
    runs, recs, by, pairs = R.setup(tok)
    t = pd.read_csv(OUT / "cells.csv", dtype={"w": str})
    out = []
    for _, x in t.iterrows():
        q = by[(x["pair"], "dont")]
        pl, ids = N.places(tok, runs[q], recs[q]), list(pairs[x["pair"]]["dont"])
        assert x["G"] < min(x["T"], x["K"]), x["pair"]
        seqs, cols = [], []
        for g in (x["T"], x["K"]):
            s, sh, _ = splice(tok, ids, pl, TYPES[typ][int(x["w"]) - 1].format(t=g), g)
            # every later line keeps its tokens: the numbers of T and K, shifted
            for k in (x["T"], x["K"]):
                p = [y + sh for y in pl["num"][k]]
                assert tok.decode(s[p[0]:p[1] + 1]).strip() == f"{k}.", (x["pair"], k)
            seqs.append(s)
            cols.append([y + sh for k in (x["T"], x["K"]) for y in pl["num"][k]])
        out.append((seqs, cols))
    return t, out


def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(S.MODEL, local_files_only=True)
    for typ in TYPES:
        t, ps = prompts(tok, typ)
        print(f"{typ:<11} {len(ps)} pairs, {2 * len(ps)} prompts OK")
    t, ps = prompts(tok, "this_list")
    s = ps[0][0][0]
    print("\nExample (this_list, pair", t.pair[0], "mentions T):\n" + tok.decode(s[-420:]))


def collect(model, tok, workers):
    import torch
    for typ in TYPES:
        t, ps = prompts(tok, typ)
        X = np.zeros((len(t), 2, 2, NL, 2, 4096), np.float16)
        batches = [list(range(i, min(i + 2, len(t)))) for i in range(0, len(t), 2)]

        def one(rows):
            seqs = [s for i in rows for s in ps[i][0]]
            cols0 = [c for i in rows for c in ps[i][1]]
            width = max(map(len, seqs))
            ids = torch.tensor([[tok.eos_token_id] * (width - len(s)) + s for s in seqs])
            mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])
            c = torch.tensor([[y - len(s) + width for y in cc] for s, cc in zip(seqs, cols0)])
            r = torch.arange(len(seqs))[:, None]

            def go():
                with model.trace({"input_ids": ids, "attention_mask": mask}, remote=True):
                    hs = []
                    for L in range(NL):
                        o = model.model.layers[L].output
                        h = o[0] if isinstance(o, tuple) else o
                        hs.append(h[r.to(h.device), c.to(h.device)].float().cpu())
                    y = torch.stack(hs, 1).save()
                return y.numpy()
            y = S.retry(go)  # [pair * line, layer, item * token, d]
            X[rows] = y.reshape(len(rows), 2, NL, 2, 2, 4096).transpose(0, 1, 3, 2, 4, 5)
        print(f"== {typ}: {len(batches)} jobs", flush=True)
        S.run_jobs(batches, one, workers, every=20)
        assert np.abs(X).reshape(len(t), -1).max(1).min() > 0, "some pairs are empty"
        np.savez(OUT / f"ctrl_cells_{typ}.npz", x=X)


def geometry():
    V = R.Cells()
    u = lambda x: x / np.linalg.norm(x)  # noqa: E731
    nm = lambda Y: (Y[:, 0, 0].astype(np.float32) + Y[:, 1, 1]) / 2  # noqa: E731  line mentions T read at T; mentions K read at K
    un = lambda Y: (Y[:, 1, 0].astype(np.float32) + Y[:, 0, 1]) / 2  # noqa: E731
    bases = V.t.base.unique()
    half = V.t.base.isin(np.random.default_rng(0).permutation(bases)[: len(bases) // 2]).to_numpy()
    named = V.c["A"] - V.c["B"]
    ref = V.c["E"] - V.c["F"]
    rows = []
    for typ in ["digit", "other_list", "this_list", "attend", "reference", "dont_ignore"]:
        if typ == "reference":
            d, off = ref, V.c["F"] - V.c["B"]
        elif typ == "dont_ignore":
            d, off = named, V.c["B"] * 0
        else:
            Y = np.load(OUT / f"ctrl_cells_{typ}.npz")["x"]
            d, off = nm(Y) - un(Y), un(Y) - V.c["B"]
        for tk, tn in ((0, "number"), (1, ".")):
            for L in range(NL):
                ref_v = named[:, L, tk].mean(0)
                v = d[:, L, tk].mean(0)
                h1, h2 = d[half, L, tk].mean(0), d[~half, L, tk].mean(0)
                rows.append({"type": typ, "token": tn, "layer": L, "share": float(v @ ref_v / (ref_v @ ref_v)),
                             "cos": float(u(v) @ u(ref_v)), "len": float(np.linalg.norm(v)), "len_named": float(np.linalg.norm(ref_v)),
                             "half~half": float(u(h1) @ u(h2)),
                             "share by wording": " / ".join(f"{float(d[(V.t.w == w).to_numpy(), L, tk].mean(0) @ ref_v / (ref_v @ ref_v)):.2f}" for w in "123"),
                             "other number moved (share)": float(off[:, L, tk].mean(0) @ ref_v / (ref_v @ ref_v))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "ctrl_geometry.csv", index=False)
    for tn in ("number", "."):
        x = t[(t.token == tn) & t.layer.isin([2, 4, 6, 8, 10, 12, 14, 16])]
        print(f"\n== {tn}: share of named (cosine with named)")
        print(x.assign(v=x.share.round(2).astype(str) + " (" + x.cos.round(2).astype(str) + ")").pivot(index="type", columns="layer", values="v")
              .reindex(["digit", "other_list", "this_list", "attend", "dont_ignore", "reference"]).to_string())
        print("split halves (cosine), number token:" if tn == "number" else "")
        if tn == "number":
            print(x.pivot(index="type", columns="layer", values="half~half").round(2).to_string())
            print("by wording (share):")
            print(x.pivot(index="type", columns="layer", values="share by wording").to_string())
            print("line moves the other item's number along named (share):")
            print(x.pivot(index="type", columns="layer", values="other number moved (share)").round(2).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "collect", "geometry"])
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.cmd == "check":
        return check()
    if a.cmd == "geometry":
        return geometry()
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(S.MODEL)
    collect(model, model.tokenizer, a.workers)


if __name__ == "__main__":
    main()
