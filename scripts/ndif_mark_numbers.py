"""Number-specific named / ignore vectors, how far they reach, and whether they come back in the reply (docs/mechanistic.md, "Number by number").

collect   every followed gate-first pair: the gate renamed to name each later item g in turn, both conditions, each prompt followed by the pair's
          Do-not-ignore reply (teacher forced). Read at every later item j:
            prompt number and "." (layers 0-16) and reply ".\\n" before the number, number, "." (layers RL), as cell means per (pair, j):
              A = Do not ignore, gate names j; B = Do not ignore, gate names another later item (mean); C, D the same for Ignore
            -> cells_p.npy [item, cell, 17, 2, d], cells_r.npy [item, cell, len(RL), 3, d], items.csv
            every single (pair, cond, g, j) at L12, prompt number and reply number -> grid.npy [row, 2, d], grid.csv
Means are taken on NDIF; float16 on disk.
"""

import argparse
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark as N  # noqa: E402
import ndif_mark_main as MM  # noqa: E402
import ndif_steer as S  # noqa: E402
from ndif_patch import shared_prefix  # noqa: E402

OUT = N.OUT / "numbers"
RL = (0, 4, 8, 12, 16, 20, 24, 28, 31)
CONDS = ("dont", "ignore")


def plan(tok, pairs):
    runs, recs = N.tables()
    by = MM.run_index(runs)
    out = []
    for p, r in pairs.items():
        if r["out"] != "skipped" or r["order"] != "gate first":
            continue
        q = {c: by[(p, c)] for c in CONDS}
        pl = {c: N.places(tok, runs[q[c]], recs[q[c]]) for c in CONDS}
        later = list(range(r["G"] + 1, 17))
        items = {it["position"]: it for it in runs[q["dont"]]["items"]}
        reply = list(recs[q["dont"]]["token_ids"]["completion"])
        rpos = {}
        for j in later:
            pre = shared_prefix(tok, recs[q["dont"]], j, items[j]["instruction"])
            if pre is not None:
                i = len(pre[0]) - 1
                rpos[j] = (i - 1, i, i + 1)
        out.append(dict(pair=p, base=r["base"], w=p[-1], T=r["T"], G=r["G"], later=later, pl=pl, reply=reply, rpos=rpos))
    return out


def one_pair(model, tok, pairs, x):
    import torch
    later, J = x["later"], len(x["later"])
    seqs, meta = [], []
    for c in CONDS:
        ids = list(pairs[x["pair"]][c])
        for g in later:
            seqs.append((ids if g == x["T"] else N.renamed(tok, ids, x["pl"][c], x["T"], g)) + x["reply"])
            meta.append((c, g))
    R, width = len(seqs), max(map(len, seqs))
    pad = [width - len(s) for s in seqs]
    ids = torch.tensor([[tok.eos_token_id] * p + s for p, s in zip(pad, seqs)])
    mask = torch.tensor([[0] * p + [1] * len(s) for p, s in zip(pad, seqs)])
    # positions [R, J, 5]: prompt number, ".", reply ".\n", number, "."
    pos = np.zeros((R, J, 5), int)
    for r, (c, g) in enumerate(meta):
        n = len(pairs[x["pair"]][c])
        for a, j in enumerate(later):
            pos[r, a, :2] = x["pl"][c]["num"][j]
            pos[r, a, 2:] = [n + y for y in x["rpos"].get(j, (0, 0, 0))]
        pos[r] += pad[r]
    ok = np.array([j in x["rpos"] for j in later])
    # cell weights [4J, R]: A_j, B_j, C_j, D_j
    W = np.zeros((4, J, R), np.float32)
    for r, (c, g) in enumerate(meta):
        k = 2 * (c == "ignore")
        for a, j in enumerate(later):
            if g == j:
                W[k, a, r] = 1
            else:
                W[k + 1, a, r] = 1 / (J - 1)
    rows = torch.arange(R)[:, None]
    Pp, Pr = torch.tensor(pos[:, :, :2]), torch.tensor(pos[:, :, 2:])
    Wt = torch.tensor(W)

    def go():
        with model.trace({"input_ids": ids, "attention_mask": mask}, remote=True):
            cp, cr = [], []
            for L in range(32):
                o = model.model.layers[L].output
                h = o[0] if isinstance(o, tuple) else o
                if L < 17 or L in RL:
                    w = Wt.to(h.device)
                if L < 17:
                    v = h[rows.to(h.device)[:, :, None], Pp.to(h.device)].float()  # [R, J, 2, d]
                    cp.append(torch.einsum("kar,radx->kadx", w, v).half().cpu())
                if L in RL:
                    v = h[rows.to(h.device)[:, :, None], Pr.to(h.device)].float()  # [R, J, 3, d]
                    cr.append(torch.einsum("kar,radx->kadx", w, v).half().cpu())
                if L == 12:
                    gp = h[rows.to(h.device), Pp[:, :, 0].to(h.device)].half().cpu().save()
                    gr = h[rows.to(h.device), Pr[:, :, 1].to(h.device)].half().cpu().save()
                if L == 31:
                    break
            a = torch.stack(cp, 2).save()  # [4, J, 17, 2, d]
            b = torch.stack(cr, 2).save()  # [4, J, len(RL), 3, d]
        return a.numpy(), b.numpy(), gp.numpy(), gr.numpy()
    a, b, gp, gr = S.retry(go)
    grid = pd.DataFrame([(x["pair"], x["base"], x["w"], x["G"], x["T"], c, g, j, j in x["rpos"]) for c, g in meta for j in later],
                        columns=["pair", "base", "w", "G", "T", "cond", "g", "j", "reply_ok"])
    return a.transpose(1, 0, 2, 3, 4), b.transpose(1, 0, 2, 3, 4), np.stack([gp, gr], 2).reshape(R * J, 2, -1), grid, ok


def collect(model, tok, workers, limit=None):
    pairs = S.load_pairs(tok)
    todo = plan(tok, pairs)[:limit]
    J = [len(x["later"]) for x in todo]
    n_items, n_grid = sum(J), sum(2 * k * k for k in J)
    print(len(todo), "pairs,", n_items, "items,", n_grid, "grid rows", flush=True)
    OUT.mkdir(exist_ok=True)
    mm = lambda name, shape: np.lib.format.open_memmap(OUT / name, "w+", np.float16, shape)  # noqa: E731
    cp, cr, gd = mm("cells_p.npy", (n_items, 4, 17, 2, 4096)), mm("cells_r.npy", (n_items, 4, len(RL), 3, 4096)), mm("grid.npy", (n_grid, 2, 4096))
    i0 = np.cumsum([0] + J)
    g0 = np.cumsum([0] + [2 * k * k for k in J])
    items, grids, lock = [None] * len(todo), [None] * len(todo), threading.Lock()

    def work(i):
        x = todo[i]
        a, b, g, grid, ok = one_pair(model, tok, pairs, x)
        with lock:
            cp[i0[i]:i0[i + 1]], cr[i0[i]:i0[i + 1]], gd[g0[i]:g0[i + 1]] = a, b, g
            items[i] = pd.DataFrame({"pair": x["pair"], "base": x["base"], "w": x["w"], "G": x["G"], "T": x["T"], "j": x["later"], "reply_ok": ok})
            grids[i] = grid
    S.run_jobs(range(len(todo)), work, workers, every=10)
    assert all(x is not None for x in items), "some pairs failed"
    cp.flush(), cr.flush(), gd.flush()
    pd.concat(items).to_csv(OUT / "items.csv", index=False)
    pd.concat(grids).to_csv(OUT / "grid.csv", index=False)
    print("zero rows:", int((np.abs(cp[:, :, 12, 0]).max(-1) == 0).sum()), int((np.abs(gd[:, 0]).max(-1) == 0).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["collect"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(S.MODEL)
    collect(model, model.tokenizer, a.workers, a.limit)


if __name__ == "__main__":
    main()
