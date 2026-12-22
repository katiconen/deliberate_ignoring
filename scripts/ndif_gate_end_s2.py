"""Is there a wording-general "ignore" direction at the gate line's end when the gate comes first? (2026-12-21)

The skip mark main run (ndif_mark_main.py) added the other two wordings' vector ("cross") at the gate line's last token, layers 0-16, strength 1: in gate-first lists
it did no more than a natural control of the same length (a difference between two Do-not-ignore lists of the same wording). Here, gate-first lists with the gate at
7-13 only, both conditions (Do not ignore: added; Ignore: removed), strength 1 and 2, with natural and random controls matched to the cross vector's length (two natural
draws). Everything else as in ndif_mark_main.run (Do-not-ignore reply up to the target's ".", margin and 32 written tokens).

    python scripts/ndif_gate_end_s2.py run --workers 3        -> results/ndif_mark/gate_end_s2.csv
    python scripts/ndif_gate_end_s2.py summarize
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_mark_main as MM  # noqa: E402
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402
from ndif_line_swap import share  # noqa: E402

OUT = MM.OUT / "gate_end_s2.csv"
GATES = range(7, 14)


def settings(j, pl, C, V, X, rng):
    n, L17, w, base = pl["n"], range(MM.NL), j["pair"][-1], j["base"]
    end = [pl["gate_end"] - n]
    sg = -1 if j["cond"] == "ignore" else 1
    g = V.get(j["order"], w, base)
    same, cross = g["same"][:, 2:], g["cross"][:, 2:]
    ln = lambda v: np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731
    nats = []
    for _ in range(2):
        nat = MM.natural(V, X, j["order"], w, base, rng)[:, None]
        nats.append(nat * ln(cross) / np.maximum(ln(nat), 1e-6))
    z = rng.standard_normal(4096).astype(np.float32)
    rnd = z / np.linalg.norm(z) * ln(cross)
    rows = [("swap", "gate end", [(1, end, L17)], [])]
    for s in (1, 2):
        rows += [(f"same_x{s}", "gate end", [], [(end, sg * s * same)]), (f"cross_x{s}", "gate end", [], [(end, sg * s * cross)]),
                 (f"natural_a_x{s}", "gate end", [], [(end, s * nats[0])]), (f"natural_b_x{s}", "gate end", [], [(end, s * nats[1])]),
                 (f"random_x{s}", "gate end", [], [(end, s * rnd)])]
    return rows


def run(workers, limit):
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(S.MODEL)
    tok = model.tokenizer
    pairs, skip = S.load_pairs(tok), S.skip_ids(tok)
    jobs = [j for j in MM.jobs_of(tok, pairs, skip) if j["order"] == "gate first" and j["read"] == "target" and j["G"] in GATES]
    t = pd.DataFrame(jobs).assign(w=lambda d: d.pair.str[-1])
    print(t.groupby(["cond", "w"]).size().unstack().assign(bases=t.groupby("cond").base.nunique()).to_string(), flush=True)
    if limit:
        jobs = [j for c in MM.CONDS for j in [j for j in jobs if j["cond"] == c][:limit]]
    if OUT.exists():
        done = set(map(tuple, pd.read_csv(OUT)[["pair", "cond"]].drop_duplicates().to_numpy()))
        jobs = [j for j in jobs if (j["pair"], j["cond"]) not in done]
    print(len(jobs), "jobs", flush=True)
    m = M.json.load(open("results/ndif_lens/reply/meta.json", encoding="utf-8"))["skip"]
    words = sorted({x for k in ("fmt_note", "fmt_words", "skip_first") for x in m[k]} & set(skip) - set(m["fmt_blank"]))
    MM.settings = settings
    MM.run(model, tok, pairs, skip, words, jobs, OUT, workers)


def summarize():
    d = pd.read_csv(OUT, keep_default_na=False)
    key = ["pair", "cond"]
    d["d_margin"] = d.margin - d[d.kind == "none"].set_index(key).margin.reindex(pd.MultiIndex.from_frame(d[key])).to_numpy()
    d["na"] = d.outcome.isin(["skipped", "denied"]).astype(float)
    # the two natural draws averaged per list
    for s in (1, 2):
        nat = d[d.kind.isin([f"natural_a_x{s}", f"natural_b_x{s}"])].groupby(key + ["base"], as_index=False)[["d_margin", "na"]].mean().assign(kind=f"natural_x{s}")
        d = pd.concat([d, nat], ignore_index=True)
    rows = []
    for cond, x in d.groupby("cond"):
        sw = x[x.kind == "swap"].set_index("pair").d_margin
        for k in ["swap"] + [f"{a}_x{s}" for s in (1, 2) for a in ("same", "cross", "natural", "random")]:
            y = x[x.kind == k]
            r = {"run": cond, "kind": k, "lists": len(y), "change": "%.1f [%.1f, %.1f]" % M.ci(y.d_margin, y.base),
                 "share of swap": "%.2f [%.2f, %.2f]" % share(y.d_margin, sw.reindex(y.pair), y.base),
                 "not answered": "%.2f [%.2f, %.2f]" % M.ci(y.na, y.base)}
            rows.append(r)
        print(f"\n== {cond} (none: not answered {x[x.kind == 'none'].na.mean():.2f})")
        print(pd.DataFrame([r for r in rows if r['run'] == cond]).drop(columns="run").to_string(index=False))
        for s in (1, 2):
            a = x[x.kind == f"cross_x{s}"].set_index("pair")
            b = x[x.kind == f"natural_x{s}"].set_index("pair").reindex(a.index)
            print(f"  cross - natural, strength {s}: margin %.2f [%.2f, %.2f], not answered %.2f [%.2f, %.2f]"
                  % (*M.ci(a.d_margin - b.d_margin, a.base), *M.ci(a.na - b.na, a.base)))
    pd.DataFrame(rows).to_csv(OUT.with_name("gate_end_s2_summary.csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "summarize"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.workers, a.limit) if a.cmd == "run" else summarize()
