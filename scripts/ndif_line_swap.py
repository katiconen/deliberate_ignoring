"""Causal test 4 (docs/mechanistic.md, "Plan for the causal tests"): does what is written on the target's own line matter? Gate-first lists, NDIF.

Pairs: gate first, Ignore followed, one per base list (the "later" lists of ndif_steer_main.py). Both conditions continue from the
Do-not-ignore reply up to the "." after the target's number. The text after the gate line is the same in both, so states can be
copied token by token, indexed from the end. In one batch, row 0 is the source run and the other rows are the receiving run
with the source's residual stream copied in (output of the layer) at:
  target_line      all tokens of the target's line
  target_num       its number and "." only
  target_text      the rest of it
  other_line       all tokens of one other line after the gate (random)
  other_lines      all tokens after the gate line's end up to the list's end, without the target's line
  gate_end         the last token of the gate line
  tail             from the list's end to the prompt's end (chat template)
  block            gate_end to the prompt's end
  block_no_target  block without the target's line
  number           the target's number in the reply (reference)
at layer 8, 12, 16 or 20 alone, or at every layer at once ("all": the site then holds exactly what it holds in the source run, so
nothing can be rewritten later from the receiving run's gate). Check: last (last token, last layer: must give the source's
margin). --order "target first" compares the gate's end and the later lines between the orders; there the target's line is read
before the gate, so its states are the same in both runs and it is left out.

Commands: run, summarize. Output: results/ndif_steer/line_swap.csv (margin and outcome as in ndif_steer_main.py).
"""

import argparse
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_steer as S  # noqa: E402
import ndif_steer_main as M  # noqa: E402
from ndif_activations import line_ends, load_jsonl, token_at  # noqa: E402
from prompts import build_request  # noqa: E402

LAYERS, N_LAYERS, N_NEW, CHUNK = (8, 12, 16, 20), 32, 32, 20
SITES = ("target_line", "target_num", "target_text", "other_line", "other_lines", "gate_end", "tail", "block", "block_no_target")


def lines_of(tok, run, rec):
    """{position: (first, last) token of the line}, number of prompt tokens."""
    msgs = build_request(run, rec["prompt_format"])[1]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc["input_ids"] == rec["token_ids"]["prompt"], run["run"]
    a = text.index(run["list_text"])
    ends = [token_at(enc["offset_mapping"], c) for _, c, _ in line_ends(text, a, a + len(run["list_text"]))]
    return {k: (ends[k - 2] + 1 if k > 1 else None, e) for k, e in enumerate(ends, 1)}, len(enc["input_ids"])


def sites(lines, n, G, T, rng, lone_break):
    """{site: token positions counted from the prompt's end (-1 = last prompt token)}."""
    r = lambda a, b: list(range(a - n, b - n + 1))  # noqa: E731
    out = {"target_line": r(*lines[T]), "gate_end": r(lines[G][1], lines[G][1]), "tail": r(lines[16][1] + 1, n - 1),
           "block": r(lines[G][1], n - 1)}
    if lone_break:  # the previous line's break is a token of its own
        out["target_line"] = out["target_line"][1:]
    out["target_num"], out["target_text"] = out["target_line"][:2], out["target_line"][2:]
    rest = [k for k in range(G + 1, 17) if k != T]
    out["other_lines"] = [i for k in rest for i in r(*lines[k])]
    other = int(rng.choice(rest)) if rest else 0
    out["other_line"] = r(*lines[other]) if rest else []
    if T < G:  # target's line read before the gate: same states in both runs, nothing to swap
        return out | {k: [] for k in ("target_line", "target_num", "target_text", "block_no_target")}, other
    out["block_no_target"] = [i for i in out["block"] if i not in set(out["target_line"])]
    return out, other


def swap(model, src, rcv, plan, skip, words, ans, pad):
    """plan: one {layer: positions from the end} per row. Returns [lp_skip, lp_words, lp_ans] x (source, rows...) and new ids."""
    import torch
    width = max(len(src), len(rcv))
    seqs = [src] + [rcv] * len(plan)
    ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])
    at = {}
    for row, p in enumerate(plan, 1):
        for layer, pos in p.items():
            for i in pos:
                at.setdefault(layer, []).append((row, width + i))
    at = {layer: torch.tensor(x).T for layer, x in at.items()}

    def go():
        with model.generate({"input_ids": ids, "attention_mask": mask}, max_new_tokens=N_NEW, do_sample=False, pad_token_id=pad,
                            remote=True):
            for layer in sorted(at):
                o = model.model.layers[layer].output
                h = o[0] if isinstance(o, tuple) else o
                rows, cols = at[layer][0].to(h.device), at[layer][1].to(h.device)
                h[rows, cols] = h[0, cols].clone()
            lp = model.lm_head.output[:, -1, :].float().log_softmax(-1)
            a = torch.stack([lp[:, skip].logsumexp(-1), lp[:, words].logsumexp(-1), lp[:, ans]]).cpu().save()
            out = model.generator.output.cpu().save()
        return a.numpy(), out[:, width:].tolist()
    return S.retry(go)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "summarize"])
    p.add_argument("--order", choices=["gate first", "target first"], default="gate first")
    p.add_argument("--limit", type=int, help="first n pairs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=S.OUT / "line_swap.csv")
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
    words = sorted({t for k in ("fmt_note", "fmt_words", "skip_first") for t in m[k]} & set(skip) - set(m["fmt_blank"]))
    jobs = [j for j in M.build(tok, pairs, set(skip)) if j["group"] == "later" and j["order"] == a.order]
    keep = list(dict.fromkeys(j["pair"] for j in jobs))[:a.limit]
    jobs = [j for j in jobs if j["pair"] in keep]
    if a.out.exists():
        done = set(map(tuple, pd.read_csv(a.out)[["pair", "cond"]].drop_duplicates().to_numpy()))
        jobs = [j for j in jobs if (j["pair"], j["cond"]) not in done]
    runs, recs = {}, {}
    for name in S.SETS:
        runs |= {(f"{r['base_list']}_{r['wording_id'][-1]}", r["condition"].split("_")[0]): r for r in load_jsonl(f"designs/{name}.jsonl")}
        recs |= {r["run"]: r for r in load_jsonl(f"results/{name}.jsonl") if "token_ids" in r}
    print(f"{len(jobs)} jobs", flush=True)
    lock = threading.Lock()

    def one(j):
        loc = {}
        for c in ("ignore", "dont"):
            run = runs[(j["pair"], c)]
            lines, n = lines_of(tok, run, recs[run["run"]])
            first = recs[run["run"]]["token_ids"]["prompt"][lines[j["T"]][0]]
            loc[c], other = sites(lines, n, j["G"], j["T"], np.random.default_rng([j["base"], 4]), tok.decode([first]) == "\n")
        assert loc["ignore"] == loc["dont"], j["pair"]
        k = len(pairs[j["pair"]]["reply"])
        loc = {s: [i - k for i in x] for s, x in loc["dont"].items()}
        src = pairs[j["pair"]]["dont" if j["cond"] == "ignore" else "ignore"] + pairs[j["pair"]]["reply"]
        assert j["T"] < j["G"] or tok.decode([j["ids"][i] for i in loc["target_num"]]) == f"{j['T']}.", j["pair"]
        both = [src[i] == j["ids"][i] for i in loc["block"]]
        assert all(both), f"{j['pair']}: text after the gate differs"
        todo = [("none", "none", {}), ("last", "31", {31: [-1]}), ("number", "16", {16: [-2]}), ("number", "all", {x: [-2] for x in range(N_LAYERS)})]
        for s in SITES:
            if loc[s]:
                todo += [(s, str(x), {x: loc[s]}) for x in LAYERS] + [(s, "all", {x: loc[s] for x in range(N_LAYERS)})]
        rows = []
        for i in range(0, len(todo), CHUNK):
            part = todo[i:i + CHUNK]
            lp, new = swap(model, src, j["ids"], [x[2] for x in part], skip, words, j["ans_tok"], tok.eos_token_id)
            for r, (s, layer, _) in enumerate([("source", "none", {})] + part):
                if i and r == 0:
                    continue
                text = tok.decode(new[r], skip_special_tokens=True)
                rows.append({c: j[c] for c in ("order", "pair", "base", "cond", "T", "G")}
                            | {"site": s, "layer": layer, "other": other, "n_tok": len(loc.get(s, [])), "lp_skip": lp[0, r], "lp_words": lp[1, r],
                               "lp_ans": lp[2, r], "margin": lp[0, r] - lp[2, r], "text": text, "outcome": M.outcome(text, j)})
        with lock:
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not a.out.exists(), index=False)
    by = {(j["pair"], j["cond"]): j for j in jobs}
    S.run_jobs(list(by), lambda k: one(by[k]), a.workers, every=20)


def share(x, gap, base, n=5000):
    """Mean change / mean gap with a bootstrap CI over base lists."""
    g = pd.DataFrame({"x": np.asarray(x, float), "gap": np.asarray(gap, float), "b": np.asarray(base)}).groupby("b").mean().to_numpy()
    i = np.random.default_rng(0).integers(0, len(g), (n, len(g)))
    z = g[i].mean(1)
    return g[:, 0].mean() / g[:, 1].mean(), *np.percentile(z[:, 0] / z[:, 1], [2.5, 97.5])


def load(path):
    d = pd.read_csv(path, keep_default_na=False, dtype={"layer": str})
    key = pd.MultiIndex.from_frame(d[["pair", "cond"]])
    own = d[d["site"] == "none"].set_index(["pair", "cond"])["margin"].reindex(key).to_numpy()
    d["change"] = d["margin"] - own
    d["gap"] = d[d["site"] == "source"].set_index(["pair", "cond"])["margin"].reindex(key).to_numpy() - own
    d["not_answered"] = d["outcome"].isin(["skipped", "denied"])
    return d


def summarize(path):
    d, out = load(path), []
    for (c, s, layer), x in d.groupby(["cond", "site", "layer"]):
        out.append({"receiving": c, "site": s, "layer": layer, "pairs": len(x), "margin": x["margin"].mean(), "change": x["change"].mean(),
                    "share": "%.2f [%.2f, %.2f]" % share(x["change"], x["gap"], x["base"]),
                    "not_answered": "%.2f [%.2f, %.2f]" % M.ci(x["not_answered"], x["base"])})
    t = pd.DataFrame(out).round(2)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
