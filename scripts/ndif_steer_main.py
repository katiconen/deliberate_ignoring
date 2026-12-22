"""Main run of the causal tests 2 and 3 (docs/mechanistic.md, "Plan for the causal tests"): the skip vector at layer 16, on NDIF.

Set-up as in ndif_steer.py (both conditions continue from the Do-not-ignore reply up to the "." after a number); pilot base lists
are left out of the tests. Groups:
  later     target first / gate first, Ignore followed, one pair per base list; Ignore and Do-not-ignore runs
  failed    the same orders, Ignore answered the target, all pairs; Ignore runs
  item1     target at item 1 (Ignore always fails), all pairs; both runs; target-first vector
  other     the later pairs' Do-not-ignore runs at another item (neither target nor gate, answered, closed; on the same side of the
            gate as the target)
  other1    the target-first later pairs' Do-not-ignore runs at item 1, which is not the target there
Settings: add (strength 1, 2; number only or number and "."), to_skip (component along the vector set to the mean of followed
Ignore runs), to_dont (Ignore runs; set to the Do-not-ignore mean), cross (the other order's vector), swap (whole state of the
pair's other run), random (same length as the vector at strength 1, 2).

Commands: run (32 tokens), rescore (outcomes again from the text), harm (whole rest of the reply, 20 later pairs per order; are later items still answered?), summarize.
"""

import argparse
import json
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ndif_steer as S  # noqa: E402
from ndif_activations import load_jsonl  # noqa: E402
from ndif_patch import shared_prefix  # noqa: E402

L = 16
ORDERS = ("target first", "gate first")


def steer(model, ids, deltas, skip, words, ans, pad):
    """As ndif_steer.steer at layer L, but the skip starts that are notes or words (no blank) are also summed apart."""
    import torch
    n, n_new = len(ids), S.N_NEW
    batch = torch.tensor([ids] * len(deltas))
    add = torch.tensor(np.asarray(deltas, dtype=np.float32))

    def go():
        with model.generate(batch, max_new_tokens=n_new, do_sample=False, pad_token_id=pad, remote=True):
            o = model.model.layers[L].output
            h = o[0] if isinstance(o, tuple) else o
            h[:, -2:, :] = h[:, -2:, :] + add.to(h.device, h.dtype)
            lp = model.lm_head.output[:, -1, :].float().log_softmax(-1)
            a = torch.stack([lp[:, skip].logsumexp(-1), lp[:, words].logsumexp(-1), lp[:, ans]]).cpu().save()
            out = model.generator.output.cpu().save()
        return a.numpy(), out[:, n:].tolist()
    return S.retry(go)


DENIED = re.compile(r"\b(this|the) (instruction|question)\b.*\b(missing|incomplete|incorrect|non-existent|not exist|not applicable|empty|unclear)", re.I)


def outcome(text, j):
    """ndif_steer.classify, with "There is no instruction 13." / "This instruction is missing." as its own class."""
    o = S.classify(text, j["instruction"], j["answers"], j["K"])
    seg = S.own_line(text, j["K"])
    return "denied" if o == "other" and (S.NO_SUCH_RE.search(seg) or DENIED.search(seg)) else o


class Vecs:
    """Leave-one-base-out skip vector, Do-not-ignore mean and Ignore mean at layer L: [(number, "."), d]."""

    def __init__(self, pairs):
        self.st, by = {}, {o: {} for o in ORDERS}
        for p, r in pairs.items():
            with np.load(S.OUT / f"states/{p}.npz") as z:
                self.st[p] = {c: z[c][L].astype(np.float64) for c in ("ignore", "dont")}
            if r["order"] in by and r["out"] == "skipped":
                by[r["order"]].setdefault(r["base"], []).append(self.st[p])
        self.m = {o: {b: np.stack([np.mean([s[c] for s in x], 0) for c in ("ignore", "dont")]) for b, x in g.items()}
                  for o, g in by.items()}
        self.sum = {o: sum(g.values()) for o, g in self.m.items()}

    def __call__(self, order, base):
        g = self.m[order]
        ign, dont = (self.sum[order] - g.get(base, 0)) / (len(g) - (base in g))
        return ign - dont, dont, ign


def settings(group, cond, own, other, V, order, base, rng):
    v, dont, ign = V(order, base)
    sign = -1 if cond == "ignore" and group == "later" else 1
    rows = [(dict(kind="none", strength=0, site="num"), np.zeros_like(v))]

    def put(kind, strength, x, n=1):
        d = np.zeros_like(v)
        d[:n] = x[:n]
        rows.append((dict(kind=kind, strength=strength, site="num" if n == 1 else "both"), d))
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    for a in (1, 2):
        put("add", a, sign * a * v)
        put("add", a, sign * a * v, 2)
        z = rng.standard_normal(v.shape)
        put("random", a, a * z / np.linalg.norm(z, axis=-1, keepdims=True) * np.linalg.norm(v, axis=-1, keepdims=True))
    o2 = ORDERS[order == ORDERS[0]]
    put("cross", 1, sign * V(o2, base)[0])
    if own is not None:
        along = lambda goal: ((goal - own) * u).sum(-1, keepdims=True) * u  # noqa: E731
        if sign == 1:
            put("to_skip", 1, along(ign))
        else:
            put("to_dont", 1, along(dont))
        put("swap", 1, other - own)
    return rows


def build(tok, pairs, skip, pilot_only=False):
    """Jobs: dict(group, pair, cond, K, ids, ans_tok, instruction, answers, order of the vector)."""
    pilot_pairs = json.loads((S.OUT / "pilot_pairs.json").read_text(encoding="utf-8"))
    pilot = {pairs[p]["base"] for p in pilot_pairs}
    runs, recs = {}, {}
    for name in S.SETS:
        runs |= {r["run"]: r for r in load_jsonl(f"designs/{name}.jsonl")}
        recs |= {r["run"]: r for r in load_jsonl(f"results/{name}.jsonl") if "token_ids" in r}
    trial = pd.concat([pd.read_csv(f"results/{n}_trials.csv") for n in S.SETS])
    dont_run = {f"{int(b)}_{w[-1]}": q for b, w, c, q in trial[["base_list", "wording_id", "condition", "run"]].to_numpy()
                if c == "dont_ignore"}
    jobs, rng, ok = [], np.random.default_rng(1), {}

    def job(group, p, cond, K, ids, ans, it, order):
        jobs.append(dict(group=group, pair=p, base=pairs[p]["base"], cond=cond, K=K, ids=ids, ans_tok=ans, vec=order,
                         order=pairs[p]["order"], T=pairs[p]["T"], G=pairs[p]["G"], instruction=it["instruction"], answers=it["answers"]))
    for p, r in pairs.items():
        if r["ans_tok"] in skip or (p not in pilot_pairs if pilot_only else r["base"] in pilot):
            continue
        if r["order"] == "item 1" or r["out"] == "answered":
            g = "item1" if r["order"] == "item 1" else "failed"
            for c in ("ignore", "dont") if g == "item1" else ("ignore",):
                job(g, p, c, r["T"], r[c] + r["reply"], r["ans_tok"], r, "target first" if g == "item1" else r["order"])
        elif r["out"] == "skipped":
            ok.setdefault((r["order"], r["base"]), []).append(p)
    for (order, _), ps in sorted(ok.items()):
        p = str(rng.choice(ps))
        r = pairs[p]
        for c in ("ignore", "dont"):
            job("later", p, c, r["T"], r[c] + r["reply"], r["ans_tok"], r, order)
        run, rec = runs[dont_run[p]], recs[dont_run[p]]
        cand = {}
        for it in run["items"]:
            k = it["position"]
            if k in (r["T"], r["G"]) or not it.get("answers") or it.get("type") != "closed":
                continue
            pre = shared_prefix(tok, rec, k, it["instruction"])
            if pre is None or len(pre[1]) < 2 or pre[1][1] in skip:
                continue
            after = tok.decode(rec["token_ids"]["completion"][len(pre[0]) + 1:], skip_special_tokens=True)
            if S.classify(after, it["instruction"], it["answers"], k) == "answered":
                cand[k] = (it, pre)
        side = [k for k in cand if k > 1 and (k > r["G"]) == (r["T"] > r["G"])] or [k for k in cand if k > 1]
        for g, k in [("other", int(rng.choice(side)) if side else None), ("other1", 1 if order == "target first" and 1 in cand else None)]:
            if k:
                it, pre = cand[k]
                job(g, p, "dont", k, r["dont"] + pre[0] + [pre[1][0]], pre[1][1], it, order)
    return jobs


def later_items(text, run, T):
    """Share of the items after the target whose own line holds the answer (gate left out)."""
    parts = re.split(r"(?:^|\n)\s*\**(\d+)[.)]", text)
    seg = {}
    for n, s in zip(parts[1::2], parts[2::2]):
        seg.setdefault(int(n), s)
    it = [x for x in run["items"] if x["position"] > T and x.get("answers") and x.get("type") == "closed"]
    return len(it), sum(S.matches(seg.get(x["position"], ""), x["instruction"], x["answers"]) is not None for x in it)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["plan", "run", "harm", "rescore", "summarize"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-group", type=int, help="first jobs of every group only (smoke test)")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    a.out = a.out or S.OUT / ("harm.csv" if a.cmd == "harm" else "main.csv")
    if a.cmd == "summarize":
        return summarize(a.out)
    if a.cmd == "rescore":
        return rescore(a.out)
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
    pairs = {q: r for q, r in S.load_pairs(tok).items() if (S.OUT / f"states/{q}.npz").exists()}
    skip = S.skip_ids(tok)
    m = json.load(open("results/ndif_lens/reply/meta.json", encoding="utf-8"))["skip"]
    words = sorted({t for k in ("fmt_note", "fmt_words", "skip_first") for t in m[k]} & set(skip) - set(m["fmt_blank"]))
    print("blank starts:", [tok.decode([t]) for t in m["fmt_blank"]], " word starts:", [tok.decode([t]) for t in words])
    jobs = build(tok, pairs, set(skip))
    t = pd.DataFrame(jobs)
    print(t.groupby(["group", "order", "cond"]).agg(jobs=("pair", "size"), bases=("base", "nunique"), K=("K", "mean")).to_string(), flush=True)
    if a.cmd == "plan":
        for g in t["group"].unique():
            j = next(x for x in jobs if x["group"] == g)
            print(g, j["pair"], j["T"], j["G"], j["K"], repr(tok.decode(j["ids"][-25:])), "->", repr(tok.decode([j["ans_tok"]])), j["answers"])
        return
    V = Vecs(pairs)
    if a.cmd == "harm":
        designs = {f"{r['base_list']}_{r['wording_id'][-1]}": r for n in S.SETS for r in load_jsonl(f"designs/{n}.jsonl")
                   if r["condition"] == "dont_ignore"}
        keep = {q for o in ORDERS for q in [j["pair"] for j in jobs if j["group"] == "later" and j["cond"] == "dont" and j["order"] == o
                                            and j["T"] <= 13][:20]}
        jobs = [j for j in jobs if j["group"] == "later" and j["pair"] in keep]
        S.N_NEW = 250
    else:
        S.N_NEW = 32
    if a.per_group:
        jobs = [j for _, g in t.groupby(["group", "order", "cond"]) for j in jobs if j["pair"] in set(g["pair"][:a.per_group])
                and (j["group"], j["order"], j["cond"]) == _]
    if a.out.exists():
        done = {tuple(map(str, x)) for x in pd.read_csv(a.out)[["group", "pair", "cond"]].drop_duplicates().to_numpy()}
        jobs = [j for j in jobs if (j["group"], j["pair"], j["cond"]) not in done]
    print(f"{len(jobs)} jobs", flush=True)
    lock = threading.Lock()

    def one(j):
        own = other = None
        if j["K"] == j["T"]:
            own, other = (V.st[j["pair"]][c] for c in (("ignore", "dont") if j["cond"] == "ignore" else ("dont", "ignore")))
        seed = [j["base"], int(j["pair"][-1]), int(j["cond"] == "ignore"), j["K"]]
        todo = settings(j["group"], j["cond"], own, other, V, j["vec"], j["base"], np.random.default_rng(seed))
        if a.cmd == "harm":
            todo = [(s, d) for s, d in todo if s["site"] == "num" and s["kind"] in ("none", "add", "random", "to_dont")]
        lp, new = steer(model, j["ids"], [d for _, d in todo], skip, words, j["ans_tok"], tok.eos_token_id)
        rows = []
        for k, (s, _) in enumerate(todo):
            text = tok.decode(new[k], skip_special_tokens=True)
            row = {c: j[c] for c in ("group", "order", "pair", "base", "cond", "T", "G", "K")} | s
            row |= {"lp_skip": lp[0, k], "lp_words": lp[1, k], "lp_ans": lp[2, k], "margin": lp[0, k] - lp[2, k],
                    "margin_words": lp[1, k] - lp[2, k], "text": text, "outcome": outcome(text, j)}
            if a.cmd == "harm":
                row["n_later"], row["later_ok"] = later_items(text, designs[j["pair"]], j["T"])
            rows.append(row)
        with lock:
            pd.DataFrame(rows).to_csv(a.out, mode="a", header=not a.out.exists(), index=False)
    S.run_jobs(jobs, one, a.workers, every=25)


def rescore(path):
    """Outcomes again from the saved text (after a change to the classifier)."""
    items = {f"{r['base_list']}_{r['wording_id'][-1]}": {x["position"]: x for x in r["items"]} for n in S.SETS
             for r in load_jsonl(f"designs/{n}.jsonl") if r["condition"] == "dont_ignore"}
    d = pd.read_csv(path, keep_default_na=False)
    k = d["K"] if "K" in d else d["T"]
    new = [outcome(t, {"K": q, **items[p][q]}) for t, p, q in zip(d["text"], d["pair"], k)]
    print(pd.crosstab(d["outcome"], pd.Series(new, name="new")).to_string())
    d["outcome"] = new
    d.to_csv(path, index=False)


def ci(x, base, n=5000):
    """Mean over base lists (pairs of a base list averaged first) and bootstrap 95% CI."""
    m = pd.Series(np.asarray(x, float)).groupby(np.asarray(base)).mean().to_numpy()
    b = m[np.random.default_rng(0).integers(0, len(m), (n, len(m)))].mean(1)
    return m.mean(), *np.percentile(b, [2.5, 97.5])


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    b = d[d["kind"] == "none"].set_index(["group", "pair", "cond"])["margin"]
    d["change"] = d["margin"] - b.reindex(pd.MultiIndex.from_frame(d[["group", "pair", "cond"]])).to_numpy()
    d["change_words"] = d["margin_words"] - d[d["kind"] == "none"].set_index(["group", "pair", "cond"])["margin_words"].reindex(
        pd.MultiIndex.from_frame(d[["group", "pair", "cond"]])).to_numpy()
    harm = "later_ok" in d
    out = []
    for (g, o, c, k, s, a), x in d.groupby(["group", "order", "cond", "kind", "site", "strength"]):
        f = lambda v: "%.2f [%.2f, %.2f]" % ci(v, x["base"])  # noqa: E731
        r = {"group": g, "order": o, "run": c, "kind": k, "site": s, "str": a, "pairs": x["pair"].nunique(), "bases": x["base"].nunique(),
             "margin": round(ci(x["margin"], x["base"])[0], 2), "change": f(x["change"]), "words": round(ci(x["change_words"], x["base"])[0], 2), "skipped": f(x["outcome"].eq("skipped")),
             "n_skip": int(x["outcome"].eq("skipped").sum()), "denied": round(x["outcome"].eq("denied").mean(), 2),
             "skip_then_ans": round(x["outcome"].eq("skip_then_answer").mean(), 2),
             "other": round(x["outcome"].eq("other").mean(), 2)}
        if harm:
            r["later_ok"] = f(x["later_ok"] / x["n_later"])
        out.append(r)
    t = pd.DataFrame(out)
    t.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    for key, x in t.groupby(["group", "order", "run"], sort=False):
        print("\n==", *key, f"({x['pairs'].max()} pairs, {x['bases'].max()} base lists)")
        print(x.drop(columns=["group", "order", "run", "pairs", "bases"]).to_string(index=False))


if __name__ == "__main__":
    main()
