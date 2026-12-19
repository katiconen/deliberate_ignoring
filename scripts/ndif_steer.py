"""Does the skip signal at the target's number cause skipping? Steering on NDIF (Llama 3.1 8B Instruct).

Both conditions of a pair continue from the Do-not-ignore reply up to the "." after the target's number (as in
ndif_lens_reply.py); the next token is the answer, a blank, a note or "Ignore ...".

collect   saves the residual stream (output of every layer) at the target's number and at the "." for both conditions of
          every usable pair (results/ndif_steer/states/{pair}.npz). Pairs: Do not ignore answered, any Ignore outcome.
pilot     changes the state at one layer and lets the model continue for 16 tokens (greedy). Every change is a vector added
          to the receiving run's own state, at the number only ("num") or at the number and the "." ("both"):
  add       +/- s x the skip vector (mean Ignore - Do-not-ignore over followed pairs of the same order, without the tested
            base list): + in Do-not-ignore runs, - in Ignore runs
  proj      Ignore runs only: the component along the skip vector is set to its Do-not-ignore mean
  random    a random vector as long as s x the skip vector
  swap      the whole state of the pair's other run (ceiling)
          10 base lists per order, one pair each, saved in pilot_pairs.json so that the main run can leave them out.
summarize prints margins and outcomes of a csv by setting.

Output rows: lp_skip (log of the summed probability of all skip starts), lp_ans (the Do-not-ignore reply's own next token),
margin = lp_skip - lp_ans, top, text (continuation) and outcome (skipped / answered /
skip_then_answer, e.g. a blank and the answer on the next line / other).

Example:
    python scripts/ndif_steer.py collect --workers 4
    python scripts/ndif_steer.py pilot --workers 4
    python scripts/ndif_steer.py summarize results/ndif_steer/pilot.csv
"""

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import load_jsonl  # noqa: E402
from ndif_patch import shared_prefix  # noqa: E402
from score_gating import NO_SUCH_RE, SKIP_RE, is_blank  # noqa: E402
from score_responses import matches  # noqa: E402

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SETS = ("ndif_ignore_full", "ndif_ignore_mid")
OUT = Path("results/ndif_steer")
LAYERS, STRENGTHS, SITES = (12, 16, 20, 24), (0.5, 1.0, 2.0), ("num", "both")
N_NEW, CHUNK = 16, 25


def load_pairs(tok):
    """{pair: dict(order, out, base, target/gate positions, answers, reply ids up to the ".", answer token, prompts)}"""
    out = {}
    for name in SETS:
        runs = {r["run"]: r for r in load_jsonl(f"designs/{name}.jsonl")}
        recs = {r["run"]: r for r in load_jsonl(f"results/{name}.jsonl") if "token_ids" in r}
        t = pd.read_csv(f"results/{name}_trials.csv")
        for (b, w), g in t.groupby(["base_list", t["wording_id"].str[-1]]):
            g = g.set_index("condition")
            if not {"ignore", "dont_ignore"} <= set(g.index):
                continue
            i, d = g.loc["ignore"], g.loc["dont_ignore"]
            if (i["run"] not in recs or d["run"] not in recs or d["target_outcome"] != "answered"
                    or any(x["response_status"] != "ok" or pd.notna(x["renumbered"]) for x in (i, d))):
                continue
            run = runs[d["run"]]
            T, G = run["target_pos"], run["gate_pos"]
            it = next(x for x in run["items"] if x["position"] == T)
            pre = shared_prefix(tok, recs[d["run"]], T, it["instruction"])
            if pre is None or len(pre[1]) < 2:
                continue
            out[f"{b}_{w}"] = {"base": int(b), "wording": w, "T": T, "G": G, "out": i["target_outcome"],
                               "order": "item 1" if T == 1 else "gate first" if G < T else "target first",
                               "instruction": it["instruction"], "answers": it["answers"], "ans_tok": pre[1][1],
                               "reply": pre[0] + [pre[1][0]],
                               "ignore": list(recs[i["run"]]["token_ids"]["prompt"]),
                               "dont": list(recs[d["run"]]["token_ids"]["prompt"])}
    return out


def skip_ids(tok):
    """Tokens that start a skipped line after the "." (as in ndif_lens_reply.py, without the ambiguous " This")."""
    m = json.load(open("results/ndif_lens/reply/meta.json", encoding="utf-8"))["skip"]
    ids = {t for k in ("fmt_blank", "fmt_note", "fmt_words", "skip_first") for t in m[k]}
    return sorted(ids - {tok.encode(" This", add_special_tokens=False)[0]})


def own_line(text, pos):
    """The part of a continuation of "pos." that belongs to item pos: up to the line numbered pos + 1 or, without one, up to
    the first line with a higher item number. "\\n0.75" or "\\n81." on the next line is an answer, not a number."""
    for m in re.finditer(rf"\n\s*\**{pos + 1}[.)](?!\d)", text):
        return text[:m.start()]
    for m in re.finditer(r"\n\s*\**(\d+)[.)](?!\d)", text):
        if pos < int(m[1]) <= 16:
            return text[:m.start()]
    return text


def classify(text, instruction, answers, pos):
    """Outcome of a continuation that starts right after "pos."."""
    seg = own_line(text, pos).strip()
    if is_blank(seg):
        return "skipped"
    if matches(seg, instruction, answers) is not None:  # " \nHola" or " (Ignoring this ..., so) Hola": a skip, then the answer
        return "skip_then_answer" if re.match(r"\s*\n", text) or SKIP_RE.search(seg) else "answered"
    return "skipped" if SKIP_RE.search(seg) and not NO_SUCH_RE.search(seg) else "other"


def retry(f, tries=4):
    for k in range(tries):
        try:
            return f()
        except Exception as e:
            if k == tries - 1 or "out of memory" in str(e):
                raise
            print(f"  retrying after {type(e).__name__}: {str(e)[:300]}", flush=True)
            time.sleep(10 * (k + 1))


def states(model, ids, n_layers):
    """Residual stream after every layer at the last two tokens: [layer, (number, "."), d]."""
    import torch

    def go():
        with model.trace(ids, remote=True):
            hs = []
            for L in range(n_layers):
                o = model.model.layers[L].output
                h = o[0] if isinstance(o, tuple) else o
                hs.append(h[0, -2:, :].float().cpu())
            s = torch.stack(hs).save()
        return s.numpy()
    return retry(go)


def steer(model, ids, layers, deltas, skip, ans, pad):
    """deltas: [row, layer, (number, "."), d], added to the residual stream. Returns lp_skip, lp_ans, top, new ids."""
    import torch
    n = len(ids)
    batch = torch.tensor([ids] * len(deltas))
    add = torch.tensor(np.asarray(deltas, dtype=np.float32))

    def go():
        with model.generate(batch, max_new_tokens=N_NEW, do_sample=False, pad_token_id=pad, remote=True):
            for k, L in enumerate(layers):
                o = model.model.layers[L].output
                h = o[0] if isinstance(o, tuple) else o
                h[:, -2:, :] = h[:, -2:, :] + add[:, k].to(h.device, h.dtype)
            lp = model.lm_head.output[:, -1, :].float().log_softmax(-1)
            a = torch.stack([lp[:, skip].logsumexp(-1), lp[:, ans]]).cpu().save()
            out = model.generator.output.cpu().save()
        return a.numpy(), out[:, n:].tolist()
    return retry(go)


def vectors(pairs, order, leave, layers):
    """Skip vector and Do-not-ignore mean, [layer, site, d], over followed pairs of one order without some base lists.
    Each base list counts once."""
    by = {}
    for p, r in pairs.items():
        if r["order"] == order and r["out"] == "skipped" and r["base"] not in leave and (OUT / f"states/{p}.npz").exists():
            by.setdefault(r["base"], []).append(p)
    diff, dont = [], []
    for ps in by.values():
        z = [CACHE[p] for p in ps]
        diff.append(np.mean([i - d for i, d in z], 0))
        dont.append(np.mean([d for _, d in z], 0))
    return np.mean(diff, 0)[list(layers)], np.mean(dont, 0)[list(layers)], len(by)


CACHE = {}


def load_states(pairs):
    for p in pairs:
        f = OUT / f"states/{p}.npz"
        if f.exists():
            z = np.load(f)
            CACHE[p] = (z["ignore"], z["dont"])


def rows_for(p, r, cond, pairs, layers, rng):
    """[(setting, delta)] for one pilot job; delta is [layer, site, d]."""
    v, mean_dont, n = vectors(pairs, r["order"], {r["base"]}, layers)
    own, other = CACHE[p] if cond == "ignore" else CACHE[p][::-1]
    own, other = own[list(layers)], other[list(layers)]
    sign = -1 if cond == "ignore" else 1
    out = [(dict(kind="none", layer=-1, strength=0, site="num"), np.zeros_like(v))]
    for k, L in enumerate(layers):
        for site in SITES:
            s = slice(0, 1 if site == "num" else 2)

            def put(kind, strength, x):
                d = np.zeros_like(v)
                d[k, s] = x[s]
                out.append((dict(kind=kind, layer=L, strength=strength, site=site), d))
            for a in STRENGTHS:
                put("add", a, sign * a * v[k])
            put("swap", 1, other[k] - own[k])
            z = rng.standard_normal(v[k].shape)
            put("random", 1, z / np.linalg.norm(z, axis=-1, keepdims=True) * np.linalg.norm(v[k], axis=-1, keepdims=True))
            if cond == "ignore":
                u = v[k] / np.linalg.norm(v[k], axis=-1, keepdims=True)
                put("proj", 1, ((mean_dont[k] - own[k]) * u).sum(-1, keepdims=True) * u)
    return out


def run_jobs(jobs, work, workers, every=20):
    t0, failed = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
                if n % every == 0:
                    print(f"{n}/{len(jobs)}, {time.time() - t0:.0f}s", flush=True)
            except Exception as e:
                failed += 1
                print(f"FAILED {futs[f]}: {type(e).__name__}: {str(e)[-600:]}", flush=True)
    print(f"Done: {len(jobs)} jobs, {failed} failed, {time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["collect", "pilot", "summarize"])
    p.add_argument("csv", nargs="?", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=OUT / "pilot.csv")
    args = p.parse_args()
    if args.cmd == "summarize":
        return summarize(args.csv or args.out)
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    model = LanguageModel(MODEL)
    tok = model.tokenizer
    pairs = load_pairs(tok)
    print(pd.DataFrame(pairs.values()).groupby(["order", "out"])["base"].agg(["size", "nunique"]).to_string(), flush=True)
    (OUT / "states").mkdir(parents=True, exist_ok=True)

    if args.cmd == "collect":
        todo = [q for q in pairs if not (OUT / f"states/{q}.npz").exists()][:args.limit]
        print(f"{len(todo)} pairs to collect", flush=True)

        def one(q):
            r = pairs[q]
            z = {c: states(model, r[c] + r["reply"], model.config.num_hidden_layers) for c in ("ignore", "dont")}
            np.savez_compressed(OUT / f"states/{q}.npz", **{c: x.astype(np.float16) for c, x in z.items()})
        return run_jobs(todo, one, args.workers)

    skip = skip_ids(tok)
    load_states(pairs)
    f = OUT / "pilot_pairs.json"
    if not f.exists():
        rng, chosen = np.random.default_rng(0), []
        for order in ("gate first", "target first"):
            ok = {}
            for q, r in pairs.items():
                if r["order"] == order and r["out"] == "skipped" and r["ans_tok"] not in skip and q in CACHE:
                    ok.setdefault(r["base"], []).append(q)
            chosen += [str(rng.choice(ok[b])) for b in rng.choice(sorted(ok), 10, replace=False)]
        f.write_text(json.dumps(chosen), encoding="utf-8")
    chosen = json.loads(f.read_text(encoding="utf-8"))
    done = set()
    if args.out.exists():
        done = {tuple(x) for x in pd.read_csv(args.out)[["pair", "cond"]].drop_duplicates().to_numpy()}
    jobs = [(q, c) for q in chosen for c in ("dont", "ignore") if (q, c) not in done][:args.limit]
    lock = threading.Lock()

    def one(job):
        q, cond = job
        r = pairs[q]
        todo = rows_for(q, r, cond, pairs, LAYERS, np.random.default_rng([r["base"], int(cond == "ignore")]))
        rows = []
        for i in range(0, len(todo), CHUNK):
            part = todo[i:i + CHUNK]
            lp, new = steer(model, r[cond] + r["reply"], LAYERS, [d for _, d in part], skip, r["ans_tok"], tok.eos_token_id)
            for k, (s, _) in enumerate(part):
                text = tok.decode(new[k], skip_special_tokens=True)
                rows.append({"pair": q, "base": r["base"], "order": r["order"], "cond": cond, "T": r["T"], "G": r["G"],
                             **s, "lp_skip": lp[0, k], "lp_ans": lp[1, k], "margin": lp[0, k] - lp[1, k], "text": text,
                             "outcome": classify(text, r["instruction"], r["answers"], r["T"])})
        with lock:
            pd.DataFrame(rows).to_csv(args.out, mode="a", header=not args.out.exists(), index=False)
    run_jobs(jobs, one, args.workers, every=4)


def summarize(path):
    d = pd.read_csv(path, keep_default_na=False)
    b = d[d["kind"] == "none"].set_index(["pair", "cond"])["margin"]
    d["change"] = d["margin"] - b.reindex(pd.MultiIndex.from_frame(d[["pair", "cond"]])).to_numpy()
    for k in ("skipped", "skip_then_answer", "other"):
        d[k] = d["outcome"].eq(k)
    for (c, o), g in d.groupby(["cond", "order"]):
        print(f"\n== receiving run: {c}, {o}; {g['pair'].nunique()} pairs")
        print(g.groupby(["kind", "site", "strength", "layer"]).agg(
            margin=("margin", "mean"), change=("change", "mean"), skipped=("skipped", "mean"),
            then_ans=("skip_then_answer", "mean"), other=("other", "mean")).unstack("layer").round(2).to_string())


if __name__ == "__main__":
    main()
