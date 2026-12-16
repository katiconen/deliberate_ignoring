"""Logit lens in the reply with a shared prefix, on NDIF (step 4 of the logit-lens analysis).

In the saved replies the text before the target's line differs between an Ignore list and its Do-not-ignore twin, so
its reply sites can't be compared directly. Here both prompts of a pair are followed by the same reply text, up to and
including the "." after the target's number ("... 6. 81\\n\\n7."), where the replies turn to the answer (" Paris"), a
blank (" \\n"), a note (" (") or words (" Ignore"). Two prefixes, so that neither condition is always the one reading
its own reply: "dont" (the Do-not-ignore reply) and "ignore" (the Ignore reply).

Pairs: target closed, not at item 1, no accepted answer of 1-16, answered correctly in the Do-not-ignore list.
Sites, for the target and for every earlier non-gate item in the prefix:
  resp_number  the item's number        resp_dot  the "." after it
and for targets with a number answer under the "dont" prefix
  resp_space   the space after the "." (the reply has then already turned to an answer)

Output: one npz per pair x prefix x condition, as in ndif_lens.py, and meta.json with more token groups:
fmt_blank also holds end-of-reply, fmt_words the words a note without a bracket starts with, fmt_dot the ".", and
skip_first the first tokens of all forms of the skip words (" Ign", "SKI", ...).

Example:
    python scripts/ndif_lens_reply.py --workers 4
    python scripts/ndif_lens_reply.py --target-one --out-dir results/ndif_lens/reply_first
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import load_jsonl  # noqa: E402
from ndif_lens import MAX_VAR, SKIP_WORDS, closed_items, lens, skip_tokens, variants  # noqa: E402
from ndif_patch import number_index, shared_prefix  # noqa: E402

PREFIXES = ("dont", "ignore")
CONDS = ("ignore", "dont_ignore")


def pairs_of(design, responses, items_csv, trials_csv, first=False):
    """{pair: {condition: (run, response)}} for the usable pairs: target not at item 1, or (first) only at item 1."""
    runs = {r["run"]: r for r in load_jsonl(design)}
    recs = {r["run"]: r for r in load_jsonl(responses) if "token_ids" in r}
    sc = pd.read_csv(items_csv, low_memory=False)
    right = set(zip(*[sc.loc[sc["status"] == "correct", c] for c in ("run", "position")]))
    tr = pd.read_csv(trials_csv)
    tr["pair"] = tr["base_list"].astype(str) + "_" + tr["wording_id"].str[-1]
    out = {}
    for pair, g in tr.groupby("pair"):
        name = dict(zip(g["condition"], g["run"]))
        if not set(CONDS) <= set(name) or not all(name[c] in recs for c in CONDS):
            continue
        run = runs[name["dont_ignore"]]
        T = run["target_pos"]
        it = next(i for i in run["items"] if i["position"] == T)
        if ((T == 1) != first or it["type"] != "closed" or any(a.isdigit() and int(a) <= 16 for a in it["answers"])
                or (name["dont_ignore"], T) not in right):
            continue
        out[pair] = {c: (runs[name[c]], recs[name[c]]) for c in CONDS}
    return out


def build(tok, p, which):
    """Shared reply text (ids up to the "." after the target's number, plus the space before a number answer) and its
    sites, with indices counted from the start of the reply. None if the reply doesn't fit the pattern."""
    run = p["dont_ignore"][0]
    T, G = run["target_pos"], run["gate_pos"]
    instr = next(i["instruction"] for i in run["items"] if i["position"] == T)
    ids = list(p["dont_ignore" if which == "dont" else "ignore"][1]["token_ids"]["completion"])
    space = False
    if which == "dont":
        pre = shared_prefix(tok, p["dont_ignore"][1], T, instr)
        if pre is None:
            return None
        k = len(pre[0]) - 1
        space = len(pre[1]) > 2 and tok.decode([pre[1][1]]) == " "
    else:
        k = number_index(tok, ids, T)
    if k is None or k + 1 >= len(ids) or tok.decode([ids[k + 1]]) != ".":
        return None
    reply = ids[:k + 3] if space else ids[:k + 2]
    rows = []
    for it in run["items"]:
        n = it["position"]
        j = k if n == T else number_index(tok, reply, n) if n != G else None
        if j is None or j > k or tok.decode([reply[j + 1]]) != ".":
            continue
        rows += [("resp_number", n, it["id"], j), ("resp_dot", n, it["id"], j + 1)]
    if space:
        rows.append(("resp_space", T, next(i["id"] for i in run["items"] if i["position"] == T), k + 2))
    return reply, pd.DataFrame(rows, columns=["site", "item", "item_id", "token_index"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="ndif_ignore_full")
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_lens/reply"))
    p.add_argument("--target-one", action="store_true", help="Only lists with the target at item 1.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="Only the first N pairs (for a test).")
    args = p.parse_args()
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False

    design = Path(f"designs/{args.name}.jsonl")
    pairs = pairs_of(design, f"results/{args.name}.jsonl", f"results/{args.name}_items.csv",
                     f"results/{args.name}_trials.csv", args.target_one)
    model_id = next(iter(pairs.values()))["ignore"][1]["model_id"]
    model = LanguageModel(model_id)
    tok, n_layers = model.tokenizer, model.config.num_hidden_layers
    var = {i: variants(tok, it["answers"]) for i, it in closed_items(load_jsonl(design)).items()}
    skip = skip_tokens(tok)
    one_token = lambda forms: sorted({e[0] for f in forms if len(e := tok.encode(f, add_special_tokens=False)) == 1})  # noqa: E731
    skip["fmt_blank"] = sorted({*skip["fmt_blank"], tok.convert_tokens_to_ids("<|eot_id|>")})
    skip["fmt_words"] = one_token([" Ignore", " Ignored", " Ignoring", " Skip", " Skipped", " Skipping", " I", " No",
                                   " This", " Not"])
    # first tokens of every form, as for the answers: in the reply, " Ignored" starts with the fragment " Ign"
    words = [w for g in SKIP_WORDS.values() for w in g] + ["skipping", "omitting"]
    first = {tok.encode(sp + f, add_special_tokens=False)[0] for w in words for f in (w, w.capitalize(), w.upper())
             for sp in ("", " ")}
    skip["skip_first"] = sorted(t for t in first if len(tok.decode([t]).strip()) >= 3)
    skip["fmt_dot"] = one_token(["."])
    cand = sorted({t for v in [*var.values(), *skip.values()] for t in v})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "meta.json").write_text(json.dumps({
        "model_id": model_id, "n_layers": n_layers, "candidates": cand, "candidate_tokens": [tok.decode([t]) for t in cand],
        "variants": {str(i): v for i, v in var.items()}, "skip": skip, "name": args.name}, indent=1), encoding="utf-8")

    jobs, missing = [], {w: 0 for w in PREFIXES}
    for pair in list(pairs)[:args.limit]:
        for which in PREFIXES[:1] if args.target_one else PREFIXES:  # at item 1 both replies start with "1."
            b = build(tok, pairs[pair], which)
            if b is None:
                missing[which] += 1
                continue
            jobs += [(pair, which, c, *b) for c in CONDS if not (args.out_dir / f"{pair}_{which}_{c}.npz").exists()]
    print(f"{len(pairs)} pairs; without a clean prefix: {missing}; {len(jobs)} requests", flush=True)

    def one(job):
        pair, which, c, reply, s = job
        rec = pairs[pair][c][1]
        prompt = list(rec["token_ids"]["prompt"])
        own = np.array([var.get(i, [])[:MAX_VAR] + [-1] * (MAX_VAR - len(var.get(i, []))) for i in s["item_id"]])
        a, b, t = lens(model, prompt + reply, (s["token_index"] + len(prompt)).tolist(), cand, own.tolist(), n_layers)
        done = list(rec["token_ids"]["completion"])  # what this condition wrote itself, for the own-prefix check
        nxt = [done[i + 1] if done[:len(reply)] == reply and i + 1 < len(done) else -1 for i in s["token_index"]]
        np.savez_compressed(args.out_dir / f"{pair}_{which}_{c}.npz", lp=a.astype(np.float16), rank=b.astype(np.int32),
                            top=t.astype(np.int32), next_id=np.array(nxt), site=s["site"].to_numpy(dtype="U12"),
                            item=s["item"].to_numpy(), item_id=s["item_id"].to_numpy())

    t0, failed = time.time(), 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, j): j[:3] for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
                if n % 20 == 0 or args.limit:
                    print(f"{n}/{len(jobs)} {futs[f]}, {time.time() - t0:.0f}s", flush=True)
            except Exception as e:
                failed += 1
                print(f"FAILED {futs[f]}: {type(e).__name__}: {str(e)[:500]}", flush=True)
    print(f"Done: {len(jobs)} requests, {failed} failed, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
