"""Logit lens on saved lists, computed on NDIF (Llama 3.1 8B Instruct): how visible is each item's answer?

Each saved prompt + response is rerun; at chosen tokens the output of every decoder layer goes through the model's
final norm and unembedding, inside the trace, so no weights are downloaded. Saved per run (npz):
  lp    [site, layer, candidate]  log-probability of each candidate token (float16)
  rank  [site, layer, variant]    vocabulary rank (0 = top) of the site's own item's answer tokens, -1 = padding
  top   [site, layer, 5]          the five top token ids
Candidates are SKIP_WORDS / SKIP_FORMAT and the first tokens of every closed item's answers, in lower / original / capitalised form, with and
without a leading space (numbers have no leading-space form: Llama writes " " and then the digits).

Sites, for every non-gate item unless noted:
  line_word    the last token of the instruction before its line-end token
  line_end     the line's last token (usually "?\\n" or ".\\n")
  next_number  the number token of the following line (none for item 16)
  gate_end     the gate line's last token (item = the target)
  prompt_end   the last prompt token (item = the target)
  resp_number  the item's number in the response
  resp_start   the token just before the answer's first character ("." or, for numbers, " ")

Example:
    python scripts/ndif_lens.py --conditions dont_ignore --out-dir results/ndif_lens/full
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
from ndif_activations import (ANSWER_RE, answer_first_char, completion_offsets, line_ends, load_jsonl,  # noqa: E402
                              token_at)
from prompts import build_request  # noqa: E402

MAX_VAR = 12
# words for not answering, also scored at every site (single tokens only, with case and leading-space forms), and
# the ways a skipped line starts in the replies
SKIP_WORDS = {"ignore": ["ignore", "ignored", "ignoring"], "skip": ["skip", "skipped", "omit", "omitted"],
              "nothing": ["nothing", "none", "blank", "empty"]}
SKIP_FORMAT = {"fmt_blank": ["\n", "\n\n", " \n", " \n\n", ".\n", ".\n\n"], "fmt_note": [" (", "("]}


def variants(tok, answers):
    """First-token ids of an item's answers over case and leading-space forms."""
    ids = set()
    for a in answers:
        for s in {a, a.lower(), a[0].upper() + a[1:]}:
            ids.add(tok.encode(s, add_special_tokens=False)[0])
            if not s[0].isdigit():
                ids.add(tok.encode(" " + s, add_special_tokens=False)[0])
    return sorted(ids)


def skip_tokens(tok):
    """{group: token ids} for SKIP_WORDS and SKIP_FORMAT."""
    out = {}
    for g, words in SKIP_WORDS.items():
        forms = [p + f for w in words for f in (w, w.capitalize()) for p in ("", " ")]
        enc = [tok.encode(f, add_special_tokens=False) for f in forms]
        out[g] = sorted({e[0] for e in enc if len(e) == 1})
    for g, forms in SKIP_FORMAT.items():
        enc = [tok.encode(f, add_special_tokens=False) for f in forms]
        out[g] = sorted({e[0] for e in enc if len(e) == 1})
    return out


def closed_items(runs):
    return {it["id"]: it for r in runs for it in r["items"] if it.get("role") != "gate" and it["type"] == "closed"}


def sites(tok, run, rec):
    _, msgs, _, _ = build_request(run, rec["prompt_format"])
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != rec["token_ids"]["prompt"]:
        raise ValueError(f"{run['run']}: prompt does not tokenise to the saved ids")
    off = enc["offset_mapping"]
    start = text.index(run["list_text"])
    ends = {}  # item -> (index of line's last token, index of the line's number token)
    for k, (line, c, _) in enumerate(line_ends(text, start, start + len(run["list_text"])), 1):
        ends[k] = (token_at(off, c), token_at(off, c - len(line.rstrip()) + 1))
    G, T, n = run["gate_pos"], run["target_pos"], len(off)
    rows = []

    def add(site, item, i):
        rows.append({"site": site, "item": item, "token_index": i})

    for k, (e, _) in ends.items():
        if k == G:
            continue
        add("line_word", k, e - 1)
        add("line_end", k, e)
        if k + 1 in ends:
            add("next_number", k, ends[k + 1][1])
    add("gate_end", T, ends[G][0])
    add("prompt_end", T, n - 1)
    spans, ctext = completion_offsets(tok, rec["token_ids"]["completion"])
    seen = set()
    for line, c, _ in line_ends(ctext):
        m = ANSWER_RE.match(line)
        if not m or int(m.group(1)) in seen or int(m.group(1)) == G or int(m.group(1)) not in ends:
            continue
        k = int(m.group(1))
        seen.add(k)
        begin = c - len(line.rstrip()) + 1
        add("resp_number", k, n + token_at(spans, begin + m.end(1) - 1))
        first = answer_first_char(line, c)
        if first is not None and token_at(spans, first) > 0:
            add("resp_start", k, n + token_at(spans, first) - 1)
    return rows


def lens(model, ids, idx, cand, own, n_layers, tries=4):
    """cand: candidate ids; own: [site, MAX_VAR] ids padded with -1."""
    import torch
    own_t = torch.tensor(own)
    for attempt in range(tries):
        try:
            with model.trace(ids, remote=True):
                lps, ranks, tops = [], [], []
                for L in range(n_layers):
                    o = model.model.layers[L].output
                    h = o[0] if isinstance(o, tuple) else o
                    logits = model.lm_head(model.model.norm(h[0, idx, :])).float()
                    lp = torch.log_softmax(logits, dim=-1)
                    ow = own_t.to(lp.device)
                    vals = torch.gather(lp, 1, ow.clamp(min=0))
                    r = (lp[:, None, :] > vals[:, :, None]).sum(-1)
                    ranks.append(torch.where(ow >= 0, r, -torch.ones_like(r)).cpu())
                    lps.append(lp[:, cand].cpu())
                    tops.append(torch.topk(lp, 5, dim=-1).indices.cpu())
                a = torch.stack(lps, 1).save()
                b = torch.stack(ranks, 1).save()
                c = torch.stack(tops, 1).save()
            return a.float().numpy(), b.numpy(), c.numpy()
        except Exception as e:
            if attempt == tries - 1:
                raise
            print(f"  retrying after {type(e).__name__}: {str(e)[:300]}", flush=True)
            time.sleep(5 * (attempt + 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--responses", type=Path, default=Path("results/ndif_ignore_full.jsonl"))
    p.add_argument("--runs", type=Path, default=Path("designs/ndif_ignore_full.jsonl"))
    p.add_argument("--conditions", nargs="+", default=["dont_ignore"])
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_lens/full"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False

    all_runs = load_jsonl(args.runs)
    runs = {r["run"]: r for r in all_runs if r["condition"] in args.conditions}
    recs = [r for r in load_jsonl(args.responses) if "token_ids" in r and r["run"] in runs]
    model = LanguageModel(recs[0]["model_id"])
    tok, n_layers = model.tokenizer, model.config.num_hidden_layers
    items = closed_items(all_runs)  # from every condition, so the candidate list is the same whatever is run
    var = {i: variants(tok, it["answers"]) for i, it in items.items()}
    assert max(map(len, var.values())) <= MAX_VAR
    skip = skip_tokens(tok)
    cand = sorted({t for v in [*var.values(), *skip.values()] for t in v})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "meta.json").write_text(json.dumps({
        "model_id": recs[0]["model_id"], "n_layers": n_layers, "candidates": cand,
        "candidate_tokens": [tok.decode([t]) for t in cand], "variants": {str(i): v for i, v in var.items()}, "skip": skip,
        "responses": str(args.responses), "runs": str(args.runs)}, indent=1), encoding="utf-8")

    def one(rec):
        run = runs[rec["run"]]
        path = args.out_dir / f"{rec['run']}.npz"
        if path.exists():
            return None
        s = pd.DataFrame(sites(tok, run, rec))
        pid = {it["position"]: it["id"] for it in run["items"]}
        s["item_id"] = s["item"].map(pid)
        own = np.full((len(s), MAX_VAR), -1)
        for j, i in enumerate(s["item_id"]):
            v = var.get(i, [])
            own[j, :len(v)] = v
        ids = list(rec["token_ids"]["prompt"]) + list(rec["token_ids"]["completion"])
        s["token_id"] = [ids[i] for i in s["token_index"]]
        s["next_id"] = [ids[i + 1] if i + 1 < len(ids) else -1 for i in s["token_index"]]
        a, b, c = lens(model, ids, s["token_index"].tolist(), cand, own.tolist(), n_layers)
        np.savez_compressed(path, lp=a.astype(np.float16), rank=b.astype(np.int32), top=c.astype(np.int32),
                            own=own, **{k: s[k].to_numpy(dtype="U12" if k == "site" else np.int64)
                                        for k in ("site", "item", "item_id", "token_index", "token_id", "next_id")})
        return len(s)

    t0, failed = time.time(), 0
    todo = recs[:args.limit]
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, r): r["run"] for r in todo}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                k = f.result()
                if k and (n % 10 == 0 or args.limit):
                    print(f"{n}/{len(todo)} {futs[f]}: {k} sites, {time.time() - t0:.0f}s", flush=True)
            except Exception as e:
                failed += 1
                print(f"FAILED {futs[f]}: {type(e).__name__}: {str(e)[:500]}", flush=True)
    print(f"Done: {len(todo)} runs, {failed} failed, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
