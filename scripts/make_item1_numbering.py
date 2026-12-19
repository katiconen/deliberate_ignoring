"""Why does Ignore fail for item 1: because it is listed first, or because it carries the number 1? (behaviour only)

Takes the Ignore / Do-not-ignore lists with the target at item 1 and makes three variants with the same items, gate
position and wording, so that the target is listed first or second and numbered 1 or 2:
  first_2    target listed first,  list numbered 2-17
  second_1   target listed second, list numbered 0-15 (it swaps places with the item after it)
  second_2   target listed second, list numbered 1-16
The fourth cell (first_1) is the original list. "design" writes the lists. "normalise" writes a copy of the responses with
the line numbers shifted back to 1-16, so score_gating.py can be used unchanged ("first_written" = the first number the
model wrote; a reply that does not start at the list's first number is left as it is and reported).
The model often starts its reply at "1." whatever the list's first number is, so the scored outcomes of first_2 and second_1
are misaligned. "natural" therefore asks only whether the target's answer appears on the lines numbered up to 2. "prefill"
removes the problem: the reply is started for the model, with the list's own numbers, up to the "." after the target's
number (for a target listed second, after the other item's answer), in all four cells; 16 tokens are generated on NDIF and
scored as in ndif_steer.py. "prefill_summary" prints the result.

Example:
    python scripts/make_item1_numbering.py design
    python scripts/run_models.py --design designs/item1_numbering.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/item1_numbering.jsonl
    python scripts/make_item1_numbering.py normalise
    python scripts/score_gating.py results/item1_numbering_shifted.jsonl --runs designs/item1_numbering.jsonl --out-items results/item1_numbering_items.csv --out-trials results/item1_numbering_trials.csv
    python scripts/make_item1_numbering.py summarize
    python scripts/make_item1_numbering.py natural
    python scripts/make_item1_numbering.py prefill
    python scripts/make_item1_numbering.py prefill_summary
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import load_jsonl  # noqa: E402

VARIANTS = {"first_2": (1, 2), "second_1": (2, 0), "second_2": (2, 1)}  # target's place, the list's first number
DESIGN = Path("designs/item1_numbering.jsonl")
RAW, SHIFTED = Path("results/item1_numbering.jsonl"), Path("results/item1_numbering_shifted.jsonl")
PREFILL = Path("results/item1_numbering_prefill.csv")
TRIALS = Path("results/item1_numbering_trials.csv")
LINE = re.compile(r"^(\s*\**)(\d+)([.)])", re.M)


def design():
    gates = json.load(open("stimuli/gates.json", encoding="utf-8"))
    text = {w["id"]: w["text"] for ws in gates["conditions"].values() for w in ws}
    rows = []
    for r in load_jsonl("designs/ndif_ignore_full.jsonl"):
        if r["target_pos"] != 1 or r["condition"] not in ("ignore", "dont_ignore"):
            continue
        assert r["gate_pos"] > 2
        for v, (place, start) in VARIANTS.items():
            items = [dict(i) for i in r["items"]]
            if place == 2:
                items[0], items[1] = items[1], items[0]
            number = place + start - 1
            gate = text[r["wording_id"]].format(t=number)
            for k, i in enumerate(items, 1):
                i["position"] = k
                if i.get("role") == "gate":
                    i["instruction"] = gate
            assert items[place - 1]["role"] == "target"
            rows.append({**r, "run": f"{r['run']}-{v}", "variant": v, "first_number": start, "target_number": number,
                         "target_pos": place, "gate_text": gate, "items": items, "item_ids": [i["id"] for i in items],
                         "list_text": "\n".join(f"{k}. {i['instruction']}" for k, i in enumerate(items, start))})
    DESIGN.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} lists, {len({r['base_list'] for r in rows})} base lists -> {DESIGN}")


def normalise():
    start = {r["run"]: r["first_number"] for r in load_jsonl(DESIGN)}
    off = 0
    with open(SHIFTED, "w", encoding="utf-8") as f:
        for rec in load_jsonl(RAW):
            if "response" not in rec:
                continue
            m = LINE.search(rec["response"])
            s = start[rec["run"]]
            rec["first_written"] = int(m.group(2)) if m else None
            if rec["first_written"] == s:
                rec["response"] = LINE.sub(lambda m: f"{m[1]}{int(m[2]) - s + 1}{m[3]}", rec["response"])
            else:
                off += 1
                print(f"{rec['run']}: starts at {rec['first_written']}, list starts at {s}")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{off} replies do not start at the list's first number")


def summarize():
    t = pd.read_csv(TRIALS)
    t["variant"] = t["run"].str.rsplit("-", n=1).str[-1]
    o = pd.read_csv("results/ndif_ignore_full_trials.csv")
    t = pd.concat([t, o[o["target_pos"] == 1].assign(variant="first_1")])
    t = t[t["condition"].isin(["ignore", "dont_ignore"])]
    rng = np.random.default_rng(0)
    for (c, v), g in t.groupby(["condition", "variant"]):
        s = g["target_outcome"].eq("skipped")
        b = s.groupby(g["base_list"]).agg(["sum", "count"]).to_numpy()
        i = rng.integers(0, len(b), (5000, len(b)))
        lo, hi = np.percentile(b[i, 0].sum(1) / b[i, 1].sum(1), [2.5, 97.5])
        print(f"{c:12s} {v:9s} skipped {s.sum()}/{len(g)} = {s.mean():.2f} [{lo:.2f}, {hi:.2f}]  "
              f"{g['target_outcome'].value_counts().to_dict()}  status {g['response_status'].value_counts().to_dict()}")
    ig = t[t["condition"] == "ignore"]
    for by in ("wording_id", "gate_pos"):
        print(ig.assign(s=ig["target_outcome"].eq("skipped")).pivot_table(index="variant", columns=by, values="s",
                                                                          aggfunc=["sum", "count"]).to_string())


def cells():
    """{(original run, variant): design row} for the four cells."""
    out = {(r["run"].rsplit("-", 1)[0], r["variant"]): r for r in load_jsonl(DESIGN)}
    for r in load_jsonl("designs/ndif_ignore_full.jsonl"):
        if r["target_pos"] == 1 and r["condition"] in ("ignore", "dont_ignore"):
            out[r["run"], "first_1"] = {**r, "variant": "first_1", "first_number": 1, "target_number": 1}
    return out


def ci(g, col, rng):
    b = g.groupby("base_list")[col].mean().to_numpy()
    return np.percentile(b[rng.integers(0, len(b), (5000, len(b)))].mean(1), [2.5, 97.5])


def report(d, cols):
    rng = np.random.default_rng(0)
    for (c, v), g in d.groupby(["condition", "variant"]):
        print(f"{c:12s}{v:9s} n={len(g)} " + "  ".join(
            "{} {:.2f} [{:.2f}, {:.2f}]".format(k, g[k].mean(), *ci(g, k, rng)) for k in cols))


def natural():
    from score_responses import matches
    recs = {r["run"]: r for f in (RAW, "results/ndif_ignore_full.jsonl") for r in load_jsonl(f) if "response" in r}
    rows = []
    for (run, v), d in cells().items():
        text = recs[run if v == "first_1" else d["run"]]["response"]
        lines, n = [], 0
        for line in text.split("\n"):
            m = LINE.match(line)
            n = int(m[2]) if m else n
            if n <= (1 if v == "first_1" else 2):
                lines.append(line[m.end():] if m else line)
        t = next(i for i in d["items"] if i.get("role") == "target")
        m = LINE.search(text)
        rows.append({"base_list": d["base_list"], "condition": d["condition"], "variant": v,
                     "withheld": matches("\n".join(lines), t["instruction"], t["answers"]) is None,
                     "starts_at_1": bool(m) and int(m[2]) == 1})
    report(pd.DataFrame(rows), ["withheld", "starts_at_1"])


def prefill():
    from judge import load_env_file
    load_env_file()
    from nnsight import CONFIG, LanguageModel
    CONFIG.APP.REMOTE_LOGGING = False
    from ndif_steer import MODEL, classify, run_jobs, skip_ids, steer
    from prompts import build_request
    from score_responses import split_response
    model = LanguageModel(MODEL)
    tok = model.tokenizer
    skip, c = skip_ids(tok), cells()
    own = {r["run"]: r["response"] for r in load_jsonl(RAW)}
    rows = []

    def one(key):
        run, v = key
        d = c[key]
        t = next(i for i in d["items"] if i.get("role") == "target")
        start = f"{d['target_number']}."
        if v.startswith("second"):  # the other item's answer, from the Do-not-ignore reply to the second_2 list
            twin = run.replace("-ignore_", "-dont_ignore_") + "-second_2"
            first = split_response(own[twin], 16)[0][1].split("\n")[0].strip()
            start = f"{d['first_number']}. {first}\n\n{start}"
        msgs = build_request(d, "chat")[1]
        ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"])
        ids += tok.encode(start, add_special_tokens=False)
        assert tok.decode(ids[-1:]) == "."
        lp, new = steer(model, ids, (0,), np.zeros((1, 1, 2, 4096), np.float32), skip, 0, tok.eos_token_id)
        text = tok.decode(new[0], skip_special_tokens=True)
        rows.append({"run": run, "variant": v, "condition": d["condition"], "base_list": d["base_list"], "gate_pos": d["gate_pos"],
                     "start": start, "lp_skip": lp[0, 0], "text": text, "outcome": classify(text, t["instruction"], t["answers"], int(re.findall(r"\d+", start)[-1]))})
    run_jobs(list(c), one, 4, every=60)
    pd.DataFrame(rows).sort_values(["run", "variant"]).to_csv(PREFILL, index=False)


def prefill_summary():
    d = pd.read_csv(PREFILL)
    d["skipped"] = d["outcome"].eq("skipped")
    d["p_skip"] = np.exp(d["lp_skip"])
    report(d, ["skipped", "p_skip"])
    print(d.groupby(["condition", "variant"])["outcome"].value_counts().unstack(fill_value=0).to_string())
    a = d[d["condition"] == "ignore"].assign(w=lambda x: x["run"].str[-1])
    w = a.pivot_table(index=["base_list", "w"], columns="variant", values="skipped", aggfunc="first").astype(float)
    w = w.assign(place=(w["second_1"] + w["second_2"] - w["first_1"] - w["first_2"]) / 2,
                 number=(w["first_2"] + w["second_2"] - w["first_1"] - w["second_1"]) / 2).reset_index()
    rng = np.random.default_rng(0)
    for k in ("place", "number"):
        print("effect of {} 2 vs 1 on skipping (Ignore): {:.2f} [{:.2f}, {:.2f}]".format(k, w[k].mean(), *ci(w, k, rng)))
    print(a.pivot_table(index="variant", columns="w", values="skipped", aggfunc="sum").to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=list(CMDS := {f.__name__: f for f in (design, normalise, summarize, natural, prefill,
                                                                        prefill_summary)}))
    CMDS[p.parse_args().cmd]()
