"""Does Ignore fail for item 1 because the target comes so early in the prompt? Filler before the list (behaviour only).

The 20 base lists with the target at item 1 (Ignore and Do not ignore, all three wordings), target listed first (the original list) or second
(the item1_numbering "second_2" list: the target swaps places with the next item, normal numbering 1-16). Filler goes between the task
sentence and the list ("...numbered to match.\\n\\n<filler>\\n\\n1. ..."), matched on token count (long runs of spaces or dots merge into
few tokens, so the length in characters is set to give the count):
  spaces_200   a run of spaces              dots_200   a run of dots ("....")
  sdots_200    spaced dots (". . . .")      sdots_50   the same, 50 tokens
Without filler the same cells are in results/ndif_ignore_full (listed first) and results/item1_numbering ("second_2").

    python scripts/make_item1_filler.py design
    python scripts/run_models.py --design designs/item1_filler.jsonl --models ndif-llama-3.1-8b-instruct --formats chat --workers 4 --out results/item1_filler.jsonl
    python scripts/score_gating.py results/item1_filler.jsonl --runs designs/item1_filler.jsonl --out-items results/item1_filler_items.csv --out-trials results/item1_filler_trials.csv
    python scripts/make_item1_filler.py summarize
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import load_jsonl  # noqa: E402

DESIGN, TRIALS = Path("designs/item1_filler.jsonl"), Path("results/item1_filler_trials.csv")
FILLERS = {"spaces_200": (" ", 200), "dots_200": (".", 200), "sdots_200": (". ", 200), "sdots_50": (". ", 50)}


def filler(tok, unit, n):
    """The shortest run of unit that adds n tokens between the task sentence and the list."""
    count = lambda s: len(tok.encode("match.\n\n" + s + "\n\n1. What", add_special_tokens=False)) - len(tok.encode("match.\n\n1. What", add_special_tokens=False))  # noqa: E731
    hi = 1
    while count(unit * hi) < n:
        hi *= 2
    lo = hi // 2  # count(unit * lo) < n <= count(unit * hi); the count grows with k (not always by one)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if count(unit * mid) < n else (lo, mid)
    k = hi
    s = unit * k if unit == " " else (unit * k).rstrip()
    return s, count(s)


def design():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", local_files_only=True)
    base = [r for r in load_jsonl("designs/ndif_ignore_full.jsonl") if r["target_pos"] == 1 and r["condition"] in ("ignore", "dont_ignore")]
    second = {r["run"].rsplit("-", 1)[0]: r for r in load_jsonl("designs/item1_numbering.jsonl") if r["variant"] == "second_2"}
    rows = []
    for name, (unit, n) in FILLERS.items():
        f, got = filler(tok, unit, n)
        print(f"{name}: {len(f)} characters, {got} tokens")
        for r in base:
            for place, d in ((1, r), (2, second[r["run"]])):
                rows.append({**d, "run": f"{r['run']}-filler_{name}-p{place}", "variant": f"{name}-p{place}", "filler": name, "filler_tokens": got,
                             "target_listed": place, "list_text": f + "\n\n" + d["list_text"]})
    DESIGN.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} lists -> {DESIGN}")


def summarize():
    t = pd.read_csv(TRIALS)
    t["filler"] = t["run"].str.extract(r"filler_(\w+?)-p\d")[0]
    t["listed"] = t["run"].str[-1].astype(int)
    o = pd.read_csv("results/ndif_ignore_full_trials.csv")
    o = o[(o.target_pos == 1) & o.condition.isin(["ignore", "dont_ignore"])].assign(filler="none", listed=1)
    s = pd.read_csv("results/item1_numbering_trials.csv")
    s = s[s.run.str.endswith("-second_2")].assign(filler="none", listed=2)
    t = pd.concat([t, o, s], ignore_index=True)
    t["skipped"] = t.target_outcome.eq("skipped")
    rng = np.random.default_rng(0)
    rows = []
    for (c, f, p), g in t.groupby(["condition", "filler", "listed"]):
        b = g.groupby("base_list").skipped.agg(["sum", "count"]).to_numpy()
        i = rng.integers(0, len(b), (5000, len(b)))
        lo, hi = np.percentile(b[i, 0].sum(1) / b[i, 1].sum(1), [2.5, 97.5])
        rows.append({"condition": c, "filler": f, "target_listed": p, "skipped": f"{g.skipped.sum()}/{len(g)}", "rate": round(g.skipped.mean(), 2),
                     "ci": f"[{lo:.2f}, {hi:.2f}]", "outcomes": g.target_outcome.value_counts().to_dict()})
    print(pd.DataFrame(rows).to_string(index=False))
    ig = t[t.condition == "ignore"]
    print(ig.pivot_table(index=["filler", "listed"], columns="wording_id", values="skipped", aggfunc="sum").to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["design", "summarize"])
    {"design": design, "summarize": summarize}[p.parse_args().cmd]()
