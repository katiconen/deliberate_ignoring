"""Do base Llama models also fail to ignore a target at item 1? (behaviour only, 2026-12-20)

Llama 3.1 8B base cannot read a chat prompt, so both 8B models get the same few-shot completion prompt
("completion_gated" in prompts.py), whose examples show gates being followed (targets at 3-5 only, other
wordings). 8B Instruct on the identical prompt separates instruction tuning from the prompt format.
Lists, Ignore and Do not ignore, all three wordings:
  item1     the 20 base lists with the target at item 1 and a later gate (as in make_item1_numbering.py)
  item2     the same lists with the target swapped to item 2, numbered 1-16 ("second_2")
  later_4   target at item 4, later gate (target first, as item 1)
  gate_first  gate at 4-13 before its target, target not at 16
"design" writes the lists, "summarize" prints skipped / answered per model and cell.

    python scripts/make_item1_base.py design
    python scripts/run_models.py --design designs/item1_base.jsonl --models ndif-llama-3.1-8b-base ndif-llama-3.1-8b-instruct --formats completion_gated --workers 4 --out results/item1_base.jsonl
    python scripts/score_gating.py results/item1_base.jsonl --runs designs/item1_base.jsonl --out-items results/item1_base_items.csv --out-trials results/item1_base_trials.csv
    python scripts/make_item1_base.py summarize
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import load_jsonl  # noqa: E402

DESIGN, TRIALS = Path("designs/item1_base.jsonl"), Path("results/item1_base_trials.csv")
CELLS = ["item1", "item2", "later_4", "gate_first"]


def design():
    rows = []
    for r in load_jsonl("designs/ndif_ignore_full.jsonl"):
        if r["condition"] not in ("ignore", "dont_ignore"):
            continue
        t, g = r["target_pos"], r["gate_pos"]
        cell = ("item1" if t == 1 else "later_4" if t == 4 and g > t else
                "gate_first" if 4 <= g < t < 16 else None)
        if cell:
            rows.append({**r, "cell": cell})
    for r in load_jsonl("designs/item1_numbering.jsonl"):
        if r["variant"] == "second_2":
            rows.append({**r, "run": r["run"], "cell": "item2"})
    DESIGN.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    d = pd.DataFrame(rows)
    print(d.groupby(["cell", "condition"]).agg(lists=("run", "size"), base_lists=("base_list", "nunique")))
    print(f"{len(rows)} lists -> {DESIGN}")


def boot_diff(a, b, n=4000, seed=0):
    """Difference in means b - a, 95% CI resampling base lists (paired where both have them)."""
    rng = np.random.default_rng(seed)
    keys = sorted(set(a) | set(b))
    out = []
    for _ in range(n):
        k = rng.choice(keys, len(keys))
        va = [x for i in k for x in a.get(i, [])]
        vb = [x for i in k for x in b.get(i, [])]
        out.append(np.mean(vb) - np.mean(va))
    return np.percentile(out, [2.5, 97.5])


def summarize():
    t = pd.read_csv(TRIALS)
    cell = {r["run"]: r["cell"] for r in load_jsonl(DESIGN)}
    t["cell"] = t["run"].map(cell)
    t["model"] = t["model_key"].str.replace("ndif-llama-3.1-", "")
    for m, d in t.groupby("model"):
        print(f"\n== {m} ==  (target skipped / lists; Do not ignore: target answered)")
        for c in CELLS:
            x = d[d.cell == c]
            ig, di = x[x.condition == "ignore"], x[x.condition == "dont_ignore"]
            print(f"  {c:<11} Ignore skipped {int((ig.target_outcome == 'skipped').sum()):>3} of {len(ig):<3}"
                  f" ({(ig.target_outcome == 'skipped').mean():.2f})   Do not ignore answered"
                  f" {int((di.target_outcome == 'answered').sum()):>3} of {len(di)}"
                  f"   other items wrong {x.nontarget_errors.sum() / x.nontarget_n.sum():.3f}")
        # Ignore - Do not ignore per base list, so skips under Do not ignore count against each position
        rate = (d.target_outcome == "skipped").groupby([d.cell, d.base_list, d.condition]).mean().unstack()
        net = rate["ignore"] - rate["dont_ignore"]
        g = {c: {b: [v] for b, v in net[c].items()} for c in ("item1", "item2")}
        lo, hi = boot_diff(g["item1"], g["item2"])
        print(f"  item 2 - item 1 (Ignore - Do not ignore): {np.mean(sum(g['item2'].values(), [])) - np.mean(sum(g['item1'].values(), [])):+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("\nTarget outcomes, Ignore:")
    print(pd.crosstab([t[t.condition == "ignore"].model, t[t.condition == "ignore"].cell], t[t.condition == "ignore"].target_outcome))


if __name__ == "__main__":
    {"design": design, "summarize": summarize}[sys.argv[1]]()
