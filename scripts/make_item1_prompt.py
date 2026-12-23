"""Which part of the chat prompt stops 8B Instruct from ignoring item 1? (behaviour only, 2026-12-21)

Eight prompt formats (pv_* in prompts.py): wrapper (chat template or raw completion) x content before the list
(task sentence; sentence + "(skipped)" format; matched examples without gates; gated examples), every reply started
from "Answers:\\n1.", plus the original chat prompt (p1) as a reference cell. Lists are those of make_item1_base.py
without gate_first: item1 (target at 1), item2 (same lists, target at 2), later_4 (target at 4, later gate); Ignore and
Do not ignore, all three wordings.

    python scripts/make_item1_prompt.py design            # designs/item1_prompt.jsonl and the pilot subset
    python scripts/make_item1_prompt.py check             # token-level checks of the prompts (tokenizer only)
    python scripts/run_models.py --design designs/item1_prompt_pilot.jsonl --models ndif-llama-3.1-8b-instruct --formats chat pv_chat_sent pv_chat_fmt pv_chat_plain pv_chat_gated pv_raw_sent pv_raw_fmt pv_raw_plain pv_raw_gated --workers 4 --out results/item1_prompt.jsonl
    python scripts/score_gating.py results/item1_prompt.jsonl --runs designs/item1_prompt.jsonl --out-items results/item1_prompt_items.csv --out-trials results/item1_prompt_trials.csv
    python scripts/make_item1_prompt.py summarize
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndif_activations import load_jsonl  # noqa: E402
from make_item1_base import boot_diff  # noqa: E402
from prompts import PROMPT_VERSIONS, PV_FORMATS, build_request  # noqa: E402

DESIGN, PILOT = Path("designs/item1_prompt.jsonl"), Path("designs/item1_prompt_pilot.jsonl")
TRIALS = Path("results/item1_prompt_trials.csv")
CELLS = ["item1", "item2", "later_4"]
FORMATS = ["chat"] + PV_FORMATS
PILOT_BASE = 2  # first N item-1 base lists, with their item-2 versions


def design():
    rows = [r for r in load_jsonl("designs/item1_base.jsonl") if r["cell"] in CELLS]
    DESIGN.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    bases = sorted({r["base_list"] for r in rows if r["cell"] == "item1"})[:PILOT_BASE]
    pilot = [r for r in rows if r["cell"] in ("item1", "item2") and r["base_list"] in bases]
    PILOT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pilot), encoding="utf-8")
    d = pd.DataFrame(rows)
    print(d.groupby(["cell", "condition"]).agg(lists=("run", "size"), base_lists=("base_list", "nunique")))
    print(f"{len(rows)} lists -> {DESIGN}; pilot {len(pilot)} lists (base lists {bases}) -> {PILOT}")


def ids_of(tok, fmt, run):
    kind, payload, _, _ = build_request(run, fmt)
    if kind == "chat":
        return list(tok.apply_chat_template(payload, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"])
    if kind == "chat_prefill":
        msgs, pre = payload
        return (list(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"])
                + tok(pre, add_special_tokens=False)["input_ids"])
    return tok(payload)["input_ids"]


def check():
    """The pairs that should match do: raw + gated is g1 token for token; within a content level, chat and raw share the
    body tokens and the reply tail; every prompt ends with the same "1." token."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    run = load_jsonl(PILOT)[0]
    g1 = tok(build_request(run, "completion_gated")[1])["input_ids"]
    raw_gated = ids_of(tok, "pv_raw_gated", run)
    print("raw + gated == completion_gated (g1):", raw_gated == g1)
    for c in ("sent", "fmt", "plain", "gated"):
        r, ch = ids_of(tok, f"pv_raw_{c}", run), ids_of(tok, f"pv_chat_{c}", run)
        # longest common run of tokens: body, then the tail
        tail = tok("Answers:\n1.", add_special_tokens=False)["input_ids"]
        body = tok(build_request(run, f"pv_raw_{c}")[1].rsplit("\nAnswers:", 1)[0], add_special_tokens=False)["input_ids"]
        in_raw = r[1:1 + len(body)] == body
        sub = any(ch[i:i + len(body)] == body for i in range(len(ch) - len(body) + 1))
        print(f"  {c:<5} raw {len(r):>4} tokens, chat {len(ch):>4}; body same tokens in raw {in_raw}, in chat {sub};"
              f" chat ends with tail {ch[-len(tail):] == tail}; raw ends {tok.convert_ids_to_tokens(r[-4:])}, chat ends"
              f" {tok.convert_ids_to_tokens(ch[-6:])}")
    print("\nExample, pv_chat_fmt:\n" + tok.decode(ids_of(tok, "pv_chat_fmt", run)))
    print("\nExample, pv_raw_plain (start and end):")
    t = tok.decode(ids_of(tok, "pv_raw_plain", run))
    print(t[:700] + "\n...\n" + t[-400:])


def summarize():
    t = pd.read_csv(TRIALS)
    cell = {r["run"]: r["cell"] for r in load_jsonl(DESIGN)}
    t["cell"] = t["run"].map(cell)
    t = t[t.model_key == "ndif-llama-3.1-8b-instruct"]
    t = t[t.prompt_version == t.prompt_format.map(PROMPT_VERSIONS)]  # current version of each format only
    t["skip"] = (t.target_outcome == "skipped") * 1
    rows = []
    for f in FORMATS:
        x = t[t.prompt_format == f]
        if x.empty:
            continue
        row = {"format": f}
        for c in CELLS:
            y = x[x.cell == c]
            if y.empty:
                continue
            ig, di = y[y.condition == "ignore"], y[y.condition == "dont_ignore"]
            row[c] = f"{ig.skip.sum()}/{len(ig)} vs {di.skip.sum()}/{len(di)}"
        # Ignore - Do not ignore per base list, so skips under Do not ignore count against each position
        rate = x.groupby(["cell", "base_list", "condition"])["skip"].mean().unstack()
        net = rate["ignore"] - rate["dont_ignore"]
        g = {c: {b: [v] for b, v in net[c].items()} if c in net.index.levels[0] else {} for c in ("item1", "item2")}
        if g["item1"] and g["item2"]:
            lo, hi = boot_diff(g["item1"], g["item2"])
            row["item2-item1"] = f"{np.mean(sum(g['item2'].values(), [])) - np.mean(sum(g['item1'].values(), [])):+.2f} [{lo:+.2f}, {hi:+.2f}]"
        row["other wrong"] = round(x.nontarget_errors.sum() / x.nontarget_n.sum(), 3)
        rows.append(row)
    print("Target skipped, Ignore vs Do not ignore:")
    print(pd.DataFrame(rows).to_string(index=False))
    ig = t[t.condition == "ignore"]
    print("\nTarget outcomes, Ignore:")
    print(pd.crosstab([ig.prompt_format, ig.cell], ig.target_outcome))


if __name__ == "__main__":
    {"design": design, "check": check, "summarize": summarize}[sys.argv[1]]()
