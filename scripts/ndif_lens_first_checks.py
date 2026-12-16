"""Follow-up checks on plot_ndif_lens_first.py (run that first). Prints, for word answers unless noted and layers 20-28:
answer strength at an item's own line for item 1 vs later items that are not the target (is item 1 read more weakly in
general?), the answer at the gate line by wording, and the reply signals for target 1 by gate position.

Example:
    python scripts/ndif_lens_first_checks.py
"""
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_ndif_lens_first import BAND, data  # noqa: E402
from plot_ndif_lens_reply import fmt  # noqa: E402

d = data(AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct"))
for m in ("answer", "skip"):
    d[m] = [x[:, BAND].mean(1) for x in d[m]]
w = d[d["type"] == "word"]
val = lambda t, m, c: fmt([x[c] if c < 2 else x[0] - x[1] for x in t[m]], t["base_list"])  # noqa: E731

print("\nAnswer at the item's own line, Don't ignore, items before the gate")
o = w[(w["site"] == "line_end") & ~w["after_gate"]]
print("  item 1, not target    ", val(o[(o["item"] == 1) & ~o["target"]], "answer", 1))
print("  items 4-13, not target", val(o[o["item"].between(4, 13) & ~o["target"]], "answer", 1))
both = set(o.loc[(o["item"] == 1) & ~o["target"], "item_id"]) & set(o.loc[o["item"].between(4, 13) & ~o["target"], "item_id"])
p = o[o["item_id"].isin(both) & ~o["target"]]
x = {k: p[s].assign(v=[a[1] for a in p.loc[s, "answer"]]).groupby("item_id")["v"].mean()
     for k, s in (("1", p["item"] == 1), ("later", p["item"].between(4, 13)))}
diff = (x["1"] - x["later"]).dropna()
print("  same item at 1 minus at 4-13:", fmt(diff.to_numpy(), np.arange(len(diff))))

print("\nAnswer at the gate line, Don't ignore / Ignore, by wording")
for g in ("target 1", "later, followed", "later, not followed"):
    t = w[(w["site"] == "gate_end") & w["target"] & (w["group"] == g) & (w["order"] == "target first")]
    for k in "123":
        s = t[t["wording"] == k]
        print(f"  {g}, wording {k}: {val(s, 'answer', 1)} / {val(s, 'answer', 0)}")

print("\nTarget 1 by gate position, all answer types: Ignore - Don't ignore")
for site in ("resp_number", "resp_dot"):
    for G in (4, 7, 10, 13, 16):
        t = d[(d["site"] == site) & d["target"] & (d["target_pos"] == 1) & (d["gate_pos"] == G)]
        v = np.array([x[0] - x[1] for x in t["skip"]])
        a = np.array([x[0] - x[1] for x in t["answer"]])
        print(f"  {site}, gate {G}: skip {v.mean():+.2f} (range {v.min():+.2f} to {v.max():+.2f}), answer {a.mean():+.2f}, "
              f"{len(t)} lists, {t['base_list'].nunique()} base lists")
