"""Step 1 of the logit-lens analysis: where is a correctly answered item's answer visible in Do-not-ignore lists?

Reads the npz files of ndif_lens.py. An item's score at a site and layer is the log of the summed probability of
its answers' first tokens. Kept: closed items the model answered correctly, whose answer does not occur in the
list text; numbers 1-16 are left out (they are also item numbers). Word and number answers are kept apart.

Measures (per item, then averaged):
  auc_absent   share of control answers scoring below the item's own answer (0.5 = chance). Controls: answers of
               the same type to items that are not in this list
  auc_list     the same against the answers to the other items in this list (same type)
  above_lines  own answer's score minus its mean score at the other items' lines, same site and list (nats);
               0 = the answer is no more visible here than elsewhere. Not defined for gate_end / prompt_end
  top1, top10  share of items with an answer token at vocabulary rank 0 / below 10
Wordings of the same base list share most of their text, so CIs resample base lists (1000 draws).
resp_start uses only answers that begin right away (the next token is one of the answer's first tokens).

Writes ndif_lens_check.csv / .png to --out-dir.

Example:
    python scripts/plot_ndif_lens_check.py
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load_jsonl  # noqa: E402
from ndif_lens import closed_items  # noqa: E402

SITES = [("line_word", "Last word of the instruction"), ("line_end", "End of the instruction line"),
         ("next_number", "Next line's number"), ("gate_end", "End of the gate line"),
         ("prompt_end", "End of the prompt"), ("resp_number", "Item's number in the reply"),
         ("resp_start", "Just before the answer")]
MEASURES = ["auc_absent", "auc_list", "above_lines", "top1", "top10"]


def in_text(answers, text):
    return any(re.search(rf"(?<![a-z0-9]){re.escape(a.lower())}(?![a-z0-9])", text.lower()) for a in answers)


def answer_type(it):
    return "number" if it["answers"][0][0].isdigit() else "word"


def item_rows(npz_dir, design, items_csv, conditions):
    """One row per (run, site, item) with arrays [layer] for each measure."""
    meta = json.loads((npz_dir / "meta.json").read_text(encoding="utf-8"))
    runs = {r["run"]: r for r in load_jsonl(design)}
    items = closed_items(list(runs.values()))
    ids = sorted(items)
    cpos = {t: j for j, t in enumerate(meta["candidates"])}
    toks = {i: set(meta["variants"][str(i)]) for i in ids}
    cols = {i: [cpos[t] for t in toks[i]] for i in ids}
    typ = {i: answer_type(items[i]) for i in ids}
    small = {i for i in ids if any(a.isdigit() and int(a) <= 16 for a in items[i]["answers"])}
    col = {i: j for j, i in enumerate(ids)}
    sc = pd.read_csv(items_csv)
    sc = sc[sc["status"] == "correct"]
    ok_items = set(zip(sc["run"], sc["position"]))
    rows, stats = [], {"items": 0, "echo": 0, "small": 0, "wrong": 0, "kept": 0}
    for path in sorted(npz_dir.glob("*.npz")):
        run = runs[path.stem]
        if run["condition"] not in conditions:
            continue
        z = np.load(path)
        lp = z["lp"].astype(np.float64)
        score = np.stack([np.logaddexp.reduce(lp[:, :, cols[i]], axis=2) for i in ids], 2)  # site, layer, item
        here = {it["id"] for it in run["items"] if it["type"] == "closed"}
        echo = {i for i in ids if in_text(items[i]["answers"], run["list_text"])}
        keep = {}
        for it in run["items"]:
            if it["type"] != "closed":
                continue
            stats["items"] += 1
            why = ("small" if it["id"] in small else "echo" if it["id"] in echo else
                   "wrong" if (run["run"], it["position"]) not in ok_items else "kept")
            stats[why] += 1
            if why == "kept":
                keep[it["position"]] = it["id"]
        site, pos, rank, nxt = z["site"], z["item"], z["rank"], z["next_id"]
        for j in range(len(site)):
            i = keep.get(int(pos[j]))
            if i is None or (site[j] == "resp_start" and int(nxt[j]) not in toks[i]):
                continue
            own = score[j, :, col[i]]
            pool = [c for c in ids if typ[c] == typ[i] and c not in small and not toks[c] & toks[i]]
            absent = [col[c] for c in pool if c not in here and c not in echo]
            listed = [col[c] for c in pool if c in here and c not in echo]
            auc = lambda cs: ((score[j][:, cs] < own[:, None]) + 0.5 * (score[j][:, cs] == own[:, None])).mean(1)  # noqa: E731
            other = [k for k in range(len(site)) if site[k] == site[j] and k != j and pos[k] != pos[j]]
            r = np.where(rank[j] >= 0, rank[j], 10 ** 6).min(1)
            rows.append({
                "run": run["run"], "base_list": run["base_list"], "site": str(site[j]), "item": int(pos[j]),
                "item_id": i, "type": typ[i], "target": int(pos[j]) == run["target_pos"],
                "order": "gate first" if run["gate_pos"] < run["target_pos"] else "target first",
                "after_gate": int(pos[j]) > run["gate_pos"],
                "whole": any(len(meta["candidate_tokens"][c].strip()) == len(a)
                             for c in cols[i] for a in items[i]["answers"]),
                "auc_absent": auc(absent), "auc_list": auc(listed) if len(listed) >= 2 else np.full(len(own), np.nan),
                "above_lines": own - score[other][:, :, col[i]].mean(0) if other else np.full(len(own), np.nan),
                "top1": (r == 0).astype(float), "top10": (r < 10).astype(float), "lp": own})
    return pd.DataFrame(rows), stats


def summarise(d, m, reps=1000, seed=0):
    """Mean over items by layer with a bootstrap CI over base lists."""
    X, g = np.stack(d[m].to_numpy()), d["base_list"].to_numpy()
    good = ~np.isnan(X[:, 0])
    X, g = X[good], g[good]
    if not len(X):
        return None
    ug, inv = np.unique(g, return_inverse=True)
    S = np.zeros((len(ug), X.shape[1]))
    np.add.at(S, inv, X)
    n = np.bincount(inv)
    w = np.random.default_rng(seed).multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=reps)
    b = (w @ S) / (w @ n)[:, None]
    return X.mean(0), np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0), len(X), len(ug)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("results/ndif_lens/full"))
    p.add_argument("--design", type=Path, default=Path("designs/ndif_ignore_full.jsonl"))
    p.add_argument("--items", type=Path, default=Path("results/ndif_ignore_full_items.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/lens"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, stats = item_rows(args.dir, args.design, args.items, ["dont_ignore"])
    print("items:", stats)
    groups = {"words, all items": d["type"] == "word", "numbers, all items": d["type"] == "number",
              "words, target": (d["type"] == "word") & d["target"],
              "words, target, gate first": (d["type"] == "word") & d["target"] & (d["order"] == "gate first"),
              "words, target, target first": (d["type"] == "word") & d["target"] & (d["order"] == "target first"),
              "words, not target": (d["type"] == "word") & ~d["target"],
              "words, one-token answers": (d["type"] == "word") & d["whole"]}
    rows = []
    for gname, sel in groups.items():
        for s, _ in SITES:
            dd = d[sel & (d["site"] == s)]
            for m in MEASURES:
                r = summarise(dd, m) if len(dd) else None
                if r is None:
                    continue
                rows += [{"group": gname, "site": s, "measure": m, "layer": L, "mean": r[0][L], "lo": r[1][L],
                          "hi": r[2][L], "n": r[3], "n_base_lists": r[4]} for L in range(len(r[0]))]
    res = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out_dir / "ndif_lens_check.csv", index=False)

    show = [("words, not target", "Words, other items"), ("words, target", "Words, target"),
            ("numbers, all items", "Numbers, all items")]
    panels = [("auc_absent", "Share of absent answers\nscoring below (0.5 = chance)", (0.3, 1.02), 0.5),
              ("top10", "Answer among the top 10\ntokens (share of items)", (-0.03, 1.02), 0),
              ("above_lines", "Log-prob above the same answer\nat other lines (nats)", None, 0)]
    fig, axes = plt.subplots(3, len(SITES), figsize=(22, 9.5), sharex=True, sharey="row")
    for i, (m, ylabel, ylim, ref) in enumerate(panels):
        for ax, (s, title) in zip(axes[i], SITES):
            ax.axhline(ref, color="#9c9b94", linewidth=0.9)
            drawn = False
            for k, (g, label) in enumerate(show):
                r = res[(res["group"] == g) & (res["site"] == s) & (res["measure"] == m)]
                if r.empty:
                    continue
                drawn = True
                ax.fill_between(r["layer"], r["lo"], r["hi"], color=SERIES_COLORS[k], alpha=0.15, linewidth=0)
                ax.plot(r["layer"], r["mean"], color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=3.5,
                        linewidth=1.8, label=f"{label} (n = {r['n'].iloc[0]})")
            if not drawn:
                ax.text(0.5, 0.5, "not defined here\n(one per list)", transform=ax.transAxes, ha="center",
                        fontsize=8.5, color="#777777")
            if i == 0:
                ax.set_title(title, fontsize=10)
                ax.legend(fontsize=7, frameon=False, loc="lower right")
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
            _style_axes(ax)
        axes[i, 0].set_ylabel(ylabel, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle("Logit lens check in Do-not-ignore lists: where is the answer to a correctly answered item visible? "
                 "(Llama 3.1 8B; 95% CI over base lists; n = item x list)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out_dir / "ndif_lens_check.png", dpi=130)
    plt.close(fig)
    print("Wrote ndif_lens_check.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
