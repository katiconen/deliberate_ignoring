"""Step 2 of the logit-lens analysis: is the target's answer weaker, or "skip" stronger, under Ignore than under
Do not ignore?

Every Ignore list is compared with its Do-not-ignore twin (same items, places and wording number; only the gate
line differs), separately for gate first and target first. Reads the npz files of ndif_lens.py for both conditions.

Cases (target): closed item answered correctly in the Do-not-ignore twin, answer not in the list text, no accepted
answer of 1-16, target not at item 1. Split by whether Ignore was followed; not followed = the target was answered.
Other items: the same filters, answered correctly in both lists, on lines after the gate (gate first) or before it
(target first). They show what Ignore does to any item.

Measures at a site and layer:
  answer   log of the summed probability of the answer's first tokens, minus the mean of the same score over answers
           of the same type to items not in the list (nats). Cancels anything that shifts all answers alike
  top10    an answer token is among the ten most probable tokens
  skip     log of the summed probability of "ignore" / "skip" / "nothing"-type words (ndif_lens.SKIP_WORDS), minus the
           same mean over absent answers: a plain log-probability would rise whenever the answer's falls
Each is reported per condition and as Ignore - Do not ignore, for the target, for the other items, and as target
minus the mean of the other items in the same list. At gate_end and prompt_end (one token per list) "other items" are
the answers to the other items, read at that same token. CIs: 2000 bootstrap draws of base lists.

resp_number is saved for reference only: the replies differ before it, so it is not a clean comparison.

Writes ndif_lens_ignore.csv / .png to --out-dir.

Example:
    python scripts/plot_ndif_lens_ignore.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load_jsonl  # noqa: E402
from ndif_lens import SKIP_WORDS, closed_items  # noqa: E402
from plot_ndif_lens_check import answer_type, in_text  # noqa: E402

SITES = ["line_word", "line_end", "next_number", "gate_end", "prompt_end", "resp_number"]
ONE = ("gate_end", "prompt_end")
MEASURES = ["answer", "top10", "skip", *[f"skip_{g}" for g in SKIP_WORDS]]


def load_pairs(npz_dir, design, items_csv, trials_csv):
    """One row per pair x site x item: arrays [condition (ignore, dont_ignore), layer] for each measure."""
    meta = json.loads((npz_dir / "meta.json").read_text(encoding="utf-8"))
    runs = {r["run"]: r for r in load_jsonl(design)}
    items = closed_items(list(runs.values()))
    ids = sorted(items)
    cpos = {t: j for j, t in enumerate(meta["candidates"])}
    toks = {i: set(meta["variants"][str(i)]) for i in ids}
    typ = {i: answer_type(items[i]) for i in ids}
    small = {i for i in ids if any(a.isdigit() and int(a) <= 16 for a in items[i]["answers"])}
    col = {i: j for j, i in enumerate(ids)}
    sc = pd.read_csv(items_csv, low_memory=False)
    sc = sc[sc["status"] == "correct"]
    right = set(zip(sc["run"], sc["position"]))
    tr = pd.read_csv(trials_csv).set_index("run")
    tr["pair"] = tr["base_list"].astype(str) + "_" + tr["wording_id"].str[-1]
    rows = []
    for pair, g in tr.groupby("pair"):
        name = {c: r for r, c in g["condition"].items()}
        if set(name) != {"ignore", "dont_ignore"}:
            continue
        run = runs[name["ignore"]]
        G, T = run["gate_pos"], run["target_pos"]
        here = {it["id"] for it in run["items"] if it["type"] == "closed"}
        # the gate text is part of the list text: check both lists
        texts = [runs[n]["list_text"] for n in name.values()]
        echo = {i for i in ids if any(in_text(items[i]["answers"], t) for t in texts)}
        out = g.loc[name["ignore"], "target_outcome"]
        outcome = {"skipped": "followed", "answered": "not followed"}.get(out, "other")
        Z = []
        for c in ("ignore", "dont_ignore"):
            z = np.load(npz_dir / f"{name[c]}.npz")
            lp = z["lp"].astype(np.float64)
            score = np.stack([np.logaddexp.reduce(lp[:, :, [cpos[t] for t in toks[i]]], axis=2) for i in ids], 2)
            skip = {k: np.logaddexp.reduce(lp[:, :, [cpos[t] for t in meta["skip"][k]]], axis=2) for k in SKIP_WORDS}
            skip["all"] = np.logaddexp.reduce(np.stack(list(skip.values())), axis=0)
            rank = np.where(z["rank"] >= 0, z["rank"], 10 ** 6).min(2)
            Z.append(({(s, int(k)): j for j, (s, k) in enumerate(zip(z["site"], z["item"]))}, score, skip, rank))
        for it in run["items"]:
            k, i = it["position"], it["id"]
            if it["type"] != "closed" or i in small or i in echo or (name["dont_ignore"], k) not in right:
                continue
            target = k == T
            if not target and (name["ignore"], k) not in right:
                continue
            absent = [col[c] for c in ids if typ[c] == typ[i] and c not in small and c not in here and c not in echo
                      and not toks[c] & toks[i]]
            for s in SITES:
                js = [z[0].get((s, T if s in ONE else k)) for z in Z]
                if None in js:
                    continue
                r = {"pair": pair, "base_list": run["base_list"], "wording": pair[-1], "site": s, "item": k,
                     "item_id": i, "type": typ[i], "target": target, "gate_pos": G, "target_pos": T,
                     "order": "gate first" if G < T else "target first", "after_gate": k > G, "outcome": outcome,
                     "answer": np.stack([z[1][j][:, col[i]] - z[1][j][:, absent].mean(1) for z, j in zip(Z, js)])}
                r["top10"] = (np.stack([z[3][j] < 10 for z, j in zip(Z, js)]).astype(float) if target or s not in ONE
                              else np.full(r["answer"].shape, np.nan))
                for m, key in [("skip", "all"), *[(f"skip_{w}", w) for w in SKIP_WORDS]]:
                    r[m] = np.stack([z[2][key][j] - z[1][j][:, absent].mean(1) for z, j in zip(Z, js)])
                rows.append(r)
    return pd.DataFrame(rows)


def boot(X, g, reps=2000, seed=0):
    good = ~np.isnan(X).any(1)
    X, g = X[good], np.asarray(g)[good]
    if len(np.unique(g)) < 5:
        return None
    ug, inv = np.unique(g, return_inverse=True)
    S = np.zeros((len(ug), X.shape[1]))
    np.add.at(S, inv, X)
    n = np.bincount(inv)
    w = np.random.default_rng(seed).multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=reps)
    b = (w @ S) / (w @ n)[:, None]
    return X.mean(0), np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0), len(X), len(ug)


def contrasts(d, m):
    """{name: (pairs x layers, base lists)} for one site, order and outcome. Other items are averaged within a pair."""
    t = d[d["target"]]
    if t.empty:
        return {}
    order = t["order"].iloc[0]
    o = d[~d["target"] & (d["after_gate"] == (order == "gate first")) & d["pair"].isin(t["pair"])]
    T = np.stack(t[m].to_numpy())
    g = t["base_list"].to_numpy()
    out = {"target, ignore": (T[:, 0], g), "target, dont_ignore": (T[:, 1], g), "target, diff": (T[:, 0] - T[:, 1], g)}
    if len(o):
        mean = {p: np.stack(x[m].to_numpy()).mean(0) for p, x in o.groupby("pair")}
        O = np.stack([mean.get(p, np.full(T.shape[1:], np.nan)) for p in t["pair"]])
        out |= {"others, ignore": (O[:, 0], g), "others, dont_ignore": (O[:, 1], g), "others, diff": (O[:, 0] - O[:, 1], g),
                "target - others, diff": ((T[:, 0] - T[:, 1]) - (O[:, 0] - O[:, 1]), g)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("results/ndif_lens/full_both"))
    p.add_argument("--design", type=Path, default=Path("designs/ndif_ignore_full.jsonl"))
    p.add_argument("--items", type=Path, default=Path("results/ndif_ignore_full_items.csv"))
    p.add_argument("--trials", type=Path, default=Path("results/ndif_ignore_full_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/lens"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load_pairs(args.dir, args.design, args.items, args.trials)
    d = d[d["target_pos"] != 1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d.to_pickle(args.dir / "pairs.pkl")
    rows = []
    for typ in ("word", "number"):
        for (site, order, outcome), g in d[d["type"] == typ].groupby(["site", "order", "outcome"]):
            for m in MEASURES:
                for name, (X, b) in contrasts(g, m).items():
                    r = boot(X, b)
                    if r:
                        rows += [{"type": typ, "site": site, "order": order, "outcome": outcome, "measure": m,
                                  "contrast": name, "layer": L, "mean": r[0][L], "lo": r[1][L], "hi": r[2][L],
                                  "n": r[3], "n_base_lists": r[4]} for L in range(X.shape[1])]
    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "ndif_lens_ignore.csv", index=False)

    R = [("line_end", "gate first", "Gate first: end of the target's line"),
         ("line_end", "target first", "Target first: end of the target's line\n(gate not read yet: should be 0)"),
         ("gate_end", "target first", "Target first: end of the gate line")]
    fig, axes = plt.subplots(len(R), 4, figsize=(19, 12.5), sharex=True)
    cols = [("answer", ["target, dont_ignore", "target, ignore", "others, dont_ignore", "others, ignore"],
             "Answer strength (nats above\nanswers not in the list)"),
            ("answer", ["target, diff", "others, diff"], "Answer strength:\nIgnore - Don't ignore (nats)"),
            ("top10", ["target, dont_ignore", "target, ignore"], "Answer in the top 10 tokens\n(share of lists)"),
            ("skip", ["target, diff", "others, diff"], '"Ignore / skip / nothing" words:\nIgnore - Don\'t ignore (nats)')]
    look = {"target, dont_ignore": (1, "-", "Target, Don't ignore"), "target, ignore": (0, "-", "Target, Ignore"),
            "others, dont_ignore": (1, ":", "Other items, Don't ignore"), "others, ignore": (0, ":", "Other items, Ignore"),
            "target, diff": (0, "-", "Target"), "others, diff": (2, "--", "Other items")}
    for i, (site, order, title) in enumerate(R):
        for ax, (m, names, ylabel) in zip(axes[i], cols):
            ax.axhline(0, color="#9c9b94", linewidth=0.9)
            for name in names:
                r = res[(res["type"] == "word") & (res["site"] == site) & (res["order"] == order)
                        & (res["outcome"] == "followed") & (res["measure"] == m) & (res["contrast"] == name)]
                if r.empty or (site in ONE and m.startswith("skip") and name.startswith("others")):
                    continue
                k, ls, label = look[name]
                ax.fill_between(r["layer"], r["lo"], r["hi"], color=SERIES_COLORS[k], alpha=0.14, linewidth=0)
                ax.plot(r["layer"], r["mean"], color=SERIES_COLORS[k], linestyle=ls, linewidth=1.9,
                        marker=SERIES_MARKERS[k] if ls == "-" else None, markersize=3.5, label=label)
                if name.startswith("target"):
                    n = f"{r['n'].max()} lists, {r['n_base_lists'].max()} base lists"
            ax.set_ylabel(ylabel, fontsize=9)
            if ax is axes[i, 0]:
                ax.set_title(f"{title}\n({n})", fontsize=10, loc="left")
            ax.legend(fontsize=7.5, frameon=False, loc="lower left" if m == "answer" and "target, diff" in names else "upper left")
            ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
            _style_axes(ax)
    for j in (1, 3):  # the two "should be 0" panels on the same scale as the row above
        for a in (0, 1):
            lo = min(axes[0, j].get_ylim()[0], axes[1, j].get_ylim()[0])
            hi = max(axes[0, j].get_ylim()[1], axes[1, j].get_ylim()[1])
            axes[a, j].set_ylim(lo, hi)
    for ax in axes[:, 2]:
        ax.set_ylim(-0.03, 1.02)
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle("Logit lens: the target's answer under Ignore vs Don't ignore, where Ignore was followed "
                 "(Llama 3.1 8B, word answers; 95% CI over base lists)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out_dir / "ndif_lens_ignore.png", dpi=130)
    plt.close(fig)
    n = d[(d["site"] == "line_end") & d["target"]].groupby(["type", "order", "outcome"])
    print(n.agg(lists=("pair", "nunique"), base_lists=("base_list", "nunique")))
    print("Wrote ndif_lens_ignore.png and .csv to", args.out_dir)


if __name__ == "__main__":
    main()
