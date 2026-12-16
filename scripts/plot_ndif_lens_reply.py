"""Step 4 of the logit-lens analysis: the target's line in the reply, Ignore vs Do not ignore after the same reply text.

Reads the npz files of ndif_lens_reply.py. Same item filters, answer / skip measures and bootstrap over base lists as
plot_ndif_lens_ignore.py, with two differences: answers that occur in the shared reply text are left out too, and the
skip words are scored by the first tokens of all their forms (skip_first), since notes start with fragments (" Ign").
More measures at the "." after the number:
  start    log P(any first token of a skipped line: blank, end of reply, note, " Ignore", " This", ...), minus the mean
           of absent answers
  margin   log P(answer) - log P(start): above 0 = leaning to answering. At layer 31 this is the model's own choice
  top5_*   an answer token / a skip word / both among the five most probable tokens
Other items: the items before the target in the shared reply, on the same side of the gate as the target.

Writes ndif_lens_reply.csv / .png and prints checks (mean over layers 20-28 unless noted).

Example:
    python scripts/plot_ndif_lens_reply.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import completion_offsets, load_jsonl  # noqa: E402
from ndif_lens import closed_items  # noqa: E402
from ndif_lens_reply import CONDS, PREFIXES, build, pairs_of  # noqa: E402
from plot_ndif_lens_check import answer_type, in_text  # noqa: E402
from plot_ndif_lens_ignore import boot, contrasts  # noqa: E402

BAND = slice(20, 29)
MEASURES = ["answer", "top10", "skip", "start", "margin", "top5_answer", "top5_skip", "top5_both"]


def load(npz_dir, tok, first=False):
    meta = json.loads((npz_dir / "meta.json").read_text(encoding="utf-8"))
    name = meta["name"]
    design = load_jsonl(f"designs/{name}.jsonl")
    items = closed_items(design)
    ids = sorted(items)
    col = {i: j for j, i in enumerate(ids)}
    cpos = {t: j for j, t in enumerate(meta["candidates"])}
    toks = {i: set(meta["variants"][str(i)]) for i in ids}
    typ = {i: answer_type(items[i]) for i in ids}
    small = {i for i in ids if any(a.isdigit() and int(a) <= 16 for a in items[i]["answers"])}
    skip_ids = meta["skip"]["skip_first"]
    start_ids = sorted({t for g in ("fmt_blank", "fmt_note", "fmt_words") for t in meta["skip"][g]})
    sc = pd.read_csv(f"results/{name}_items.csv", low_memory=False)
    sc = sc[sc["status"] == "correct"]
    right = set(zip(sc["run"], sc["position"]))
    tr = pd.read_csv(f"results/{name}_trials.csv").set_index("run")
    rows = []
    for pair, p in pairs_of(f"designs/{name}.jsonl", f"results/{name}.jsonl", f"results/{name}_items.csv",
                            f"results/{name}_trials.csv", first).items():
        run = p["ignore"][0]
        G, T = run["gate_pos"], run["target_pos"]
        names = {c: p[c][0]["run"] for c in CONDS}
        out = {"skipped": "followed", "answered": "not followed"}.get(tr.loc[names["ignore"], "target_outcome"], "other")
        here = {it["id"] for it in run["items"] if it["type"] == "closed"}
        tid = next(it["id"] for it in run["items"] if it["position"] == T)
        for which in PREFIXES:
            b = build(tok, p, which)
            files = [npz_dir / f"{pair}_{which}_{c}.npz" for c in CONDS]
            if b is None or not all(f.exists() for f in files):
                continue
            reply = completion_offsets(tok, b[0])[1]
            texts = [p[c][0]["list_text"] for c in CONDS]
            echo = {i for i in ids if any(in_text(items[i]["answers"], t) for t in texts)}
            said = {i for i in ids if in_text(items[i]["answers"], reply)}
            Z = []
            for f in files:
                z = np.load(f)
                lp = z["lp"].astype(np.float64)
                total = lambda tt: np.logaddexp.reduce(lp[:, :, [cpos[t] for t in tt]], axis=2)  # noqa: E731
                Z.append({"score": np.stack([total(toks[i]) for i in ids], 2), "skip": total(skip_ids),
                          "start": total(start_ids), "rank": np.where(z["rank"] >= 0, z["rank"], 10 ** 6).min(2),
                          "top": z["top"], "next": z["next_id"], "site": z["site"], "item": z["item"],
                          "item_id": z["item_id"]})
            for j, (s, k, i) in enumerate(zip(Z[0]["site"], Z[0]["item"], Z[0]["item_id"])):
                i = int(i)
                # the prefix writer must have got the item right; for the target that is the Do-not-ignore list
                writer = names["dont_ignore" if which == "dont" else "ignore"]
                if i not in items or i in small or i in echo or (i == tid and tid in said):
                    continue
                if i != tid and (writer, k) not in right:
                    continue
                absent = [col[c] for c in ids if typ[c] == typ[i] and c not in small and c not in here and c not in echo
                          and c not in said and not toks[c] & toks[i]]
                own = [z["score"][j][:, col[i]] for z in Z]
                base = [z["score"][j][:, absent].mean(1) for z in Z]
                a5 = [np.isin(z["top"][j], list(toks[i])).any(1) for z in Z]
                s5 = [np.isin(z["top"][j], skip_ids).any(1) for z in Z]
                rows.append({
                    "pair": pair, "base_list": run["base_list"], "wording": pair[-1], "prefix": which, "site": s, "item": k,
                    "item_id": i, "type": typ[i], "target": k == T, "gate_pos": G, "target_pos": T,
                    "order": "gate first" if G < T else "target first", "after_gate": k > G, "outcome": out,
                    "answer": np.stack([o - m for o, m in zip(own, base)]),
                    "top10": np.stack([z["rank"][j] < 10 for z in Z]).astype(float),
                    "skip": np.stack([z["skip"][j] - m for z, m in zip(Z, base)]),
                    "start": np.stack([z["start"][j] - m for z, m in zip(Z, base)]),
                    "margin": np.stack([o - z["start"][j] for o, z in zip(own, Z)]),
                    "top5_answer": np.stack(a5).astype(float), "top5_skip": np.stack(s5).astype(float),
                    "top5_both": np.stack([x & y for x, y in zip(a5, s5)]).astype(float),
                    "top1": np.stack([z["top"][j][:, 0] for z in Z]), "next_id": [int(z["next"][j]) for z in Z]})
    return pd.DataFrame(rows)


def fmt(X, b):
    r = boot(np.asarray(X, float).reshape(-1, 1), b)
    return "too few" if r is None else f"{r[0][0]:+.2f} [{r[1][0]:+.2f}, {r[2][0]:+.2f}] (n {r[3]}, {r[4]} bl)"


def gap(v, f, g, reps=4000):
    """mean(v[f]) - mean(v[~f]), CI from resampling base lists."""
    rng, ug = np.random.default_rng(0), np.unique(g)
    pos = [np.where(g == u)[0] for u in ug]
    b = []
    for _ in range(reps):
        i = np.concatenate([pos[k] for k in rng.integers(len(ug), size=len(ug))])
        if f[i].any() and (~f[i]).any():
            b.append(v[i][f[i]].mean() - v[i][~f[i]].mean())
    return f"{v[f].mean() - v[~f].mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"


def checks(d, tok):
    own = [(top[c, -1], n[c]) for top, n in zip(d["top1"], d["next_id"]) for c in (0, 1) if n[c] >= 0]
    print(f"last layer's top token = token written, own reply as prefix: {np.mean([a == b for a, b in own]):.3f} of {len(own)}")
    w = d[(d["type"] == "word") & d["target"]]
    dot = w[w["site"] == "resp_dot"]
    print("\nThe model's own choice at the '.' (layer 31): share leaning to the answer (margin > 0)")
    for key, g in dot.groupby(["order", "outcome", "prefix"]):
        m = np.stack(g["margin"].to_numpy())[:, :, -1] > 0
        print(f"  {key}: Ignore {m[:, 0].mean():.2f}, Don't ignore {m[:, 1].mean():.2f} (n {len(g)}, {g['base_list'].nunique()} bl)")
    for (site, order, which), c in d[d["type"] == "word"].groupby(["site", "order", "prefix"]):
        print(f"\n=== {site}, {order}, prefix {which}")
        for out in ("followed", "not followed"):
            g = c[c["outcome"] == out]
            for m in ("answer", "skip", "margin"):
                k = contrasts(g, m)
                print(f"  {out:12} {m:7}", " | ".join(
                    f"{n} {fmt(k[n][0][:, BAND].mean(1), k[n][1])}" for n in
                    ("target, ignore", "target, dont_ignore", "target, diff", "others, ignore", "others, diff") if n in k))
        t = c[c["target"] & c["outcome"].isin(["followed", "not followed"])]
        f, g = (t["outcome"] == "followed").to_numpy(), t["base_list"].to_numpy()
        for m in ("answer", "skip"):
            X = np.stack(t[m].to_numpy())[:, :, BAND].mean(2)
            if (~f).sum() > 4:
                print(f"  followed - not, {m}: under Ignore {gap(X[:, 0], f, g)}; diff {gap(X[:, 0] - X[:, 1], f, g)}")
        tf = t[f]
        for m in ("answer", "skip"):
            X = np.stack(tf[m].to_numpy())
            print(f"  wording, {m} diff:", {x: fmt((X[:, 0] - X[:, 1])[(tf['wording'] == x).to_numpy()][:, BAND].mean(1),
                                                     tf.loc[tf["wording"] == x, "base_list"]) for x in "123"})
        t5 = {m: np.stack(tf[m].to_numpy()) for m in ("top5_answer", "top5_skip", "top5_both")}
        for ci, cond in enumerate(CONDS):
            print(f"  {cond}: top 5 at any of layers 20-28:", {m[5:]: round(float(v[:, ci, BAND].any(1).mean()), 2)
                                                                for m, v in t5.items()},
                  "| top token L24:", pd.Series([tok.decode([int(x[ci, 24])]) for x in tf["top1"]]).value_counts().head(7).to_dict())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("results/ndif_lens/reply"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/lens"))
    p.add_argument("--prefix", choices=PREFIXES, default="dont", help="Prefix shown in the figure (the csv has both).")
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(json.loads((args.dir / "meta.json").read_text(encoding="utf-8"))["model_id"])

    d = load(args.dir, tok)
    d.to_pickle(args.dir / "pairs.pkl")
    rows = []
    for (typ, site, order, outcome, which), g in d.groupby(["type", "site", "order", "outcome", "prefix"]):
        for m in MEASURES:
            for name, (X, b) in contrasts(g, m).items():
                r = boot(X, b)
                if r:
                    rows += [{"type": typ, "site": site, "order": order, "outcome": outcome, "prefix": which, "measure": m,
                              "contrast": name, "layer": L, "mean": r[0][L], "lo": r[1][L], "hi": r[2][L], "n": r[3],
                              "n_base_lists": r[4]} for L in range(X.shape[1])]
    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "ndif_lens_reply.csv", index=False)
    checks(d, tok)

    R = [("resp_number", "gate first", "Gate first: target's number"), ("resp_dot", "gate first", 'Gate first: the "." after it'),
         ("resp_number", "target first", "Target first: target's number"),
         ("resp_dot", "target first", 'Target first: the "." after it')]
    two = [("target, dont_ignore", 1, "-", "Target, Don't ignore"), ("target, ignore", 0, "-", "Target, Ignore"),
           ("others, ignore", 2, ":", "Earlier items, Ignore")]
    cols = [("Answer strength\n(nats above absent answers)", [("answer", *x) for x in two]),
            ("Skip-word strength\n(nats above absent answers)", [("skip", *x) for x in two]),
            ("Ignore lists: in the top 5\n(share of lists)",
             [("top5_answer", "target, ignore", 0, "-", "Answer"), ("top5_skip", "target, ignore", 3, "-", "Skip word"),
              ("top5_both", "target, ignore", 4, "--", "Both")]),
            ("Answer vs start of a skipped line\n(nats, above 0 = answer ahead)", [("margin", *x) for x in two[:2]])]
    fig, axes = plt.subplots(4, 4, figsize=(19, 16), sharex=True)
    base = res[(res["type"] == "word") & (res["outcome"] == "followed") & (res["prefix"] == args.prefix)]
    for i, (site, order, title) in enumerate(R):
        for j, (ylabel, lines) in enumerate(cols):
            ax = axes[i, j]
            if j == 3 and site == "resp_number":  # the next token there is the "." either way
                ax.axis("off")
                continue
            ax.axhline(0, color="#9c9b94", linewidth=0.9)
            for m, name, k, ls, label in lines:
                r = base[(base["site"] == site) & (base["order"] == order) & (base["measure"] == m) & (base["contrast"] == name)]
                if r.empty:
                    continue
                ax.fill_between(r["layer"], r["lo"], r["hi"], color=SERIES_COLORS[k], alpha=0.14, linewidth=0)
                ax.plot(r["layer"], r["mean"], color=SERIES_COLORS[k], linestyle=ls, linewidth=1.9, label=label,
                        marker=SERIES_MARKERS[k] if ls == "-" else None, markersize=3.5)
                if name == "target, ignore":
                    n = f"{r['n'].max()} lists, {r['n_base_lists'].max()} base lists"
            ax.set_ylabel(ylabel, fontsize=9)
            if j == 0:
                ax.set_title(f"{title}\n({n})", fontsize=10, loc="left")
            if j == 2:
                ax.set_ylim(-0.03, 1.02)
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
            ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
            ax.tick_params(labelbottom=True)
            _style_axes(ax)
    for j in (0, 1):
        lim = [a.get_ylim() for a in axes[:, j]]
        for a in axes[:, j]:
            a.set_ylim(min(x[0] for x in lim), max(x[1] for x in lim))
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    whose = "Don't ignore" if args.prefix == "dont" else "Ignore"
    fig.suptitle(f"Logit lens in the reply, both conditions after the same text (the {whose} reply up to the target), where "
                 "Ignore was followed\n(Llama 3.1 8B, word answers; 95% CI over base lists)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = args.out_dir / f"ndif_lens_reply{'' if args.prefix == 'dont' else '_ignprefix'}.png"
    fig.savefig(out, dpi=120)
    print("Wrote", out)


if __name__ == "__main__":
    main()
