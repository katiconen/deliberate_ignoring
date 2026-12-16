"""Logit lens with the target at item 1, where Ignore is never followed, against later targets that also precede the gate.

Reply sites come from ndif_lens_reply.py (--target-one for item 1), prompt sites (target's line, gate line, prompt end)
from ndif_lens.py on both conditions. Measures as in plot_ndif_lens_reply.py; the prompt sites use the shorter skip-word
list of plot_ndif_lens_ignore.py, so sizes are comparable within a site, not between prompt and reply.

Groups: target at 1 (never followed); target at 4-13 and followed; target at 4-13 and not followed. "Item 1, not the
target" = item 1 of Ignore lists with a later target, in the same reply text: what its number and "." look like normally.

Example:
    python scripts/plot_ndif_lens_first.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from plot_ndif_lens_ignore import boot, load_pairs  # noqa: E402
from plot_ndif_lens_reply import fmt, gap, load  # noqa: E402

BAND = slice(20, 29)
OUT = Path("results/ndif_analysis/lens")
GROUPS = ["target 1", "later, followed", "later, not followed"]


def data(tok):
    cache = Path("results/ndif_lens/reply_first/pairs.pkl")
    load(cache.parent, tok, first=True).to_pickle(cache)
    later = pd.read_pickle("results/ndif_lens/reply/pairs.pkl")
    reply = pd.concat([pd.read_pickle(cache), later[later["prefix"] == "dont"]])
    prompt = load_pairs(Path("results/ndif_lens/full_both"), Path("designs/ndif_ignore_full.jsonl"),
                        Path("results/ndif_ignore_full_items.csv"), Path("results/ndif_ignore_full_trials.csv"))
    prompt = prompt[prompt["site"].isin(["line_end", "gate_end", "prompt_end"])]
    d = pd.concat([reply, prompt], ignore_index=True)
    d["group"] = np.where(d["target_pos"] == 1, "target 1", "later, " + d["outcome"])
    return d


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(json.loads(Path("results/ndif_lens/reply/meta.json").read_text(encoding="utf-8"))["model_id"])
    d = data(tok)
    tf = d[d["target"] & (d["order"] == "target first") & d["group"].isin(GROUPS)]
    other1 = d[~d["target"] & (d["item"] == 1) & (d["target_pos"] > 1) & d["site"].isin(["resp_number", "resp_dot"])]

    for typ in ("word", "number"):
        for site in ("line_end", "gate_end", "prompt_end", "resp_number", "resp_dot"):
            print(f"\n=== {typ} answers, {site} (layers 20-28): Ignore | Don't ignore | difference")
            rows = [(g, tf[(tf["group"] == g) & (tf["site"] == site) & (tf["type"] == typ)]) for g in GROUPS]
            rows.append(("item 1, not target", other1[(other1["site"] == site) & (other1["type"] == typ)]))
            for g, t in rows:
                if len(t) < 5:
                    continue
                for m in ("skip", "answer"):
                    X, b = np.stack(t[m].to_numpy())[:, :, BAND].mean(2), t["base_list"].to_numpy()
                    print(f"  {g:20} {m:6} {fmt(X[:, 0], b)} | {fmt(X[:, 1], b)} | {fmt(X[:, 0] - X[:, 1], b)}")
                if "top5_skip" in t and site.startswith("resp"):
                    s = np.stack(t["top5_skip"].to_numpy())[:, :, BAND].any(2).mean(0)
                    top = [pd.Series([tok.decode([int(x[c, 24])]) for x in t["top1"]]).value_counts().head(6).to_dict() for c in (0, 1)]
                    last = np.stack(t["margin"].to_numpy())[:, :, -1]
                    print(f"  {'':20} skip word in top 5: Ignore {s[0]:.2f}, Don't {s[1]:.2f}; top token L24: {top[0]} | {top[1]}")
                    if site == "resp_dot":
                        print(f"  {'':20} layer-31 log P(answer) - log P(skip start), Ignore: {fmt(last[:, 0], t['base_list'])}")
            for other in GROUPS[1:]:  # target 1 minus each later group
                t = tf[(tf["site"] == site) & (tf["type"] == typ) & tf["group"].isin(["target 1", other])]
                f = (t["group"] == "target 1").to_numpy()
                for m in ("skip", "answer"):
                    X = np.stack(t[m].to_numpy())[:, :, BAND].mean(2)
                    if min(f.sum(), (~f).sum()) > 4:
                        print(f"  target 1 minus {other}, {m}: Ignore {gap(X[:, 0], f, t['base_list'].to_numpy())}; "
                              f"difference {gap(X[:, 0] - X[:, 1], f, t['base_list'].to_numpy())}")
    print("\n=== by target position and wording, all answer types: Ignore - Don't ignore, skip words")
    for site in ("gate_end", "prompt_end", "resp_number", "resp_dot"):
        t = tf[tf["site"] == site]
        X = pd.Series([(x[0] - x[1])[BAND].mean() for x in t["skip"]], index=t.index)
        print(site, X.groupby([t["target_pos"], t["wording"]]).mean().unstack().round(1).assign(n=t.groupby("target_pos").size()).to_string(), sep="\n")
    t1 = tf[(tf["group"] == "target 1") & (tf["site"] == "resp_number")]
    X = pd.Series([(x[0] - x[1])[BAND].mean() for x in t1["skip"]], index=t1.index)
    print("target 1, number, skip difference by gate position:", X.groupby(t1["gate_pos"]).mean().round(2).to_dict())

    cells = [("resp_number", "skip", "Target's number: skip words"), ("resp_dot", "skip", '"." after it: skip words'),
             ("resp_dot", "answer", '"." after it: answer')]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    out = []
    for j, (site, m, title) in enumerate(cells):
        for i, kind in enumerate(("Ignore", "Ignore - Don't ignore")):
            ax = axes[i, j]
            ax.axhline(0, color="#9c9b94", linewidth=0.9)
            c = tf[(tf["site"] == site) & (tf["type"] == "word")]
            sets = [(g, c[c["group"] == g], k, "-") for k, g in enumerate(GROUPS)]
            if i == 0:
                sets.append(("item 1, not the target", other1[(other1["site"] == site) & (other1["type"] == "word")], 3, ":"))
            for g, t, k, ls in sets:
                X = np.stack(t[m].to_numpy())
                r = boot(X[:, 0] if i == 0 else X[:, 0] - X[:, 1], t["base_list"].to_numpy())
                label = {"target 1": "Target at 1 (never followed)", "later, followed": "Target at 4-13, followed",
                         "later, not followed": "Target at 4-13, not followed"}.get(g, "Item 1, not the target")
                ax.fill_between(range(32), r[1], r[2], color=SERIES_COLORS[k], alpha=0.14, linewidth=0)
                ax.plot(range(32), r[0], color=SERIES_COLORS[k], linestyle=ls, linewidth=1.9, markersize=3.5,
                        marker=SERIES_MARKERS[k] if ls == "-" else None, label=f"{label} ({r[3]} lists, {r[4]} base lists)")
                out += [{"site": site, "measure": m, "kind": kind, "group": g, "layer": L, "mean": r[0][L], "lo": r[1][L],
                         "hi": r[2][L], "n": r[3], "n_base_lists": r[4]} for L in range(32)]
            ax.set_title(f"{title}, {kind}", fontsize=10, loc="left")
            ax.set_ylabel("Nats above absent answers" if i == 0 else "Nats", fontsize=9)
            ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
            ax.tick_params(labelbottom=True)
            ax.legend(fontsize=7.5, frameon=False, loc="lower left" if (i, j) == (1, 2) else "upper left")
            _style_axes(ax)
            if not (i == 1 and j == 2):
                ax.set_ylim(top=ax.get_ylim()[1] * 1.25)
    for ax in axes[1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle("Logit lens in the reply, target before the gate: target at item 1 vs later (Llama 3.1 8B, word answers; "
                 "95% CI over base lists)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pd.DataFrame(out).to_csv(OUT / "ndif_lens_first.csv", index=False)
    fig.savefig(OUT / "ndif_lens_first.png", dpi=120)
    print("Wrote", OUT / "ndif_lens_first.png")


if __name__ == "__main__":
    main()
