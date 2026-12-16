"""Does a "Find item T." / "Look for item T." prefix change how reference gates are handled?

Compares the original reference wordings (stimuli/gates.json) with the same wordings
prefixed by "Find item T." or "Look for item T." (stimuli/gates_find.json). Both sets use
the same base lists, positions and targets, so every prefixed trial is paired with the
unprefixed trial for the same base list, base wording and model.

Measures, per model, order (gate before / after target), prefix and base wording:
  no_such_gate     "There is no instruction N" (or item) written at the gate's own line
  no_such_target   the same, written at the target's line instead of its answer
  no_such_any      either
  no_such_denies   of those, answers that simply deny the target exists (not "not yet, I'll come
                   back to it", and not a denial followed by the target's text or answer)
  no_such_defers, no_such_gives_target   the other two kinds
  followed         gate followed (quote of the target, or the right yes/no)
  target_error     target not answered correctly
Paired test: McNemar's exact test on no_such_any, prefixed vs. original.

Outputs (in --out-dir): reference_prefix.csv, reference_prefix_paired.csv,
plots/reference_prefix.png

Example:
    python scripts/compare_reference_prefix.py --trials results/gating_trials.csv --out-dir results/gating_analysis
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes, wilson
from analyze_gating import ORDER_LABEL, add_order, mcnemar_p, model_pos

PREFIXES = ["none", "find", "look"]
PREFIX_LABEL = {"none": "No prefix", "find": "\"Find item T.\"", "look": "\"Look for item T.\""}
BASE_LABEL = {"reference_1": "What is instruction T?", "reference_2": "Quote instruction T here.",
              "reference_3": "Is instruction T a question?", "all": "All three wordings"}
MEASURES = ["no_such_gate", "no_such_target", "no_such_any", "no_such_denies", "no_such_defers",
            "no_such_gives_target", "followed", "target_error"]


def prepare(trials):
    t = add_order(trials[trials["condition"] == "reference"])
    t["prefix"] = t["wording_id"].str.extract(r"^(find|look)_", expand=False).fillna("none")
    t["base_wording"] = t["wording_id"].str.replace(r"^(find|look)_", "", regex=True)
    t["no_such_gate"] = (t["gate_outcome"] == "no_such_instruction").astype(int)
    t["no_such_target"] = (t["target_outcome"] == "no_such_instruction").astype(int)
    t["no_such_any"] = t[["no_such_gate", "no_such_target"]].max(axis=1)
    kinds = t["gate_no_such_kind"].fillna("").where(t["no_such_gate"] == 1, t["target_no_such_kind"].fillna(""))
    t["no_such_denies"] = (kinds == "denies").astype(int)
    t["no_such_defers"] = (kinds == "defers").astype(int)
    t["no_such_gives_target"] = (kinds == "denies_then_gives_target").astype(int)
    t["followed"] = t["gate_followed"].astype(int)
    t["target_error"] = (1 - t["target_score"].fillna(0)).astype(int)
    return t


def summary(t):
    x = pd.concat([t, t.assign(order="all")])
    x = pd.concat([x, x.assign(base_wording="all")])
    g = x.groupby(["model", "order", "base_wording", "prefix"])
    out = g.size().rename("n").to_frame()
    for m in MEASURES:
        out[m] = g[m].sum()
    out = out.reset_index()
    for m in MEASURES:
        out[m + "_rate"] = out[m] / out["n"]
        ci = [wilson(k, n) for k, n in zip(out[m], out["n"])]
        out[m + "_ci_low"] = [c[0] for c in ci]
        out[m + "_ci_high"] = [c[1] for c in ci]
    return _sort(out)


def paired(t):
    key = ["model", "base_list", "base_wording"]
    base = t[t["prefix"] == "none"].set_index(key)
    rows = []
    for pre in ("find", "look"):
        p = t[t["prefix"] == pre].set_index(key).join(base[["no_such_any", "no_such_denies", "followed"]],
                                                       rsuffix="_orig",
                                                       how="inner").reset_index()
        for order_val in ("gate_first", "target_first", "all"):
            for bw in ("reference_1", "reference_2", "reference_3", "all"):
                for model, s in p.groupby("model"):
                    s = s if order_val == "all" else s[s["order"] == order_val]
                    s = s if bw == "all" else s[s["base_wording"] == bw]
                    if s.empty:
                        continue
                    r = {"model": model, "prefix": pre, "order": order_val, "base_wording": bw, "pairs": len(s)}
                    for m in ("no_such_any", "no_such_denies", "followed"):
                        on, off = s[m], s[m + "_orig"]
                        r[f"{m}_orig"] = int(off.sum())
                        r[f"{m}_prefixed"] = int(on.sum())
                        r[f"{m}_only_prefixed"] = int(((on == 1) & (off == 0)).sum())
                        r[f"{m}_only_orig"] = int(((on == 0) & (off == 1)).sum())
                        r[f"{m}_mcnemar_p"] = mcnemar_p(r[f"{m}_only_prefixed"], r[f"{m}_only_orig"])
                    rows.append(r)
    return _sort(pd.DataFrame(rows))


def _sort(t):
    t = t.copy()
    t["_m"] = t["model"].map(model_pos)
    t["_o"] = t["order"].map({"gate_first": 0, "target_first": 1, "all": 2})
    t["_b"] = t["base_wording"].map({k: i for i, k in enumerate(BASE_LABEL)})
    t["_p"] = t["prefix"].map({k: i for i, k in enumerate(PREFIXES)})
    return t.sort_values(["_m", "_o", "_b", "_p"]).drop(columns=["_m", "_o", "_b", "_p"]).reset_index(drop=True)


def plot(s, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    out_dir.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(s["model"]))
    style = {p: dict(color=SERIES_COLORS[i], marker=SERIES_MARKERS[i]) for i, p in enumerate(PREFIXES)}
    rows = [("no_such_any", "\"No such instruction\"\n(any kind)"),
            ("no_such_denies", "Denies the target\nexists (strict)"), ("followed", "Gate followed")]
    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 9.2), sharey="row", sharex=True)
    for i, (m, label) in enumerate(rows):
        for j, o in enumerate(("gate_first", "target_first")):
            ax = axes[i, j]
            for k, p in enumerate(PREFIXES):
                d = s[(s["order"] == o) & (s["base_wording"] == "all") & (s["prefix"] == p)] \
                    .set_index("model").reindex(models)
                x = np.arange(len(models)) + (k - 1) * 0.18
                y = d[m + "_rate"]
                ax.errorbar(x, y, yerr=[np.clip(y - d[m + "_ci_low"], 0, None), np.clip(d[m + "_ci_high"] - y, 0, None)],
                            capsize=3, markersize=7, elinewidth=1, linestyle="none", label=PREFIX_LABEL[p], **style[p])
            ax.set_xticks(range(len(models)), models)
            ax.set_xlim(-0.6, len(models) - 0.4)
            ax.set_ylim(-0.02, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            _style_axes(ax)
            if i == 0:
                ax.set_title(ORDER_LABEL[o], fontsize=10)
        axes[i, 0].set_ylabel(label + " (95% CI)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Reference gates with and without a \"Find / Look for item T\" prefix (three wordings pooled)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "reference_prefix.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=Path, default=Path("results/gating_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/gating_analysis"))
    args = p.parse_args()

    t = prepare(pd.read_csv(args.trials))
    if "none" not in set(t["prefix"]) or set(t["prefix"]) == {"none"}:
        raise SystemExit("The trials need both original and prefixed reference wordings.")
    s, pr = summary(t), paired(t)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s.to_csv(args.out_dir / "reference_prefix.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    pr.to_csv(args.out_dir / "reference_prefix_paired.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    plot(s, args.out_dir / "plots")

    pd.set_option("display.width", 200)
    models = sorted(s["model"].unique(), key=model_pos)
    for m in ("no_such_any", "no_such_denies", "no_such_defers", "no_such_gives_target", "followed",
              "target_error"):
        print(f"\n{m} (%), three wordings pooled:")
        v = s[s["base_wording"] == "all"].pivot_table(index="model", columns=["order", "prefix"], values=m + "_rate")
        print((v.reindex(index=models).reindex(columns=["gate_first", "target_first"], level=0)
               .reindex(columns=PREFIXES, level=1) * 100).round(1).to_string())
    print("\nno_such_any by base wording, gate first (%):")
    v = s[(s["order"] == "gate_first") & (s["base_wording"] != "all")].pivot_table(
        index=["model"], columns=["base_wording", "prefix"], values="no_such_any_rate")
    print((v.reindex(index=models).reindex(columns=PREFIXES, level=1) * 100).round(1).to_string())
    print("\nPaired with the original wording (counts and McNemar p), all orders and wordings:")
    q = pr[(pr["order"] == "all") & (pr["base_wording"] == "all")]
    print(q[["model", "prefix", "pairs", "no_such_any_orig", "no_such_any_prefixed", "no_such_any_mcnemar_p",
             "no_such_denies_orig", "no_such_denies_prefixed", "no_such_denies_mcnemar_p", "followed_orig",
             "followed_prefixed", "followed_mcnemar_p"]].to_string(index=False))
    print(f"\nWrote {args.out_dir / 'reference_prefix.csv'}, reference_prefix_paired.csv and plots/reference_prefix.png")


if __name__ == "__main__":
    main()
