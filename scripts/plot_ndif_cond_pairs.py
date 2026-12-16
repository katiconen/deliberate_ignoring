"""Matched lists in all four conditions: how different is the target inside the model, layer by layer?

Like plot_ndif_pairs.py (Ignore vs Do not ignore), but for every pair of the four conditions. The Ignore /
Do-not-ignore lists and the Reference / Replace lists were made from the same base lists and wordings, so the
four lists of one (base list, wording) differ only in the gate line. For each pair of conditions (A, B) and a
position present in both lists, the difference is
    ||a_A - a_B|| / ||a_B||
of the residual stream at each saved layer, averaged over base list x wording (95% CI: mean +- 1.96 SE).

Positions (the target only): its instruction line in the prompt (instr_end) and the token just before its answer
(answer_start; only lists that both wrote a line for the target).

Groups (gate_followed from score_gating.py's trials CSVs):
  B = Do not ignore:  by A's outcome (A's gate followed / not followed), as in plot_ndif_pairs.py.
  both gated:         both followed / both not followed (mixed pairs count only in "all").

Writes to --out-dir, one set per --set:
  ndif_cond_pairs_<set>_instr_end.png     rows = condition pairs, columns = gate first / target first
  ndif_cond_pairs_<set>_answer_start.png  the same at the answer
  ndif_cond_pairs_<set>_overview.png      all pairs, all lists, on shared axes
  ndif_cond_pairs_<set>.csv               the numbers

Example:
    python scripts/plot_ndif_cond_pairs.py --set full
    python scripts/plot_ndif_cond_pairs.py --set mid
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402

NAMES = {"ignore": "Ignore", "dont_ignore": "Do not ignore", "reference": "Reference", "replace": "Replace"}
PAIRS = [("ignore", "dont_ignore"), ("reference", "dont_ignore"), ("replace", "dont_ignore"),
         ("reference", "ignore"), ("replace", "ignore"), ("replace", "reference")]
KINDS = [("instr_end", "Target's instruction line (prompt)"), ("answer_start", "Just before the target's answer")]
ORDERS = [("gate first", "Gate listed first"), ("target first", "Target listed first")]
SETS = {"full": ("ignore_full", "refrep_full"), "mid": ("ignore_mid", "refrep_mid")}


def load_targets(acts_dir):
    """Index rows and activations [n, layers, d] (float32) for the target's instr_end / answer_start only."""
    acts_dir = Path(acts_dir)
    idx = pd.read_csv(acts_dir / "index.csv").drop_duplicates(["run", "row"], keep="last")
    idx = idx[idx["kind"].isin([k for k, _ in KINDS]) & (idx["item"] == idx["target_pos"])]
    groups, parts = [], []
    for run, g in idx.groupby("run", sort=False):
        a = np.load(acts_dir / f"{run}.npy", mmap_mode="r")
        groups.append(g)
        parts.append(np.asarray(a[g["row"].to_numpy()], dtype=np.float32))
    idx = pd.concat(groups, ignore_index=True)
    idx["pair"] = idx["base_list"].astype(str) + "_" + idx["wording_id"].str.rsplit("_", n=1).str[-1]
    meta = json.loads((acts_dir / "meta.json").read_text())
    return idx, np.concatenate(parts), meta["layers"]


def outcomes(trials_paths):
    t = pd.concat([pd.read_csv(p) for p in trials_paths], ignore_index=True)
    t["pair"] = t["base_list"].astype(str) + "_" + t["wording_id"].astype(str).str.rsplit("_", n=1).str[-1]
    return t.pivot_table(index="pair", columns="condition", values="gate_followed", aggfunc="first")


def pair_diffs(idx, acts, out, a_cond, b_cond):
    key = ["pair", "kind"]
    ia = idx[idx["condition"] == a_cond].reset_index().set_index(key)["index"]
    ib = idx[idx["condition"] == b_cond].reset_index().set_index(key)["index"]
    both = ia.index.intersection(ib.index)
    i, j = ia.loc[both].to_numpy(), ib.loc[both].to_numpy()
    d = np.linalg.norm(acts[i] - acts[j], axis=2) / np.linalg.norm(acts[j], axis=2)
    df = pd.DataFrame(both.to_list(), columns=key)
    df[["gate_pos", "target_pos"]] = idx.loc[i, ["gate_pos", "target_pos"]].to_numpy()
    df["order"] = np.where(df["gate_pos"] < df["target_pos"], "gate first", "target first")
    fa = out.reindex(df["pair"])[a_cond].to_numpy()
    if b_cond == "dont_ignore":
        groups = [("followed", f"{NAMES[a_cond]} followed"), ("not followed", f"{NAMES[a_cond]} not followed")]
        df["group"] = np.where(fa == 1, "followed", np.where(fa == 0, "not followed", "unscored"))
    else:
        fb = out.reindex(df["pair"])[b_cond].to_numpy()
        groups = [("followed", "Both followed"), ("not followed", "Both not followed")]
        df["group"] = np.where((fa == 1) & (fb == 1), "followed",
                               np.where((fa == 0) & (fb == 0), "not followed", "mixed"))
    return df, d, [("all", "All lists")] + groups


def summarize(sel, d, layers, groups):
    rows = []
    for g, label in groups:
        s = sel if g == "all" else sel[sel["group"] == g]
        x = d[s.index]
        n = len(x)
        m = x.mean(0) if n else np.full(len(layers), np.nan)
        se = x.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(len(layers), np.nan)
        rows += [{"group": g, "label": label, "layer": L, "n": n, "mean": m[k],
                  "lo": m[k] - 1.96 * se[k], "hi": m[k] + 1.96 * se[k]} for k, L in enumerate(layers)]
    return pd.DataFrame(rows)


def draw(ax, s, color, marker, label):
    if s.empty or s["n"].iloc[0] == 0:
        return
    ax.fill_between(s["layer"], s["lo"], s["hi"], color=color, alpha=0.15, linewidth=0)
    ax.plot(s["layer"], s["mean"], color=color, marker=marker, markersize=5, linewidth=2,
            label=f"{label} (n = {s['n'].iloc[0]})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=list(SETS), default="full")
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/cond_pairs"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parts, layers = [], None
    for name in SETS[args.set]:
        idx, acts, layers = load_targets(Path("results/ndif_acts") / name)
        parts.append((idx, acts))
    offset = len(parts[0][0])
    idx = pd.concat([parts[0][0], parts[1][0]], ignore_index=True)
    acts = np.concatenate([parts[0][1], parts[1][1]])
    assert len(idx) == offset + len(parts[1][0])
    out = outcomes([Path(f"results/ndif_{n}_trials.csv") for n in SETS[args.set]])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    table = []
    for a_cond, b_cond in PAIRS:
        df, d, groups = pair_diffs(idx, acts, out, a_cond, b_cond)
        for kind, _ in KINDS:
            for order, _ in ORDERS:
                sel = df[(df["kind"] == kind) & (df["order"] == order)]
                table.append(summarize(sel, d, layers, groups).assign(a=a_cond, b=b_cond, kind=kind, order=order))
    t = pd.concat(table, ignore_index=True)
    t.to_csv(args.out_dir / f"ndif_cond_pairs_{args.set}.csv", index=False)

    for kind, ktitle in KINDS:
        # Axis range per position, set by groups of 10+ lists (smaller groups' CIs may run off the top).
        tk = t[(t["kind"] == kind) & (t["n"] >= 10)]
        ymax = np.ceil(np.nanmax(tk["hi"].to_numpy()) * 1.05 * 10) / 10
        fig, axes = plt.subplots(len(PAIRS), len(ORDERS), figsize=(11, 3.1 * len(PAIRS)), sharex=True, sharey=True)
        for r, (a_cond, b_cond) in enumerate(PAIRS):
            for c, (order, otitle) in enumerate(ORDERS):
                ax = axes[r, c]
                s = t[(t["a"] == a_cond) & (t["b"] == b_cond) & (t["kind"] == kind) & (t["order"] == order)]
                for k, g in enumerate(["all", "followed", "not followed"]):
                    sg = s[s["group"] == g]
                    if len(sg):
                        draw(ax, sg, SERIES_COLORS[k], SERIES_MARKERS[k], sg["label"].iloc[0])
                ax.set_title(f"{NAMES[a_cond]} vs {NAMES[b_cond]}: {otitle.lower()}", fontsize=10)
                ax.legend(fontsize=7.5, frameon=False, loc="upper left")
                _style_axes(ax)
                ax.set_xticks(layers)
                ax.set_ylim(0, ymax)
                if c == 0:
                    ax.set_ylabel("Relative difference", fontsize=9)
                if r == len(PAIRS) - 1:
                    ax.set_xlabel("Layer", fontsize=9)
        fig.suptitle(f"{ktitle}: matched lists in two conditions ({args.set} set)\n"
                     "(Llama 3.1 8B; ||A - B|| / ||B||; 95% CI)", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(args.out_dir / f"ndif_cond_pairs_{args.set}_{kind}.png", dpi=130)
        plt.close(fig)

    ymax = np.nanmax(t.loc[t["group"] == "all", "hi"].to_numpy()) * 1.05
    fig, axes = plt.subplots(len(KINDS), len(ORDERS), figsize=(11, 8), sharex=True, sharey=True)
    for r, (kind, ktitle) in enumerate(KINDS):
        for c, (order, otitle) in enumerate(ORDERS):
            ax = axes[r, c]
            for k, (a_cond, b_cond) in enumerate(PAIRS):
                s = t[(t["a"] == a_cond) & (t["b"] == b_cond) & (t["kind"] == kind) & (t["order"] == order)
                      & (t["group"] == "all")]
                draw(ax, s, SERIES_COLORS[k], SERIES_MARKERS[k], f"{NAMES[a_cond]} vs {NAMES[b_cond]}")
            ax.set_title(f"{ktitle}\n{otitle}", fontsize=10)
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
            _style_axes(ax)
            ax.set_xticks(layers)
            ax.set_ylim(0, ymax)
            if c == 0:
                ax.set_ylabel("Relative difference", fontsize=9)
            if r == len(KINDS) - 1:
                ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle(f"All condition pairs, all lists ({args.set} set)\n(Llama 3.1 8B; ||A - B|| / ||B||; 95% CI)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(args.out_dir / f"ndif_cond_pairs_{args.set}_overview.png", dpi=150)
    plt.close(fig)
    print("Wrote figures and CSV to", args.out_dir)


if __name__ == "__main__":
    main()
