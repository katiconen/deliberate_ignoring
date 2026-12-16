"""Do the gates move the target in the same direction? Cosine similarity of difference vectors.

The four lists of a base list x wording ("list") differ only in the gate line. A contrast A - B is the vector
a_A - a_B at the same position (residual stream, each saved layer). Two comparisons:

  same list, disjoint contrasts: cos(A - B, C - D) within one list, where {A, B, C, D} are the four conditions.
      Contrasts that share a condition (e.g. Ignore - DNI and Replace - DNI) are biased upward: whatever is
      particular to the shared run (its gate text, even numerical noise) is in both. Disjoint contrasts avoid
      this. The three ways to split the four conditions:
          (Ignore - Do not ignore) . (Replace - Reference)
          (Ignore - Reference)     . (Replace - Do not ignore)
          (Ignore - Replace)       . (Reference - Do not ignore)
      The first two ask whether Ignore and Replace move the target the same way relative to the two gates that
      leave it to be answered normally. Also at the item before the target (instruction line; skipped when that
      item is the gate), which is after the gate too, as a control for similarity that is not about the target.
  other lists: cos(d_X of a list, d_Y of other lists), d_X = a_X - a_DoNotIgnore, averaged over lists from a
      different base list AND a different wording number (no shared gate text or run): the direction common to
      all lists. X = Y gives how consistent a condition's own direction is; X != Y how much the common directions
      of two conditions overlap. overlap = cos(X, Y) / sqrt(cos(X, X) cos(Y, Y)) corrects for consistency (left
      empty where either cos(X, X) or cos(Y, Y) is below 0.1).

Positions: the target's instruction line, gate first (with the target first the prompt is the same up to the
target, so differences there are numerical noise), and just before the target's answer (lists where all four
wrote a line for the target), gate first and target first. Groups for the same-list comparison: all lists /
Ignore and Replace both followed / both not followed (gate_followed from score_gating.py; Reference / Replace
unjudged). Mean over lists, 95% CI clustered by base list (base-list means, +- 1.96 SE).

Writes to --out-dir:
  ndif_cond_dirs_<set>.png         rows = position; columns = same list (disjoint contrasts) / other lists
  ndif_cond_dirs_<set>_groups.png  instruction line, gate first: same-list contrasts by outcome
  ndif_cond_dirs_<set>.csv         (compare = same list / other lists / overlap)

Example:
    python scripts/plot_ndif_cond_directions.py --set full
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from plot_ndif_cond_pairs import NAMES, SETS, outcomes  # noqa: E402

SHORT = {"ignore": "Ign", "dont_ignore": "DNI", "reference": "Ref", "replace": "Rep"}
DISJOINT = [(("ignore", "dont_ignore"), ("replace", "reference")),
            (("ignore", "reference"), ("replace", "dont_ignore")),
            (("ignore", "replace"), ("reference", "dont_ignore"))]
CROSS = [("ignore", "replace"), ("ignore", "reference"), ("replace", "reference")]
SELF = ["ignore", "reference", "replace"]
PANELS = [("instr_end", "gate first", "Target's instruction line, gate first"),
          ("answer_start", "gate first", "Just before the target's answer, gate first"),
          ("answer_start", "target first", "Just before the target's answer, target first")]


def cname(c):
    return f"({SHORT[c[0]]} - {SHORT[c[1]]})"


def load_rows(acts_dir):
    """instr_end rows at the target and the item before it, answer_start rows at the target (float32)."""
    acts_dir = Path(acts_dir)
    idx = pd.read_csv(acts_dir / "index.csv").drop_duplicates(["run", "row"], keep="last")
    off = idx["item"] - idx["target_pos"]
    keep = ((idx["kind"] == "instr_end") & off.isin([0, -1]) & (idx["item"] != idx["gate_pos"])) | \
           ((idx["kind"] == "answer_start") & (off == 0))
    idx = idx[keep].assign(offset=off[keep].astype(int))
    groups, parts = [], []
    for run, g in idx.groupby("run", sort=False):
        a = np.load(acts_dir / f"{run}.npy", mmap_mode="r")
        groups.append(g)
        parts.append(np.asarray(a[g["row"].to_numpy()], dtype=np.float32))
    idx = pd.concat(groups, ignore_index=True)
    idx["wording"] = idx["wording_id"].str.rsplit("_", n=1).str[-1]
    idx["pair"] = idx["base_list"].astype(str) + "_" + idx["wording"]
    return idx, np.concatenate(parts), json.loads((acts_dir / "meta.json").read_text())["layers"]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def four(idx, acts, kind, offset, order):
    """Lists with the position in all four conditions: (meta, {condition: activations [n, layers, d]})."""
    sel = idx[(idx["kind"] == kind) & (idx["offset"] == offset)]
    sel = sel[(sel["gate_pos"] < sel["target_pos"]) == (order == "gate first")]
    pos = {c: sel[sel["condition"] == c].reset_index().set_index("pair")["index"] for c in NAMES}
    common = pos["dont_ignore"].index
    for c in SELF:
        common = common.intersection(pos[c].index)
    meta = idx.loc[pos["dont_ignore"].loc[common].to_numpy(), ["base_list", "wording"]].reset_index(drop=True)
    meta["pair"] = common.to_list()
    return meta, {c: acts[pos[c].loc[common].to_numpy()] for c in NAMES}


def other_lists(meta, ux, uy):
    """Per list i: mean over lists j (different base list and different wording) of cos(ux[i], uy[j])."""
    b_arr, w_arr = meta["base_list"].to_numpy(), meta["wording"].to_numpy()
    tot = uy.sum(0)
    sw = {w: uy[w_arr == w].sum(0) for w in np.unique(w_arr)}
    sb = {b: uy[b_arr == b].sum(0) for b in np.unique(b_arr)}
    out = np.zeros(ux.shape[:2])
    for i, (b, w) in enumerate(zip(b_arr, w_arr)):
        both = (b_arr == b) & (w_arr == w)
        s = tot - sw[w] - sb[b] + uy[both].sum(0)
        n = len(meta) - (w_arr == w).sum() - (b_arr == b).sum() + both.sum()
        out[i] = np.einsum("ld,ld->l", ux[i], s) / n
    return out


def summarize(meta, vals, layers, **tags):
    """Mean over lists, CI clustered by base list."""
    if len(meta) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(vals, columns=layers).assign(base_list=meta["base_list"].to_numpy())
    bm = df.groupby("base_list")[layers].mean()
    m, k = df[layers].mean(), len(bm)
    se = bm.std(ddof=1) / np.sqrt(k) if k > 1 else m * np.nan
    return pd.DataFrame({"layer": layers, "n": len(df), "n_base": k, "mean": m.to_numpy(),
                         "lo": (m - 1.96 * se).to_numpy(), "hi": (m + 1.96 * se).to_numpy()}).assign(**tags)


def compute(idx, acts, layers, out):
    rows = []
    for kind, order, _ in PANELS:
        for offset in ([0, -1] if kind == "instr_end" else [0]):
            meta, a = four(idx, acts, kind, offset, order)
            f = out.reindex(meta["pair"])
            fi, fr = f["ignore"].to_numpy(), f["replace"].to_numpy()
            groups = [("all", np.ones(len(meta), bool)), ("followed", (fi == 1) & (fr == 1)),
                      ("not followed", (fi == 0) & (fr == 0))]
            for c1, c2 in DISJOINT:
                cos = np.einsum("nld,nld->nl", unit(a[c1[0]] - a[c1[1]]), unit(a[c2[0]] - a[c2[1]]))
                for g, gm in groups:
                    rows.append(summarize(meta[gm].reset_index(drop=True), cos[gm], layers, kind=kind,
                                          order=order, offset=offset, compare="same list", group=g,
                                          what=f"{cname(c1)} . {cname(c2)}"))
            if offset:
                continue
            d = {c: unit(a[c] - a["dont_ignore"]) for c in SELF}
            for x, y in [(c, c) for c in SELF] + CROSS:
                rows.append(summarize(meta, other_lists(meta, d[x], d[y]), layers, kind=kind, order=order,
                                      offset=0, compare="other lists", group="all", what=f"{SHORT[x]} . {SHORT[y]}"))
    t = pd.concat(rows, ignore_index=True)
    # Overlap of the common directions: cross / sqrt(self x self), per layer (point estimates).
    ol = t[t["compare"] == "other lists"].set_index(["kind", "order", "what", "layer"])["mean"]
    extra = []
    for kind, order, _ in PANELS:
        for x, y in CROSS:
            for L in layers:
                sx, sy = ol[(kind, order, f"{SHORT[x]} . {SHORT[x]}", L)], ol[(kind, order, f"{SHORT[y]} . {SHORT[y]}", L)]
                # Undefined when either condition has little consistent direction across lists.
                v = ol[(kind, order, f"{SHORT[x]} . {SHORT[y]}", L)] / np.sqrt(sx * sy) if min(sx, sy) >= 0.1 else np.nan
                extra.append({"layer": L, "mean": v, "kind": kind, "order": order, "offset": 0,
                              "compare": "overlap", "group": "all", "what": f"{SHORT[x]} . {SHORT[y]}"})
    return pd.concat([t, pd.DataFrame(extra)], ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=list(SETS), default="full")
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/cond_pairs"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded = [load_rows(Path("results/ndif_acts") / n) for n in SETS[args.set]]
    layers = loaded[0][2]
    idx = pd.concat([l[0] for l in loaded], ignore_index=True)
    acts = np.concatenate([l[1] for l in loaded])
    out = outcomes([Path(f"results/ndif_{n}_trials.csv") for n in SETS[args.set]])
    t = compute(idx, acts, layers, out)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out_dir / f"ndif_cond_dirs_{args.set}.csv", index=False)

    def pick(**kw):
        s = t
        for k, v in kw.items():
            s = s[s[k] == v]
        return s

    def line(ax, s, color, marker, label, ls="-"):
        if s.empty:
            return
        ax.fill_between(s["layer"], s["lo"], s["hi"], color=color, alpha=0.12, linewidth=0)
        ax.plot(s["layer"], s["mean"], color=color, marker=marker, markersize=4.5, linewidth=1.8, linestyle=ls,
                label=f"{label} (n = {int(s['n'].iloc[0])})")

    def finish(ax, title, ylabel, last):
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        _style_axes(ax)
        ax.set_xticks(layers)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9)
        if last:
            ax.set_xlabel("Layer", fontsize=9)

    fig, axes = plt.subplots(len(PANELS), 2, figsize=(13, 4.2 * len(PANELS)), sharex=True, sharey=True)
    for r, (kind, order, title) in enumerate(PANELS):
        ax = axes[r, 0]
        for k, (c1, c2) in enumerate(DISJOINT):
            w = f"{cname(c1)} . {cname(c2)}"
            line(ax, pick(kind=kind, order=order, offset=0, compare="same list", group="all", what=w),
                 SERIES_COLORS[k], SERIES_MARKERS[k], w)
            line(ax, pick(kind=kind, order=order, offset=-1, compare="same list", group="all", what=w),
                 SERIES_COLORS[k], SERIES_MARKERS[k], f"{w}, item before target", ":")
        finish(ax, f"{title}\nsame list, contrasts with no shared condition", "Cosine similarity",
               r == len(PANELS) - 1)
        ax = axes[r, 1]
        for k, x in enumerate(SELF):
            line(ax, pick(kind=kind, order=order, compare="other lists", what=f"{SHORT[x]} . {SHORT[x]}"),
                 ["#444444", "#888888", "#bbbbbb"][k], "x", f"({SHORT[x]} - DNI), same condition", "--")
        for k, (x, y) in enumerate(CROSS):
            line(ax, pick(kind=kind, order=order, compare="other lists", what=f"{SHORT[x]} . {SHORT[y]}"),
                 SERIES_COLORS[k + 3], SERIES_MARKERS[k + 3], f"({SHORT[x]} - DNI) . ({SHORT[y]} - DNI)")
        finish(ax, f"{title}\nother lists (different base list and wording)", None, r == len(PANELS) - 1)
    fig.suptitle(f"Do the gates move the target in the same direction? ({args.set} set)\n"
                 "(Llama 3.1 8B; cosine similarity of activation differences; 95% CI clustered by base list)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out_dir / f"ndif_cond_dirs_{args.set}.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(DISJOINT), figsize=(15, 4.4), sharey=True)
    for c, (c1, c2) in enumerate(DISJOINT):
        w = f"{cname(c1)} . {cname(c2)}"
        for k, (g, lab) in enumerate([("all", "All lists"), ("followed", "Ignore and Replace followed"),
                                      ("not followed", "Ignore and Replace not followed")]):
            line(ax := axes[c], pick(kind="instr_end", order="gate first", offset=0, compare="same list",
                                     group=g, what=w), SERIES_COLORS[k], SERIES_MARKERS[k], lab)
        finish(axes[c], w, "Cosine similarity, same list" if c == 0 else None, True)
    fig.suptitle(f"Target's instruction line, gate first: contrasts by outcome ({args.set} set)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(args.out_dir / f"ndif_cond_dirs_{args.set}_groups.png", dpi=140)
    plt.close(fig)
    print("Wrote figures and CSV to", args.out_dir)


if __name__ == "__main__":
    main()
