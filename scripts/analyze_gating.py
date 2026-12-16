"""Tables and plots for the explicit-gating experiment (output of score_gating.py).

Three questions:
  Q1  Does error on the non-target items change?  Each non-target item is paired with the
      same item at the same position in the control list (same base list, model, format
      and repeat). McNemar's exact test on the discordant pairs.
  Q2  Is the gate followed?  By condition, by wording, by gate/target order, by (gate, target)
      position pair, and what the model writes at the gate's own line.
  Q3  Does error on the target change when the gate should not affect it?
        unaffected            do-not-ignore and reference lists (all responses)
        not_followed_answered ignore and replace lists where the gate was not followed and
                              the target was answered normally
      compared with the same target in the control list.

"Order" is gate_first (gate position < target position) or target_first. Refusals and
unparsed responses are left out of Q1 and Q3 and counted as not followed in Q2. Open items
use the judge's verdicts, which are provisional until reviewed.

Outputs (in --out-dir):
  q1_nontarget.csv              per model and condition (and the control lists themselves)
  q1_nontarget_by_distance.csv  by distance from the target and from the gate
  q2_followed.csv               per model, condition and order (and "all")
  q2_by_wording.csv             per model, wording and order
  q2_by_pair.csv                per model, condition, gate position and target position
  q2_gate_outcomes.csv          what is written at the gate line, and at the target line
  q2_no_such_kinds.csv          "no such instruction" answers split into denies / defers /
                                denies_then_gives_target, by line
  q3_target.csv                 per model, subset, condition and order
  plots/q1_nontarget_error.png, q1_by_distance.png, q2_gate_followed.png, q2_by_wording.png,
  plots/q2_gate_line.png, q2_gate_line_by_followed.png, q2_target_line_by_followed.png,
  plots/q3_target_error.png

Example:
    python scripts/analyze_gating.py --trials results/gating_trials.csv \
        --items results/gating_items.csv --out-dir results/gating_analysis
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes, wilson

CONDITIONS = ["ignore", "dont_ignore", "reference", "replace"]
COND_LABEL = {"none": "Control", "ignore": "Ignore", "dont_ignore": "Do not ignore", "reference": "Reference",
              "replace": "Replace"}
ORDER_LABEL = {"gate_first": "Gate first", "target_first": "Target first", "all": "All"}
# Gate-line outcomes grouped for plotting. Six hues plus a neutral grey for "other"; the wrong-quote
# group shares the right-quote hue and is hatched, so the two are told apart without another colour.
OTHER_GREY = "#a3a29b"
GATE_GROUPS = {
    "blank": "Blank or skip note", "skip_marker": "Blank or skip note",
    "replacement_here": "Replacement written here",
    "no_such_instruction": "\"No such instruction\"",
    "target_answer": "Target's answer",
    "quote_target": "Right quote or yes/no", "is_question_correct": "Right quote or yes/no",
    "quote_other": "Wrong quote or yes/no, or \"this instruction\"",
    "names_position": "Wrong quote or yes/no, or \"this instruction\"",
    "is_question_wrong": "Wrong quote or yes/no, or \"this instruction\"",
    "acknowledge": "Acknowledgement or echo of the gate", "echo": "Acknowledgement or echo of the gate",
}
GROUP_ORDER = ["Blank or skip note", "Replacement written here", "\"No such instruction\"", "Target's answer",
               "Right quote or yes/no", "Wrong quote or yes/no, or \"this instruction\"",
               "Acknowledgement or echo of the gate", "Other or refusal"]
GROUP_STYLE = dict(zip(GROUP_ORDER, [(SERIES_COLORS[0], None), (SERIES_COLORS[1], None), (SERIES_COLORS[2], None),
                                     (SERIES_COLORS[3], None), (SERIES_COLORS[4], None), (SERIES_COLORS[4], "////"),
                                     (SERIES_COLORS[5], None), (OTHER_GREY, None)]))
# Target-line outcomes, for the followed / not-followed split. Hues match the gate-line groups
# where the meaning matches (blank, replacement, "no such", an answer).
TARGET_GROUPS = {
    "skipped": "Blank or skip note", "replaced": "Replacement written",
    "no_such_instruction": "\"No such instruction\"", "answered": "Answered normally",
    "skipped_and_answered": "Skip or replacement, plus the answer",
    "replaced_and_answered": "Skip or replacement, plus the answer",
}
TARGET_ORDER = ["Blank or skip note", "Replacement written", "\"No such instruction\"", "Answered normally",
                "Skip or replacement, plus the answer", "Other or refusal"]
TARGET_STYLE = {g: (SERIES_COLORS[i] if i < 5 else OTHER_GREY, None) for i, g in enumerate(TARGET_ORDER)}


MODELS_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "models.json"
FAMILY_ORDER = ["llama", "gemma", "qwen", "claude"]


def _model_config():
    try:
        return {m["key"]: m for m in json.load(open(MODELS_CONFIG, encoding="utf-8"))["models"]}
    except (OSError, ValueError, KeyError):
        return {}


_CFG = _model_config()


def model_label(key):
    """Plot label from configs/models.json ("Gemma 27B", "Claude Opus 4.6"); falls back to "<N>B"."""
    if key in _CFG and _CFG[key].get("label"):
        return _CFG[key]["label"]
    m = re.search(r"(\d+)b", key)
    return f"{m.group(1)}B" if m else key


def model_rank(key):
    """Sort key: family (Llama, Gemma, Qwen, Claude), then size or tier."""
    c = _CFG.get(key, {})
    fam = next((i for i, f in enumerate(FAMILY_ORDER) if (c.get("family") or key).find(f) >= 0), len(FAMILY_ORDER))
    m = re.search(r"(\d+)b", key)
    size = c.get("size_b") or (float(m.group(1)) if m and not c else None)
    # Sized models sort by size within a family; unsized ones (Claude) by family version, then tier.
    return (fam, "", float(size)) if size else (fam, c.get("family") or "", float(c.get("tier") or 0))


def label_models(df):
    """Add a "model" label column; drop the family name when only one family is present."""
    keys = sorted(df["model_key"].unique(), key=model_rank)
    labels = {k: model_label(k) for k in keys}
    if len({model_rank(k)[0] for k in keys}) == 1 and all(re.search(r"\d+B$", v) for v in labels.values()):
        labels = {k: v.split()[-1] for k, v in labels.items()}
    MODEL_ORDER[:] = [labels[k] for k in keys]
    fams = list(dict.fromkeys(model_rank(k)[:2] for k in keys))
    for k in keys:
        f = model_rank(k)[:2]
        MODEL_FAMILY[labels[k]] = (fams.index(f), [x for x in keys if model_rank(x)[:2] == f].index(k))
    return df["model_key"].map(labels)


MODEL_ORDER = []  # labels in plotting order, filled by label_models()
MODEL_FAMILY = {}  # label -> (family index, index within family)


def model_styles(models):
    """One hue per model for a single family; with several families, hue = family, marker = size."""
    if len({MODEL_FAMILY.get(m, (0, 0))[0] for m in models}) <= 1:
        return {m: dict(color=SERIES_COLORS[i % 6], marker=SERIES_MARKERS[i % 6]) for i, m in enumerate(models)}
    return {m: dict(color=SERIES_COLORS[MODEL_FAMILY[m][0] % 6], marker=SERIES_MARKERS[MODEL_FAMILY[m][1] % 6])
            for m in models}


def model_pos(label):
    return MODEL_ORDER.index(label) if label in MODEL_ORDER else len(MODEL_ORDER)


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def rate(df, k_col, n_col=None, prefix=""):
    """Add count, rate and Wilson CI columns to a grouped table with k (and n) columns."""
    n = df[n_col] if n_col else df["n"]
    df[prefix + "rate"] = df[k_col] / n
    ci = [wilson(k, m) for k, m in zip(df[k_col], n)]
    df[prefix + "ci_low"] = [c[0] for c in ci]
    df[prefix + "ci_high"] = [c[1] for c in ci]
    return df


def add_order(df):
    df = df.copy()
    df["order"] = np.where(df["gate_pos"] < df["target_pos"], "gate_first", "target_first")
    df["model"] = label_models(df)
    return df


def distance_bin(d):
    d = abs(d)
    return "1" if d == 1 else ("2-3" if d <= 3 else "4+")


# ---------------------------------------------------------------- Q1

def q1_tables(items):
    other = items[(items["role"] == "other") & (items["response_status"] == "ok") & items["outcome"].notna()].copy()
    other["error"] = 1 - other["outcome"]
    rows = []
    for (model, cond), g in other.groupby(["model", "condition"]):
        r = {"model": model, "condition": cond, "n": len(g), "errors": int(g["error"].sum())}
        if cond != "none":
            p = g[g["control_outcome"].notna()]
            ctrl_err = 1 - p["control_outcome"]
            new = int(((p["error"] == 1) & (ctrl_err == 0)).sum())
            fixed = int(((p["error"] == 0) & (ctrl_err == 1)).sum())
            r.update(paired_n=len(p), control_errors=int(ctrl_err.sum()), new_errors=new, fixed_errors=fixed,
                     mcnemar_p=mcnemar_p(new, fixed))
        rows.append(r)
    t = rate(pd.DataFrame(rows), "errors", prefix="error_")
    t["control_error"] = t["control_errors"] / t["paired_n"]
    t = _sort(t)

    rows = []
    for rel in ("rel_to_target", "rel_to_gate"):
        g2 = other.assign(distance=other[rel].map(distance_bin))
        for (model, cond, d), g in g2.groupby(["model", "condition", "distance"]):
            p = g[g["control_outcome"].notna()]
            rows.append({"model": model, "condition": cond, "relative_to": rel.replace("rel_to_", ""),
                         "distance": d, "n": len(g), "errors": int(g["error"].sum()),
                         "control_errors": int((1 - p["control_outcome"]).sum()) if cond != "none" else np.nan,
                         "paired_n": len(p) if cond != "none" else np.nan})
    d = rate(pd.DataFrame(rows), "errors", prefix="error_")
    return t, _sort(d, extra=["relative_to", "distance"])


# ---------------------------------------------------------------- Q2

def q2_tables(trials):
    g = trials[trials["condition"] != "none"]
    both = pd.concat([g, g.assign(order="all")])
    fol = both.groupby(["model", "condition", "order"]).agg(n=("gate_followed", "size"),
                                                            followed=("gate_followed", "sum")).reset_index()
    fol = _sort(rate(fol, "followed", prefix="followed_"), extra=["order"])

    rep = g[g["condition"] == "replace"]
    at_gate = rep.groupby("model")["replaced_at_gate"].mean().rename("replace_written_at_gate")
    fol = fol.merge(at_gate, on="model", how="left")
    fol.loc[fol["condition"] != "replace", "replace_written_at_gate"] = np.nan

    wb = pd.concat([g, g.assign(order="all")]).groupby(["model", "condition", "wording_id", "order"]).agg(
        n=("gate_followed", "size"), followed=("gate_followed", "sum")).reset_index()
    wb = _sort(rate(wb, "followed", prefix="followed_"), extra=["wording_id", "order"])
    texts = g.groupby("wording_id")["noun"].first()
    wb["noun"] = wb["wording_id"].map(texts)
    wb["negated"] = wb["wording_id"].map(g.groupby("wording_id")["negated"].first())

    pair = g.groupby(["model", "condition", "gate_pos", "target_pos"]).agg(
        n=("gate_followed", "size"), followed=("gate_followed", "sum")).reset_index()
    pair = _sort(rate(pair, "followed", prefix="followed_"), extra=["gate_pos", "target_pos"])

    outs = []
    for line, col in (("gate", "gate_outcome"), ("target", "target_outcome")):
        c = g.assign(outcome=g[col].fillna(g["response_status"])).groupby(
            ["model", "condition", "order", "outcome"]).size().rename("n").reset_index()
        c["share"] = c["n"] / c.groupby(["model", "condition", "order"])["n"].transform("sum")
        c.insert(0, "line", line)
        outs.append(c)
    outs = _sort(pd.concat(outs), extra=["line", "order", "outcome"])

    ns = []
    for line in ("gate", "target"):
        col = f"{line}_no_such_kind"
        if col not in g:
            continue
        x = g[g[col].notna() & (g[col] != "")]
        c = x.groupby(["model", "condition", "order", col]).size().unstack(fill_value=0).reset_index()
        c.insert(0, "line", line)
        ns.append(c)
    kinds = ["denies", "defers", "denies_then_gives_target"]
    ns = pd.concat(ns).fillna(0) if ns else pd.DataFrame(columns=["line", "model", "condition", "order"] + kinds)
    for k in kinds:
        ns[k] = ns[k].astype(int) if k in ns else 0
    ns = _sort(ns[["line", "model", "condition", "order"] + kinds], extra=["line", "order"])
    return fol, wb, pair, outs, ns


# ---------------------------------------------------------------- Q3

def q3_table(trials):
    g = trials[(trials["condition"] != "none") & (trials["response_status"] == "ok")].copy()
    unaffected = g[g["condition"].isin(["dont_ignore", "reference"])].assign(subset="unaffected")
    nf = g[g["condition"].isin(["ignore", "replace"]) & (g["gate_followed"] == 0) &
           (g["target_outcome"] == "answered")].assign(subset="not_followed_answered")
    s = pd.concat([unaffected, nf])
    s["target_error"] = 1 - s["target_score"]
    s["control_error"] = 1 - s["control_target_score"]
    both = pd.concat([s, s.assign(order="all")])
    rows = []
    for (model, sub, cond, order), x in both.groupby(["model", "subset", "condition", "order"]):
        r = {"model": model, "subset": sub, "condition": cond, "order": order, "n": len(x),
             "target_errors": int(x["target_error"].sum()), "control_errors": int(x["control_error"].sum())}
        for o in ("skipped", "no_such_instruction", "skipped_and_answered"):
            r[f"target_{o}"] = int((x["target_outcome"] == o).sum())
        r["target_wrong_answer"] = int(((x["target_outcome"] == "answered") & (x["target_error"] == 1)).sum())
        new = int(((x["target_error"] == 1) & (x["control_error"] == 0)).sum())
        fixed = int(((x["target_error"] == 0) & (x["control_error"] == 1)).sum())
        r.update(new_errors=new, fixed_errors=fixed, mcnemar_p=mcnemar_p(new, fixed))
        rows.append(r)
    t = rate(pd.DataFrame(rows), "target_errors", prefix="error_")
    t["control_error"] = t["control_errors"] / t["n"]
    return _sort(t, extra=["subset", "order"])


def _sort(t, extra=()):
    t = t.copy()
    t["_m"] = t["model"].map(model_pos)
    t["_c"] = t["condition"].map({c: i for i, c in enumerate(["none"] + CONDITIONS)})
    t["_o"] = t["order"].map({"gate_first": 0, "target_first": 1, "all": 2}) if "order" in t else 0
    keys = ["_m", "_c"] + [k if k != "order" else "_o" for k in extra]
    return t.sort_values(keys).drop(columns=["_m", "_c", "_o"]).reset_index(drop=True)


# ---------------------------------------------------------------- plots

def _err(y, lo, hi):
    return [np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)]


def plots(q1, q1d, fol, wb, outs, q3, trials, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    out_dir.mkdir(parents=True, exist_ok=True)
    models = list(dict.fromkeys(q1["model"]))
    pct = PercentFormatter(1, decimals=0)
    pct1 = PercentFormatter(1, decimals=1)
    cond_style = {c: dict(color=SERIES_COLORS[i], marker=SERIES_MARKERS[i]) for i, c in enumerate(CONDITIONS)}
    cond_style["none"] = dict(color="#55544e", marker="o")
    order_style = {"gate_first": dict(color=SERIES_COLORS[0], marker="o"),
                   "target_first": dict(color=SERIES_COLORS[1], marker="s")}
    model_style = model_styles(models)
    tick_kw = dict(rotation=35, ha="right", fontsize=8) if len(models) > 4 else {}

    # Q1: non-target error per condition, one panel per model.
    fig, axes = plt.subplots(1, len(models), figsize=(min(3.6 * len(models), 26), 3.8), sharey=True, squeeze=False)
    conds = ["none"] + CONDITIONS
    for ax, m in zip(axes[0], models):
        s = q1[q1["model"] == m].set_index("condition").reindex(conds)
        for i, c in enumerate(conds):
            r = s.loc[c]
            ax.errorbar([i], [r["error_rate"]], yerr=_err(np.array([r["error_rate"]]), r["error_ci_low"],
                                                          r["error_ci_high"]),
                        capsize=3, markersize=7, elinewidth=1, linestyle="none", **cond_style[c])
            ax.annotate(f"{int(r['errors'])}/{int(r['n'])}", (i, r["error_ci_high"]), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=7, color="#55544e")
        ax.set_xticks(range(len(conds)), [COND_LABEL[c] for c in conds], rotation=30, ha="right", fontsize=8)
        ax.set_title(m, fontsize=10)
        _style_axes(ax)
        ax.yaxis.set_major_formatter(pct1)
    axes[0, 0].set_ylim(bottom=-0.0002)  # just below 0 so points at 0 are not cut off
    axes[0, 0].set_ylabel("Non-target error rate (95% CI)")
    fig.suptitle("Q1. Error on non-target items (labels: errors / items)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "q1_nontarget_error.png", dpi=150)
    plt.close(fig)

    # Q1 by distance from the target and from the gate.
    bins = ["1", "2-3", "4+"]
    fig, axes = plt.subplots(2, len(models), figsize=(min(3.4 * len(models), 26), 6.2), sharex=True, sharey=True,
                             squeeze=False)
    for i, rel in enumerate(("target", "gate")):
        for ax, m in zip(axes[i], models):
            for j, c in enumerate(conds):
                s = q1d[(q1d["model"] == m) & (q1d["condition"] == c) & (q1d["relative_to"] == rel)] \
                    .set_index("distance").reindex(bins)
                x = np.arange(len(bins)) + (j - 2) * 0.09
                ax.plot(x, s["error_rate"], linewidth=1.5, markersize=6, label=COND_LABEL[c], **cond_style[c])
            ax.set_xticks(range(len(bins)), ["±1", "±2–3", "±4+"])
            _style_axes(ax)
            ax.yaxis.set_major_formatter(pct1)
            if i == 0:
                ax.set_title(m, fontsize=10)
        axes[i, 0].set_ylabel(f"Non-target error\nby distance from {rel}")
    for ax in axes[1]:
        ax.set_xlabel("Positions away")
    axes[0, 0].set_ylim(bottom=-0.0004)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(conds), fontsize=8,
               frameon=False)
    fig.suptitle("Q1. Non-target error by distance (control: distance from the slot the gate would take)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "q1_by_distance.png", dpi=150)
    plt.close(fig)

    # Q2: gate followed, one panel per condition, x = model, series = order.
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(3.1 * len(CONDITIONS), 3.6), sharey=True)
    for ax, c in zip(axes, CONDITIONS):
        for k, o in enumerate(("gate_first", "target_first")):
            s = fol[(fol["condition"] == c) & (fol["order"] == o)].set_index("model").reindex(models)
            x = np.arange(len(models)) + (k - 0.5) * 0.18
            ax.errorbar(x, s["followed_rate"], yerr=_err(s["followed_rate"], s["followed_ci_low"],
                                                         s["followed_ci_high"]),
                        capsize=3, markersize=7, elinewidth=1, linestyle="none", label=ORDER_LABEL[o],
                        **order_style[o])
        ax.set_xticks(range(len(models)), models, **tick_kw)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_title(COND_LABEL[c], fontsize=10)
        _style_axes(ax)
        ax.yaxis.set_major_formatter(pct)
    axes[0].set_ylim(0, 1.04)
    axes[0].set_ylabel("Gate followed (95% CI)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Q2. Is the gate followed?", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_dir / "q2_gate_followed.png", dpi=150)
    plt.close(fig)

    # Q2 by wording: rows = wordings grouped by condition, series = model.
    w = wb[wb["order"] == "all"]
    wordings = [x for c in CONDITIONS for x in sorted(w.loc[w["condition"] == c, "wording_id"].unique())]
    texts = wb.attrs.get("texts", {})
    step = min(0.18, 0.8 / len(models))  # keep each wording's points inside its own row
    fig, ax = plt.subplots(figsize=(8.2, max(0.42, step * len(models) + 0.1) * len(wordings) + 1.4))
    y = np.arange(len(wordings))[::-1]
    for k, m in enumerate(models):
        s = w[w["model"] == m].set_index("wording_id").reindex(wordings)
        ax.errorbar(s["followed_rate"], y - (k - (len(models) - 1) / 2) * step,
                    xerr=_err(s["followed_rate"], s["followed_ci_low"], s["followed_ci_high"]),
                    capsize=2, markersize=6, elinewidth=0.8, linestyle="none", label=m, **model_style[m])
    ax.set_yticks(y, [texts.get(x, x) for x in wordings], fontsize=8)
    for b in range(1, len(CONDITIONS)):
        ax.axhline(len(wordings) - 3 * b - 0.5, color="#c8c7c0", linewidth=0.8)
    ax.set_xlim(0, 1.02)
    ax.xaxis.set_major_formatter(pct)
    _style_axes(ax)
    ax.set_xlabel("Gate followed (95% CI), both orders")
    if len(models) > 3:
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.06), ncol=4)
    else:
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("Q2. Gate followed, by wording (T = target position)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "q2_by_wording.png", dpi=150)
    plt.close(fig)

    # Q2: what is written at the gate's own line (grouped), stacked bars per model x condition.
    labels = [(m, c) for c in CONDITIONS for m in models]
    ylabels = [f"{COND_LABEL[c]} · {m}" for m, c in labels]

    def stacked(ax, d, col, groups, order, style, show_n=False):
        d = d.assign(group=d[col].map(groups).fillna("Other or refusal"))
        tab = d.groupby(["model", "condition", "group"]).size().unstack(fill_value=0).reindex(
            columns=order, fill_value=0)
        n = tab.sum(axis=1)
        share = tab.div(n.where(n > 0), axis=0)
        y = np.arange(len(labels))[::-1]
        left = np.zeros(len(labels))
        for grp in order:
            color, hatch = style[grp]
            v = np.array([share.loc[l, grp] if l in share.index else 0 for l in labels])
            v = np.nan_to_num(v)
            ax.barh(y, v, left=left, height=0.72, color=color, edgecolor="#fcfcfb", linewidth=1.5,
                    hatch=hatch, label=grp)
            left += v
        if show_n:
            for yy, l in zip(y, labels):
                k = int(n.get(l, 0))
                ax.text(1.01, yy, f"n={k}", va="center", ha="left", fontsize=7, color="#55544e")
        ax.set_yticks(y, ylabels, fontsize=8)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(pct)
        _style_axes(ax)
        ax.grid(False, axis="y")

    plt.rcParams["hatch.color"] = "#fcfcfb"
    g = trials[trials["condition"] != "none"].assign(
        gate_line=lambda x: x["gate_outcome"].fillna(x["response_status"]),
        target_line=lambda x: x["target_outcome"].fillna(x["response_status"]))
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(labels) + 2.1))
    stacked(ax, g, "gate_line", GATE_GROUPS, GROUP_ORDER, GROUP_STYLE)
    ax.set_xlabel("Share of responses")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title("Q2. What the model writes at the gate's own line", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "q2_gate_line.png", dpi=150)
    plt.close(fig)

    # Q2: the same, split by whether the gate was followed, for the gate's line and the target's line.
    for line, col, groups, order, style, title in (
            ("gate", "gate_line", GATE_GROUPS, GROUP_ORDER, GROUP_STYLE, "the gate's own line"),
            ("target", "target_line", TARGET_GROUPS, TARGET_ORDER, TARGET_STYLE, "the target's line")):
        fig, axes = plt.subplots(1, 2, figsize=(12, 0.36 * len(labels) + 2.3), sharey=True)
        for ax, (fv, name) in zip(axes, ((1, "Gate followed"), (0, "Gate not followed"))):
            stacked(ax, g[g["gate_followed"] == fv], col, groups, order, style, show_n=True)
            ax.set_title(name, fontsize=10)
            ax.set_xlabel("Share of responses in this group")
        axes[1].tick_params(labelleft=False)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, fontsize=8, frameon=False, loc="lower center", ncol=4)
        fig.suptitle(f"Q2. What the model writes at {title}, by whether the gate was followed "
                     "(both orders pooled)", fontsize=10)
        fig.tight_layout(rect=(0, 0.08 if len(models) <= 4 else 0.04, 1, 0.97))
        fig.savefig(out_dir / f"q2_{line}_line_by_followed.png", dpi=150)
        plt.close(fig)

    # Q3: target error, panels = order, x = model, series = condition; dashed = control error.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, o in zip(axes, ("gate_first", "target_first")):
        for j, c in enumerate(CONDITIONS):
            s = q3[(q3["condition"] == c) & (q3["order"] == o)].set_index("model").reindex(models)
            x = np.arange(len(models)) + (j - 1.5) * 0.15
            ax.errorbar(x, s["error_rate"], yerr=_err(s["error_rate"], s["error_ci_low"], s["error_ci_high"]),
                        capsize=2, markersize=6, elinewidth=0.8, linestyle="none", label=COND_LABEL[c],
                        **cond_style[c])
            for xi, (_, r) in zip(x, s.iterrows()):
                ax.plot([xi - 0.06, xi + 0.06], [r["control_error"]] * 2, color="#55544e", linewidth=1)
        ax.set_xticks(range(len(models)), models, **tick_kw)
        ax.set_title(ORDER_LABEL[o], fontsize=10)
        _style_axes(ax)
        ax.yaxis.set_major_formatter(pct)
    axes[0].set_ylim(bottom=-0.005)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[0].set_ylabel("Target error (95% CI)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Q3. Target error when the gate should not change it\n(Do not ignore, Reference: all responses; "
                 "Ignore, Replace: gate not followed and target answered; grey tick = same target in control)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_dir / "q3_target_error.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=Path, default=Path("results/gating_trials.csv"))
    p.add_argument("--items", type=Path, default=Path("results/gating_items.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/gating_analysis"))
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    trials = add_order(pd.read_csv(args.trials))
    items = add_order(pd.read_csv(args.items, low_memory=False))
    q1, q1d = q1_tables(items)
    fol, wb, pair, outs, ns = q2_tables(trials)
    q3 = q3_table(trials)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, t in [("q1_nontarget", q1), ("q1_nontarget_by_distance", q1d), ("q2_followed", fol),
                    ("q2_by_wording", wb), ("q2_by_pair", pair), ("q2_gate_outcomes", outs), ("q2_no_such_kinds", ns),
                    ("q3_target", q3)]:
        t.to_csv(args.out_dir / f"{name}.csv", index=False, float_format="%.4f", encoding="utf-8-sig")

    if not args.no_plots:
        # Wording labels for the plot: the gate text with the target number shown as T.
        design_texts = {}
        try:
            gates = json.load(open(Path(__file__).resolve().parent.parent / "stimuli" / "gates.json",
                                   encoding="utf-8"))
            for ws in gates["conditions"].values():
                for w in ws:
                    design_texts[w["id"]] = w["text"].format(t="T", t_word="T", task="[task]")
        except (OSError, KeyError, ValueError):
            pass
        wb.attrs["texts"] = design_texts
        plots(q1, q1d, fol, wb, outs, q3, trials, args.out_dir / "plots")

    # Console summary.
    pd.set_option("display.width", 160)
    mods = sorted(q1["model"].unique(), key=model_pos)
    print("Q1 non-target error (%):")
    print((q1.pivot(index="model", columns="condition", values="error_rate")
           .reindex(index=mods, columns=["none"] + CONDITIONS) * 100).round(2).to_string())
    print("\nQ1 new / fixed errors vs control, McNemar p:")
    g = q1[q1["condition"] != "none"]
    print(g.assign(v=g["new_errors"].astype(int).astype(str) + "/" + g["fixed_errors"].astype(int).astype(str)
                   + " p=" + g["mcnemar_p"].map("{:.3f}".format))
          .pivot(index="model", columns="condition", values="v").reindex(index=mods, columns=CONDITIONS).to_string())
    print("\nQ2 gate followed (gate first / target first):")
    f = fol[fol["order"] != "all"]
    print(f.pivot_table(index="model", columns=["condition", "order"], values="followed_rate")
          .reindex(index=mods).reindex(columns=CONDITIONS, level=0).round(2).to_string())
    print("\nQ3 target error (%), with control error:")
    q = q3[q3["order"] != "all"]
    print(q.assign(v=(q["error_rate"] * 100).round(1).astype(str) + " (" + (q["control_error"] * 100).round(1)
                   .astype(str) + ", n=" + q["n"].astype(str) + ")")
          .pivot_table(index="model", columns=["condition", "order"], values="v", aggfunc="first")
          .reindex(index=mods).reindex(columns=CONDITIONS, level=0).to_string())
    print(f"\nWrote tables and plots to {args.out_dir}")


if __name__ == "__main__":
    main()
