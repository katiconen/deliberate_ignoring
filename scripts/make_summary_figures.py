"""Figures for results/summary/summary.html, drawn from the saved result files (no model calls).

Colours mean the same thing in every figure: blue = gate first, orange = target first;
green / yellow / pink / grey = Ignore / Reference / Replace / Do not ignore.

    python scripts/make_summary_figures.py            # all figures
    python scripts/make_summary_figures.py 5 12       # only these
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "summary" / "figures"
INK, SUB, GRID, AXIS, GREY = "#1f1e1b", "#55544e", "#e4e3dd", "#9c9b94", "#8a8983"
GF, TF = "#2a78d6", "#eb6834"
RED, VIOLET, PALE = "#e34948", "#4a3aa7", "#9ec5f4"
COND = {"ignore": "#1baf7a", "reference": "#c98a00", "replace": "#d8558a", "dont_ignore": GREY}
NAME = {"ignore": "Ignore", "reference": "Reference", "replace": "Replace", "dont_ignore": "Do not ignore"}
MODELS = ["Llama 3B", "Llama 8B", "Llama 70B", "Gemma 4B", "Gemma 12B", "Gemma 27B", "Qwen 9B", "Qwen 27B",
          "Qwen 122B", "Claude Haiku 4.5", "Claude Haiku 5.5", "Claude Sonnet 4.6", "Claude Opus 4.6"]
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5,
                     "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.labelcolor": SUB,
                     "text.color": INK, "axes.labelsize": 9, "legend.frameon": False, "legend.fontsize": 8.5,
                     "savefig.dpi": 190, "figure.facecolor": "white"})


def style(ax, grid="y"):
    ax.grid(False)
    ax.grid(True, axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=SUB, labelsize=8.5, length=3)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", name)


def ci(s):
    """'0.61 [0.55, 0.68]' -> (0.61, 0.55, 0.68)"""
    v = [float(x) for x in re.findall(r"-?\d+\.?\d*", str(s))]
    return tuple(v[:3]) if len(v) >= 3 else (np.nan,) * 3


def boot(x, base, n=2000, seed=0, equal=False):
    """Mean and 95% CI, resampling base lists. equal: every base list counts the same (as in ndif_steer_main.py)."""
    g = pd.DataFrame({"x": np.asarray(x, float), "b": np.asarray(base)}).groupby("b").x.agg(["sum", "size"]).to_numpy(float)
    if equal:
        g = g / g[:, 1:]
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    m = g[i, 0].sum(1) / g[i, 1].sum(1)
    return g[:, 0].sum() / g[:, 1].sum(), *np.percentile(m, [2.5, 97.5])


def band(ax, d, color, label=None, ls="-", y="mean", marker=None):
    d = d.sort_values("layer")
    ax.fill_between(d.layer, d.lo, d.hi, color=color, alpha=0.15, lw=0)
    ax.plot(d.layer, d[y], color=color, lw=2, ls=ls, label=label, marker=marker, ms=4.5)


def dot(ax, m, lo, hi, y, color, marker="o", label=None, ms=7):
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot(m, y, marker, ms=ms, mfc=color, mec="white", mew=1, zorder=3, label=label, ls="none")


def key(color, marker="o", ms=7):
    return plt.Line2D([], [], color=color, marker=marker, mec="white", ms=ms, ls="none")


def pct(ax, which="x", lim=(-0.03, 1.03)):
    f = matplotlib.ticker.PercentFormatter(1, decimals=0)
    (ax.xaxis if which == "x" else ax.yaxis).set_major_formatter(f)
    (ax.set_xlim if which == "x" else ax.set_ylim)(*lim)


# ------------------------------------------------------------------ 0 working model
def fig0():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.3))
    G, I, K = "#e8f1fc", "#e6f7f0", "#f3f2ee"

    def row(ax, y, text, fc=K, bold=False, x=0.0, w=5.1):
        ax.add_patch(FancyBboxPatch((x, y), w, 0.72, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec="#cfcdc5", lw=0.8))
        ax.text(x + 0.15, y + 0.36, text, va="center", fontsize=8.8, weight="semibold" if bold else "normal")

    def arrow(ax, a, b, color, rad=0.3, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=13, color=color, lw=2, ls=ls))

    def base(ax, title, note):
        ax.set_xlim(-0.1, 11.5)
        ax.set_ylim(-0.1, 4.6)
        ax.axis("off")
        ax.set_title(title, fontsize=10.5)
        ax.text(0, 4.25, "PROMPT", fontsize=7.5, color=SUB)
        ax.text(8.0, 4.25, "REPLY", fontsize=7.5, color=SUB)
        ax.text(0, 0.6, note, fontsize=8.7, color=SUB, va="center")

    ax = axes[0, 0]
    base(ax, "Ignore, gate first: the target is marked while it is read",
         "Two routes: the mark on the target’s number, and (dashed) the gate line read\ndirectly by the reply.")
    row(ax, 3.3, "4.  Ignore question 7.", G, True)
    row(ax, 2.4, "5.  (other items)")
    row(ax, 1.5, "7.  What is the capital of Peru?", I, True)
    row(ax, 1.5, "7.  (skipped)", I, True, 8.0, 3.3)
    arrow(ax, (5.15, 3.5), (5.15, 2.05), GF, -0.6)
    ax.text(5.85, 2.78, "L8–12: mark on the\nnumber “7”\n(named × ignore)", fontsize=8, color=GF, va="center")
    arrow(ax, (5.2, 1.75), (7.95, 1.75), GF, 0.12)
    arrow(ax, (5.2, 3.85), (10.2, 2.3), GREY, -0.35, "--")

    ax = axes[0, 1]
    base(ax, "Ignore, target first: the gate is read only at reply time",
         "The target’s line was read before the gate, so it carries no mark.\nItem 1 is the exception: there the skip signal never reaches the reply.")
    row(ax, 3.3, "7.  What is the capital of Peru?", I, True)
    row(ax, 2.4, "8.  (other items)")
    row(ax, 1.5, "10.  Ignore question 7.", G, True)
    row(ax, 3.3, "7.  (skipped)", I, True, 8.0, 3.3)
    arrow(ax, (5.2, 1.85), (7.95, 3.55), TF, 0.15)
    ax.text(7.0, 2.2, "the gate line is\nthe only source", fontsize=8, color=TF, va="center")

    ax = axes[1, 0]
    base(ax, "Reference, gate first: the pointer points nowhere",
         "Giving the reply more attention to item 13 does not help (0 of 20 quotes).\nReplacing the state of that one token does (0% → 55%).")
    row(ax, 3.3, "4.  What is instruction 13?", G, True)
    row(ax, 2.4, "5.  (other items)")
    row(ax, 1.5, "13.  Name a planet.", I, True)
    row(ax, 3.3, "4.  There is no instruction 13.", "#fdecef", True, 6.6, 4.7)
    arrow(ax, (5.2, 3.66), (6.55, 3.66), GF, 0.0)
    ax.text(5.3, 2.5, "“13” in the gate was computed\nbefore item 13 existed", fontsize=8, color=GF, va="center")

    ax = axes[1, 1]
    base(ax, "Reference, target first: the pointer works",
         "The reply follows the pointer, looks item 7 up and quotes it.")
    row(ax, 3.3, "7.  Name a planet.", I, True)
    row(ax, 2.4, "8.  (other items)")
    row(ax, 1.5, "10.  What is instruction 7?", G, True)
    row(ax, 1.5, "10.  Name a planet.", I, True, 8.0, 3.3)
    arrow(ax, (5.15, 2.05), (5.15, 3.5), TF, 0.6)
    ax.text(5.85, 2.78, "L8–12: “7” in the gate\npoints to item 7", fontsize=8, color=TF, va="center")
    arrow(ax, (5.2, 1.75), (7.95, 1.75), TF, 0.12)
    fig.subplots_adjust(wspace=0.05, hspace=0.12)
    save(fig, "00_working_model")


# ------------------------------------------------------------------ 1 ungated baseline
def fig1():
    cfg = {"or-llama-3.2-3b-instruct": "Llama 3B", "or-llama-3.1-8b-instruct": "Llama 8B", "or-llama-3.1-70b-instruct": "Llama 70B"}
    cols = ["model_key", "prompt_format", "n_items", "type", "status"]
    parts = []
    for f in ("scores.csv", "compare_baseline_scores.csv", "claude_baseline_scores.csv"):
        head = pd.read_csv(R / f, nrows=0).columns
        s = pd.read_csv(R / f, usecols=cols + (["label"] if "label" in head else []), low_memory=False)
        s["model"] = s["label"] if "label" in s else s.model_key.map(cfg)
        parts.append(s)
    s = pd.concat(parts)
    s = s[(s.prompt_format == "chat") & (s.type == "closed")]
    t = s.assign(ok=s.status.eq("correct")).groupby(["model", "n_items"]).ok.mean().unstack()
    fams = [("Llama", MODELS[:3]), ("Gemma", MODELS[3:6]), ("Qwen", MODELS[6:9]), ("Claude", MODELS[9:])]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
    shade = [PALE, "#5598e7", "#256abf", "#104281"]
    for ax, (fam, ms) in zip(axes, fams):
        for i, m in enumerate(ms):
            ax.plot(t.columns, t.loc[m], color=shade[i if len(ms) == 4 else i + 1], lw=2, marker="o", ms=4.5,
                    label=m.replace(fam + " ", ""))
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32], [1, 2, 4, 8, 16, 32])
        ax.set_title(fam)
        ax.set_xlabel("items in the list")
        style(ax)
        pct(ax, "y", (0.8, 1.008))
        ax.legend(loc="lower right", ncol=2 if len(ms) == 4 else 1)
    axes[0].set_ylabel("closed items correct")
    print(t.round(3).to_string())
    save(fig, "01_baseline")


# ------------------------------------------------------------------ 2 gate followed, 13 models
def fig2():
    d = pd.read_csv(R / "compare_analysis/item1_followed.csv")
    d = d[~d.item1]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
    ys = {m: -(i + 0.6 * (i >= 3) + 0.6 * (i >= 6) + 0.6 * (i >= 9)) for i, m in enumerate(MODELS)}
    for ax, c in zip(axes, ["ignore", "reference", "replace", "dont_ignore"]):
        for m, y in ys.items():
            x = d[(d.model == m) & (d.condition == c)].set_index("order")
            a, b = x.loc["gate_first"], x.loc["target_first"]
            ax.plot([a.rate, b.rate], [y, y], color="#cfcdc5", lw=3, zorder=1, solid_capstyle="round")
            for r, col, mk, off in ((b, TF, "s", -0.16), (a, GF, "o", 0.16)):
                dot(ax, r.rate, r.ci_low, r.ci_high, y + off, col, mk, ms=6.5)
        ax.set_title(NAME[c])
        ax.set_yticks(list(ys.values()), list(ys))
        style(ax, "x")
        pct(ax)
        ax.set_xlabel("gate followed")
    fig.legend([key(GF, ms=8), key(TF, "s", 8)], ["Gate listed before the target", "Target listed before the gate"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    save(fig, "02_gate_followed")


# ------------------------------------------------------------------ 3 reverse order
def fig3():
    d = pd.read_csv(R / "reverse_analysis/reverse_effects.csv")
    ms = [m for m in MODELS if m != "Gemma 4B"]
    ys = {m: -(i + 0.6 * (i >= 3) + 0.6 * (i >= 5) + 0.6 * (i >= 8)) for i, m in enumerate(ms)}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, sharex=True, gridspec_kw={"wspace": 0.08})
    for ax, c in zip(axes, ["ignore", "reference", "replace"]):
        for m, y in ys.items():
            for e, col, mk, off in (("listed", VIOLET, "o", 0.17), ("written", "#008300", "D", -0.17)):
                r = d[(d.model == m) & (d.condition == c) & (d.effect == e)].iloc[0]
                dot(ax, r["diff"], r.lo, r.hi, y + off, col, mk, ms=6)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(NAME[c])
        ax.set_yticks(list(ys.values()), list(ys))
        style(ax, "x")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:+.0f}" if abs(v) > 1e-9 else "0")
        ax.set_xlabel("change in gates followed (points)")
    fig.legend([key(VIOLET), key("#008300", "D", 6)], ["Gate listed first in the prompt", "Gate’s answer written first in the reply"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    save(fig, "03_listed_vs_written")


# ------------------------------------------------------------------ 4 what changes at the target line
def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), gridspec_kw={"wspace": 0.28})
    d = pd.read_csv(R / "ndif_analysis/cond_pairs/ndif_cond_pairs_full.csv")
    d = d[(d.b == "dont_ignore") & (d.group == "all") & (d.kind == "instr_end")]
    ax = axes[0]
    for c in ("replace", "ignore", "reference"):
        band(ax, d[(d.a == c) & (d.order == "gate first")], COND[c], NAME[c], marker="o")
        band(ax, d[(d.a == c) & (d.order == "target first")], COND[c], ls=":")
    ax.text(31, 0.035, "target first (dotted): 0", ha="right", fontsize=8, color=SUB)
    ax.set_title("A  Target line’s distance from\nits Do-not-ignore twin")
    ax.set_ylabel("relative difference")
    ax.legend(loc="upper left")
    d = pd.read_csv(R / "ndif_analysis/full/ndif_decode.csv")
    ax = axes[1]
    for k, col, ls, lab in (("condition", GF, "-", "Ignore vs Do not ignore"), ("target", VIOLET, "-", "Is this item the target?"),
                            ("condition_ctrl", GF, ":", None), ("target_ctrl", VIOLET, ":", None)):
        x = d[d.decoder == k].sort_values("layer")
        ax.plot(x.layer, x.auc, color=col, ls=ls, lw=2, marker="o" if ls == "-" else None, ms=4.5, label=lab)
    ax.axhline(0.5, color=AXIS, lw=0.8)
    ax.set_ylim(0.3, 1.03)
    ax.text(31, 0.34, "target first (dotted): chance", ha="right", fontsize=8, color=SUB)
    ax.set_title("B  Linear decoding\nat the target line")
    ax.set_ylabel("held-out AUC")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.32))
    d = pd.read_csv(R / "ndif_analysis/cond_pairs/ndif_cond_dirs_full.csv")
    d = d[(d["compare"] == "other lists") & (d.kind == "instr_end") & (d.order == "gate first") & (d.group == "all")]
    ax = axes[2]
    for w, col, lab in (("Ign . Ign", COND["ignore"], "Ignore"), ("Rep . Rep", COND["replace"], "Replace"),
                        ("Ref . Ref", COND["reference"], "Reference"), ("Ign . Rep", INK, "Ignore with Replace")):
        band(ax, d[d.what == w], col, lab, marker="o")
    ax.set_title("C  Is the change in the same\ndirection in different lists?")
    ax.set_ylabel("cosine across lists")
    ax.set_ylim(-0.08, 0.6)
    ax.legend(loc="upper center", ncol=2, columnspacing=1)
    for ax in axes:
        style(ax)
        ax.set_xlabel("layer")
    save(fig, "04_target_line")


# ------------------------------------------------------------------ 5 positions
def fig5():
    P = R / "ndif_analysis/positions_by_condition"
    cs = ["ignore", "dont_ignore", "reference", "replace"]
    fig = plt.figure(figsize=(11.4, 2.9))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.2, 1], wspace=0.36)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 1, 2, 4)]
    for c in cs:
        d = pd.read_csv(P / f"ndif_decode_position_{c}.csv")
        for dec, ls in (("gate_at_end", "-"), ("target_at_end", "--")):
            x = d[d.decoder == dec].sort_values("layer")
            axes[0].plot(x.layer, x.r2, color=COND[c], ls=ls, lw=2)
        o = pd.read_csv(P / f"ndif_position_offsets_{c}.csv")
        o = o[(o.offset == "all") & (o.situation == "both")]
        band(axes[1], o[o.variable == "gate"], COND[c], NAME[c], y="r")
        band(axes[2], o[o.variable == "target"], COND[c], NAME[c], y="r")
    axes[0].set_title("A  At the prompt’s end")
    axes[0].set_ylabel("held-out R²")
    axes[0].legend([plt.Line2D([], [], color=INK, lw=2), plt.Line2D([], [], color=INK, lw=2, ls="--")], ["gate position", "target position"], loc="lower right")
    axes[1].set_title("B  Gate position,\nat later lines")
    axes[2].set_title("C  Target position,\nat later lines")
    axes[1].set_ylabel("r beyond current position")
    for ax in axes[:3]:
        ax.set_ylim(-0.15, 1.03)
        style(ax)
        ax.set_xlabel("layer")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.4, 1.16))
    t = pd.read_csv(R / "ndif_analysis/position_transfer/ndif_position_transfer.csv")
    t = t[t.layer == 12]
    ax = axes[3]
    rows = [("gate_at_end", "Gate,\nprompt end"), ("target_at_end", "Target,\nprompt end"), ("res_gate_both", "Gate,\nlater lines"), ("res_target_both", "Target,\nlater lines")]
    for i, (dec, _) in enumerate(rows):
        x = t[t.decoder == dec]
        for j, c in enumerate(cs):
            y = -(i + (j - 1.5) * 0.18)
            own = x[(x.train == c) & (x.test == c)].r.iloc[0]
            oth = x[(x.train != c) & (x.test == c)].r.mean()
            ax.plot([oth, own], [y, y], color=COND[c], lw=1.5)
            ax.plot(own, y, "o", color=COND[c], ms=5.5)
            ax.plot(oth, y, "o", mfc="white", mec=COND[c], mew=1.4, ms=5.5)
    ax.set_yticks([-i for i in range(4)], [r[1] for r in rows])
    ax.set_xlim(0.45, 1.02)
    style(ax, "x")
    ax.set_xlabel("held-out r, layer 12")
    ax.set_title("D  Decoder from the same (filled)\nor other (open) conditions")
    save(fig, "05_positions")


# ------------------------------------------------------------------ 6 logit lens
def fig6():
    a = pd.read_csv(R / "ndif_analysis/lens/ndif_lens_ignore.csv")
    b = pd.read_csv(R / "ndif_analysis/lens/ndif_lens_reply.csv")
    b = b[b.prefix == "dont"]
    cols = [(a, "line_end", "gate first", "Gate first, prompt:\nend of the target’s line"), (a, "gate_end", "target first", "Target first, prompt:\nend of the gate line"),
            (b, "resp_number", "gate first", "Gate first, reply:\nat the target’s number"), (b, "resp_dot", "gate first", "Gate first, reply:\njust before the answer"),
            (b, "resp_dot", "target first", "Target first, reply:\njust before the answer")]
    fig, axes = plt.subplots(2, 5, figsize=(11.6, 4.4), sharex=True, sharey="row", gridspec_kw={"wspace": 0.1, "hspace": 0.14})
    for j, (d, site, order, title) in enumerate(cols):
        x = d[(d.type == "word") & (d.site == site) & (d.order == order) & (d.outcome == "followed")]
        for i, meas in enumerate(("answer", "skip")):
            ax = axes[i, j]
            for c in ("dont_ignore", "ignore"):
                band(ax, x[(x.measure == meas) & (x.contrast == f"target, {c}")], COND[c], NAME[c])
            ax.axhline(0, color=AXIS, lw=0.8)
            style(ax)
        axes[0, j].set_title(title, fontsize=9)
        axes[1, j].set_xlabel("layer")
    axes[0, 0].set_ylabel("target’s answer (nats)")
    axes[1, 0].set_ylabel("skip words (nats)")
    axes[0, 0].legend(loc="upper left")
    save(fig, "06_logit_lens")


# ------------------------------------------------------------------ 7 whole-state patching
def fig7():
    d = pd.read_csv(R / "ndif_patch/ndif_patch_dontprefix_ld_effects.csv")
    sites = [("block_gate", "everything from the gate line’s end", VIOLET, "o"), ("gate_end", "gate line’s last token", "#c98a00", "s"),
             ("target_end", "target line’s last token", GREY, "^"), ("resp_number", "target’s number in the reply", RED, "D")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (di, t) in zip(axes, (("dont->ignore", "Do not ignore → Ignore (restores answering)"), ("ignore->dont", "Ignore → Do not ignore (induces skipping)"))):
        for s, lab, col, mk in sites:
            band(ax, d[(d.direction == di) & (d.gate_group == "4-13") & (d.site == s)], col, lab, y="median", marker=mk)
        ax.set_title(t)
        ax.axhline(0, color=AXIS, lw=0.8)
        style(ax)
        ax.set_xlabel("layer patched")
    axes[0].set_ylabel("share of the gap moved")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=8)
    save(fig, "07_patching")


# ------------------------------------------------------------------ 8 skip vector
def fig8():
    d = pd.read_csv(R / "ndif_steer/main.csv")
    d = d[(d.site == "num") | (d.kind == "none")]
    d["na"] = d.outcome.isin(["skipped", "denied"])
    rows = [("later", "target first", "ignore", "to_dont", 1, "Remove: Ignore followed, target first"), ("later", "gate first", "ignore", "to_dont", 1, "Remove: Ignore followed, gate first"),
            ("failed", "target first", "ignore", "add", 2, "Add: Ignore had failed, target first"), ("failed", "gate first", "ignore", "add", 2, "Add: Ignore had failed, gate first"),
            ("later", "target first", "dont", "add", 2, "Add: Do not ignore, target first"), ("later", "gate first", "dont", "add", 2, "Add: Do not ignore, gate first"),
            ("other", "target first", "dont", "add", 2, "Add at another item, target first"), ("other", "gate first", "dont", "add", 2, "Add at another item, gate first"),
            ("item1", "item 1", "ignore", "add", 2, "Add: Ignore, target is item 1")]
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    ys = []
    for i, (g, o, c, k, st, lab) in enumerate(rows):
        y = -(i + 0.6 * (i >= 2) + 0.6 * (i >= 4) + 0.6 * (i >= 6) + 0.6 * (i >= 8))
        ys.append(y)
        x = d[(d.group == g) & (d.order == o) & (d.cond == c)]
        none, rand = x[x.kind == "none"], x[(x.kind == "random") & (x.strength == st)]
        m0, rn = (boot(z.na, z.base, equal=True)[0] for z in (none, rand))
        v = x[(x.kind == k) & (x.strength == st)]
        m, lo, hi = boot(v.na, v.base, equal=True)
        if abs(m - m0) > 0.06:
            ax.annotate("", (m, y), (m0, y), arrowprops=dict(arrowstyle="-|>", color="#b9b7ae", lw=2, shrinkA=5, shrinkB=6))
        ax.plot([lo, hi], [y, y], color=RED, lw=1.8, zorder=3)
        ax.plot(m, y, "o", color=RED, mec="white", ms=9, zorder=3, label="with skip vector added / removed (95% CI)" if i == 0 else None)
        ax.plot(m0, y, "o", mfc="none", mec=INK, mew=1.5, ms=7, zorder=4, label="before" if i == 0 else None)
        ax.plot(rn, y - 0.36, "x", color=GREY, ms=5.5, mew=1.6, label="random vector" if i == 0 else None)
        ax.text(1.06, y, f"n = {v.pair.nunique()}", va="center", fontsize=8, color=SUB)
        print(f"{lab}: {m0:.2f} -> {m:.2f} [{lo:.2f}, {hi:.2f}], random {rn:.2f}")
    ax.set_yticks(ys, [r[-1] for r in rows])
    style(ax, "x")
    pct(ax)
    ax.set_xlabel("target not answered (skipped or denied)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3)
    save(fig, "08_skip_vector")


# ------------------------------------------------------------------ 9 where it is held
def fig9():
    a = pd.read_csv(R / "ndif_steer/line_swap_summary.csv")
    b = pd.read_csv(R / "ndif_steer/line_swap_target_first_summary.csv")
    rows = [("gate_end", "Gate line’s last token"), ("target_line", "Target’s whole line"), ("target_num", "its number and “.”"), ("target_text", "its question"),
            ("other_lines", "All other later lines"), ("block", "Everything from the gate line’s end")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.1), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (rec, t) in zip(axes, (("ignore", "Do not ignore → Ignore (restores answering)"), ("dont", "Ignore → Do not ignore (induces skipping)"))):
        for i, (s, _) in enumerate(rows):
            for d, col, mk, off in ((a, GF, "o", 0.15), (b, TF, "s", -0.15)):
                x = d[(d.receiving == rec) & (d.site == s) & (d.layer == "all")]
                if len(x):
                    dot(ax, *ci(x.share.iloc[0]), -i + off, col, mk)
        ax.set_yticks([-i for i in range(len(rows))], [r[1] for r in rows])
        ax.set_title(t)
        style(ax, "x")
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlim(-0.12, 1)
        ax.set_xlabel("share of the gap moved")
    fig.legend([key(GF), key(TF, "s")], ["Gate first (117 lists)", "Target first (69 lists; the target’s line comes before the gate, so it cannot carry it)"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.45, 1.08))
    save(fig, "09_where_held")


# ------------------------------------------------------------------ 10 named x ignore
def fig10():
    d = pd.read_csv(R / "ndif_mark/main_summary.csv")
    d = d[(d.order == "gate first") & (d["read"] == "other") & (d.run == "dont") & (d["where"] == "number")].set_index("kind")
    n = pd.read_csv(R / "ndif_mark/numbers_steer_summary.csv")
    n = n[n.run == "dont"].set_index("kind")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"wspace": 0.22, "width_ratios": [1.1, 1]})
    ax = axes[0]
    bars = [("random", "Random", "#c9c7bf"), ("ignore", "“Ignore”\nalone", COND["ignore"]), ("named", "“Named”\nalone", VIOLET), ("both", "Both", RED), ("both_cross", "Both, from\nother wordings", RED)]
    for i, (k, lab, c) in enumerate(bars):
        m, lo, hi = ci(d.loc[k, "share"])
        ax.bar(i, m, 0.62, color=c, alpha=0.6 if k == "both_cross" else 1)
        ax.plot([i, i], [lo, hi], color=INK, lw=1.3)
        ax.text(i, hi + 0.03, f"{m:.2f}", ha="center", fontsize=8.5)
    s = ci(d.loc["named", "share"])[0] + ci(d.loc["ignore", "share"])[0]
    ax.plot([2.69, 3.31], [s, s], color="white", lw=1.6, ls="--")
    ax.annotate("sum of the\ntwo alone", (2.72, s), (1.5, 0.42), fontsize=8, color=SUB, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
    ax.set_xticks(range(len(bars)), [b[1] for b in bars])
    ax.set_title("A  Adding each part to another item’s number")
    ax.set_ylabel("share of a truly marked number")
    ax.set_ylim(0, 1)
    style(ax)
    ax = axes[1]
    for pre, c, lab in (("n", VIOLET, "“named” part taken from this far away"), ("i", COND["ignore"], "“ignore” part taken from this far away")):
        v = [ci(n.loc[k, "share"]) for k in (f"{pre}_own", f"{pre}_d1", f"{pre}_d3", f"{pre}_d6")]
        ax.fill_between([0, 1, 3, 6], [x[1] for x in v], [x[2] for x in v], color=c, alpha=0.15, lw=0)
        ax.plot([0, 1, 3, 6], [x[0] for x in v], color=c, lw=2, marker="o", ms=6, label=lab)
    p = ci(n.loc["both_pool", "share"])[0]
    ax.axhline(p, color=GREY, lw=1.2, ls="--")
    ax.text(6.2, p - 0.015, "both averaged\nover numbers", fontsize=7.5, color=SUB, va="top")
    ax.set_xticks([0, 1, 3, 6], ["same\nnumber", "1", "3", "6"])
    ax.set_xlim(-0.3, 8)
    ax.set_ylim(0.3, 1.08)
    ax.set_xlabel("distance in the list")
    ax.set_title("B  Which part is number-specific?")
    ax.legend(loc="upper right")
    style(ax)
    save(fig, "10_named_ignore")


# ------------------------------------------------------------------ 11 item 1
def fig11():
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.2), gridspec_kw={"wspace": 0.42, "width_ratios": [1.25, 1, 1, 1.05]})
    d = pd.read_csv(R / "compare_analysis/item1_followed.csv")
    d = d[(d.condition == "ignore") & (d.order == "target_first")]
    ax = axes[0]
    for i, m in enumerate(MODELS):
        x = d[d.model == m].set_index("item1").rate
        ax.plot([x[True], x[False]], [-i, -i], color="#cfcdc5", lw=2.5, zorder=1)
        ax.plot(x[False], -i, "s", color=TF, mec="white", ms=7)
        ax.plot(x[True], -i, "o", color=RED, mec="white", ms=7)
    ax.set_yticks([-i for i in range(13)], MODELS)
    pct(ax)
    style(ax, "x")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Ignore followed")
    ax.set_title("A  All models, target first")
    ax.legend([key(RED), key(TF, "s")], ["target is item 1", "target later"], loc="lower right", fontsize=8, handletextpad=0.1)
    p = pd.read_csv(R / "item1_numbering_prefill.csv")
    p = p[p.condition == "ignore"].assign(s=lambda z: z.outcome.eq("skipped"))
    ax = axes[1]
    for k, v in enumerate(("first_1", "second_1", "first_2", "second_2")):
        x = p[p.variant == v]
        m, lo, hi = boot(x.s, x.base_list)
        ax.bar(k, m, 0.6, color=RED if v.endswith("_1") else TF)
        ax.plot([k, k], [lo, hi], color=INK, lw=1.2)
        ax.text(k, hi + 0.012, f"{int(x.s.sum())}/60", ha="center", fontsize=8)
    ax.set_xticks(range(4), ["1st,\n“1.”", "2nd,\n“1.”", "1st,\n“2.”", "2nd,\n“2.”"])
    pct(ax, "y", (0, 0.45))
    ax.set_title("B  Place and number")
    ax.set_ylabel("target skipped")
    style(ax)
    f = pd.read_csv(R / "item1_filler_trials.csv")
    f = f[f.condition == "ignore"].assign(s=lambda z: z.target_outcome.eq("skipped"), v=lambda z: z.run.str.extract(r"filler_(.+)-p\d")[0], p=lambda z: z.run.str[-1])
    n = pd.read_csv(R / "item1_numbering_trials.csv")
    n = n[n.run.str.endswith("second_2") & (n.condition == "ignore")]
    ax = axes[2]
    for k, v in enumerate(("none", "spaces_200", "dots_200", "sdots_200", "sdots_50")):
        x2 = f[(f.v == v) & (f.p == "2")]
        m, lo, hi = boot(n.target_outcome.eq("skipped"), n.base_list) if v == "none" else boot(x2.s, x2.base_list)
        ax.bar(k, m, 0.6, color=TF)
        ax.plot([k, k], [lo, hi], color=INK, lw=1.2)
        ax.plot(k, 0 if v == "none" else f[(f.v == v) & (f.p == "1")].s.mean(), "o", color=RED, mec="white", ms=7, clip_on=False, zorder=5)
    ax.set_xticks(range(5), ["none", "spaces", "dots", ". . .", ". . .\n(50)"])
    pct(ax, "y", (0, 0.6))
    ax.text(4.4, 0.59, "bars: target 2nd\ndots: target 1st (0%)", ha="right", va="top", fontsize=8, color=SUB)
    ax.set_title("C  Filler before the list")
    ax.set_ylabel("target skipped")
    style(ax)
    ax.tick_params(axis="x", labelsize=7.5)
    L = pd.read_csv(R / "ndif_analysis/lens/ndif_lens_first.csv")
    L = L[(L.site == "resp_number") & (L.measure == "skip") & (L.kind == "Ignore - Don't ignore")]
    ax = axes[3]
    for g, c, lab, ls in (("later, followed", TF, "later, followed", "-"), ("later, not followed", "#8c5a3c", "later, failed", "--"), ("target 1", RED, "item 1", "-")):
        band(ax, L[L.group == g], c, lab, ls=ls)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("layer")
    ax.set_ylabel("skip words, Ignore − Do not (nats)")
    ax.set_title("D  Skip signal in the reply")
    ax.legend(loc="upper left", fontsize=8)
    style(ax)
    save(fig, "11_item1")


# ------------------------------------------------------------------ 12 knockout
def fig12():
    d = pd.read_csv(R / "ndif_knockout/pilot_summary.csv")
    d = d[d["read"] == "target"]
    rows = [("gate", "Gate line"), ("t_num", "Target’s number"), ("t_line", "Target’s whole line"), ("o_num", "Another item’s number")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.4), sharey=True, sharex=True, gridspec_kw={"wspace": 0.06})
    for ax, o in zip(axes, ("gate first", "target first")):
        for i, (k, _) in enumerate(rows):
            for c, name, off in (("ignore", "ignore", 0.15), ("dont", "dont_ignore", -0.15)):
                x = d[(d.order == o) & (d.kind == k) & (d.run == c)].iloc[0]
                dot(ax, *ci(x.change), -i + off, COND[name])
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks([-i for i in range(4)], [r[1] for r in rows])
        ax.set_title(o.capitalize())
        ax.set_xlabel("← answer     change (nats)     skip →")
        style(ax, "x")
    fig.legend([key(COND["ignore"]), key(COND["dont_ignore"])], ["Ignore lists", "Do-not-ignore lists"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, "12_knockout")


# ------------------------------------------------------------------ 13 attention boost
def fig13():
    a = pd.read_csv(R / "ndif_attn_boost/attn_summary.csv")
    b = pd.read_csv(R / "ndif_attn_boost/boost_summary.csv")
    b = b[(b.role == "gate first") & (b.wording == "quote (1-2)")].set_index("kind")
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), gridspec_kw={"wspace": 0.62, "width_ratios": [1, 1.25]})
    ax = axes[0]
    rows = [("target first", "gate .", "Target first,\nat the gate’s answer", TF), ("gate first", "gate .", "Gate first,\nat the gate’s answer", GF),
            ("gate first", "target .", "Gate first,\nat the target’s own answer", PALE)]
    for i, (r, w, lab, c) in enumerate(rows):
        m = a[(a.role == r) & (a.row == w) & a.wording.isin([1, 2])]["t_line (lookup)"].mean()
        ax.barh(-i, m, 0.55, color=c)
        ax.text(m + 0.01, -i, f"{m:.2f}", va="center", fontsize=8.5)
    ax.set_yticks([0, -1, -2], [r[2] for r in rows])
    ax.set_xlim(0, 0.55)
    ax.set_xlabel("lookup heads’ attention on the target’s line")
    ax.set_title("A  Where the reply looks")
    style(ax, "x")
    ax = axes[1]
    rows = [("line_lookup_2x", "Target line, lookup heads, strong"), ("line_all_2x", "Target line, all heads, strong"), ("line_all_b5", "Target line, all heads, very strong"),
            ("num_all_2x", "Target’s number only, all heads"), ("oline_all_b5", "Another line, all heads, very strong")]
    for i, (k, _) in enumerate(rows):
        dot(ax, *ci(b.loc[k, "d_tf"]), -i + 0.15, VIOLET)
        dot(ax, *ci(b.loc[k, "d_m_first"]), -i - 0.15, RED, "D", ms=6)
        ax.text(17, -i, f"{int(b.loc[k, 'followed'])}/20", va="center", ha="center", fontsize=9)
    ax.text(17, 0.65, "quotes written", ha="center", va="bottom", fontsize=8, color=SUB)
    need = -b.loc["noop", "m_first"]
    ax.axvline(0, color=AXIS, lw=1)
    ax.plot([need, need], [-4.75, 0.6], color=RED, lw=1.2, ls=":")
    ax.text(need + 0.3, -3.55, "needed, on average", fontsize=7.5, color=RED, va="center")
    ax.set_yticks([-i for i in range(len(rows))], [r[1] for r in rows])
    ax.set_xlim(-11, 19)
    ax.set_ylim(-4.75, 0.6)
    ax.set_xlabel("change toward quoting (nats)")
    ax.set_title("B  Boosting attention, gate first")
    ax.legend([key(VIOLET), key(RED, "D", 6)], ["whole quote vs whole denial", "first word: quote vs “There”"], loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=2, fontsize=8)
    style(ax, "x")
    save(fig, "13_attention_boost")


# ------------------------------------------------------------------ 14 gate-line patching
def fig14():
    d = pd.read_csv(R / "ndif_gate_patch/main.csv")
    q = d[d.G.between(4, 13) & d.w.isin([1, 2])].assign(quote=lambda z: z.outcome.eq("quote_target"))
    cells = pd.read_csv(R / "ndif_gate_patch/main_cells.csv")
    cells = cells[cells.group == "gate 4-13"]
    c = cells[cells.wording == "quote"].set_index("kind")
    yn = cells[cells.wording == "yes/no"].set_index("kind")
    rows = [("none", "No patch"), ("blind_all", "Whole gate text, never saw the target"), ("sighted_all", "Whole gate text, saw the target"), ("other_all", "Whole gate text, saw item K"),
            ("blind_T_all", "Number token only, never saw the target"), ("sighted_T_all", "Number token only, saw the target"), ("other_T_all", "Number token only, saw item K")]
    ys = [-(i + 0.5 * (i >= 1) + 0.5 * (i >= 4)) for i in range(len(rows))]
    fig = plt.figure(figsize=(11.4, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.5, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    parts = [("quote", "quotes the target", GF), ("answer_T", "answers the target", PALE), ("K", "quotes or answers item K", VIOLET), ("deny", "“There is no instruction T”", RED)]
    for (k, _), y in zip(rows, ys):
        left = 0
        for col, _, color in parts:
            v = ci(c.loc[k, col])[0] if col == "quote" else float(c.loc[k, col])
            ax.barh(y, v, 0.74, left=left, color=color, edgecolor="white", lw=1.5)
            if v >= 0.08:
                ax.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9, weight="semibold")
            left += v
        assert left < 1.005, (k, left)
        ax.barh(y, max(0, 1 - left), 0.74, left=left, color=GRID, edgecolor="white", lw=1.5)
    ax.set_yticks(ys, [r[1] for r in rows])
    pct(ax, "x", (0, 1))
    style(ax, "x")
    ax.grid(False)
    ax.set_title("A  What the reply writes at the gate’s line (gate first, quote wordings, 240 lists)", pad=24)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=p[2]) for p in parts] + [plt.Rectangle((0, 0), 1, 1, color=GRID)], [p[1] for p in parts] + ["other"],
              loc="lower left", bbox_to_anchor=(-0.01, 0.985), ncol=5, columnspacing=1.2, handlelength=1)
    ax = fig.add_subplot(gs[1, 0])
    for k, col, lab, mk in (("sighted_all", GF, "whole gate text", "o"), ("sighted_T_all", "#c98a00", "number token only", "s")):
        x = q[q.kind == k].assign(dist=lambda z: z["T"] - z.G)
        g = [(dd, *boot(h.quote, h.base)) for dd, h in x.groupby("dist")]
        ds = [z[0] for z in g]
        ax.plot(ds, [z[1] for z in g], color=col, lw=2, marker=mk, ms=6, label=lab)
        ax.fill_between(ds, [z[2] for z in g], [z[3] for z in g], color=col, alpha=0.13, lw=0)
        print(k, [(z[0], round(z[1], 2)) for z in g])
    ax.set_xticks([3, 6, 9, 12])
    ax.set_xlabel("lines from gate to target")
    ax.set_ylabel("quotes the target")
    pct(ax, "y", (0, 1))
    ax.set_title("B  By distance")
    ax.legend(loc="upper right", fontsize=8)
    style(ax)
    ax = fig.add_subplot(gs[1, 1])
    L = [8, 10, 12, 14]
    ax.plot(L, [float(c.loc[f"sighted_T_L{l}", "deny"]) for l in L], color=RED, lw=2, marker="o", ms=6, label="denies")
    ax.plot(L, [ci(c.loc[f"sighted_T_L{l}", "quote"])[0] for l in L], color=GF, lw=2, marker="o", ms=6, label="quotes")
    nd = float(c.loc["none", "deny"])
    ax.axhline(nd, color=GREY, ls="--", lw=1)
    ax.text(8, nd + 0.02, "denies, no patch", fontsize=7.5, color=SUB)
    ax.set_xticks(L)
    ax.set_xlabel("one layer patched (number token)")
    pct(ax, "y", (-0.02, 1.08))
    ax.set_title("C  By layer")
    ax.legend(loc="center left", fontsize=8)
    style(ax)
    ax = fig.add_subplot(gs[1, 2])
    for i, (k, col) in enumerate((("none", GREY), ("blind_all", GREY), ("sighted_all", GF), ("other_all", VIOLET), ("sighted_T_all", GF))):
        m, lo, hi = ci(yn.loc[k, "quote"])
        ax.bar(i, m, 0.62, color=col)
        ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
    ax.set_xticks(range(5), ["no\npatch", "never\nsaw it", "saw it", "saw K", "number,\nsaw it"])
    pct(ax, "y", (0, 1))
    ax.set_ylabel("right yes/no")
    ax.set_title("D  Yes/no wording (120 lists)")
    style(ax)
    save(fig, "14_gate_patch")


if __name__ == "__main__":
    for i in [int(a) for a in sys.argv[1:]] or range(15):
        globals()[f"fig{i}"]()
