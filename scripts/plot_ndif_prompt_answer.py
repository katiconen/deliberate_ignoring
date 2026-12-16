"""Does the Ignore / Do-not-ignore difference at the target in the prompt reappear at the target's answer?

For each matched pair (gate listed first), delta = a_ignore - a_dont_ignore is taken at the target's
instruction line in the prompt (instr_end) and at the target's answer line, and the two are compared by cosine
similarity, layer by layer. As references, the prompt delta of one list is compared with the answer delta
of lists from other base lists (same wording number, or different). 95% CIs resample base lists.

Answer positions:
  after_number  right after the target's number in the answer, where the model decides what to write: the
                token before the answer's first word (answer_start); if the line has nothing after the
                number ("7." alone, which is how half of the followed Ignore lists skip it), the number's
                last token. A pair is used if both lists wrote a line for the target.
  answer_end    the last token of the target's answer line, for pairs where both lists wrote an answer.
Caveat: before the target's answer the two lists have usually written different text (at least at the gate's
own line), and at these positions the next token differs, so answer-side deltas mix in more than the gate.

Writes to --out-dir:
  ndif_prompt_answer_by_layer.png  same layer in prompt and answer: same list vs other lists
  ndif_prompt_answer_layers.png    same list, every prompt layer against every answer layer
  ndif_prompt_answer.csv           the numbers behind the first figure

Example:
    python scripts/plot_ndif_prompt_answer.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_activations import load, outcomes  # noqa: E402

POSITIONS = [("after_number", "Right after the target's number in the answer"),
             ("answer_end", "End of the target's answer line")]
SERIES = [("same", "Same list"), ("other_same", "Other lists, same wording"),
          ("other_diff", "Other lists, different wording")]


def add_after_number(idx):
    """Rows of kind after_number: answer_start, or answer_end when the line has no answer_start."""
    key = ["run", "item"]
    starts = idx[idx["kind"] == "answer_start"]
    ends = idx[idx["kind"] == "answer_end"]
    empty = ends[~ends.set_index(key).index.isin(starts.set_index(key).index)]
    return pd.concat([idx, starts.assign(kind="after_number"), empty.assign(kind="after_number")])


def target_deltas(idx, acts, kind):
    """Per base list (gate first): delta at the target for `kind`, as a DataFrame of info plus array."""
    key = ["pair", "kind", "item"]
    ign = idx[idx["condition"] == "ignore"].set_index(key)
    don = idx[idx["condition"] == "dont_ignore"].set_index(key)["src"]
    ign = ign[(ign.index.get_level_values("kind") == kind) & (ign["gate_pos"] < ign["target_pos"])]
    ign = ign[(ign.index.get_level_values("item") == ign["target_pos"]) & ign.index.isin(don.index)]
    d = acts[ign["src"].to_numpy()].astype(np.float32) - acts[don.loc[ign.index].to_numpy()].astype(np.float32)
    info = ign.reset_index()[["pair", "base_list", "wording", "gate_followed"]]
    return info, d


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--acts", type=Path, default=Path("results/ndif_acts/ignore_full"))
    p.add_argument("--trials", type=Path, default=Path("results/ndif_ignore_full_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ndif_analysis/full"))
    p.add_argument("--boot", type=int, default=1000)
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    idx, acts, meta = load(args.acts)
    idx["src"] = np.arange(len(idx))  # row in acts
    idx = idx.merge(outcomes(args.trials), on="pair", how="left")
    idx = add_after_number(idx)
    layers = meta["layers"]
    ip, dp = target_deltas(idx, acts, "instr_end")
    # For answer_end, keep only lines with an answer in both lists (both have an answer_start).
    with_answer = idx[idx["kind"] == "answer_start"].groupby(["pair", "item"]).size()
    with_answer = set(with_answer[with_answer == 2].index)

    rows, layer_maps = [], {}
    fig, axes = plt.subplots(1, len(POSITIONS), figsize=(12, 4.8), sharey=True)
    for ax, (kind, title) in zip(axes, POSITIONS):
        ia, da = target_deltas(idx, acts, kind)
        if kind == "answer_end":
            tp = idx.drop_duplicates("pair").set_index("pair")["target_pos"]
            keep = [(b, tp[b]) in with_answer for b in ia["pair"]]
            ia, da = ia[keep].reset_index(drop=True), da[np.array(keep)]
        m = ip.reset_index().merge(ia.reset_index(), on="pair", suffixes=("_p", "_a"))
        P, A = unit(dp[m["index_p"].to_numpy()]), unit(da[m["index_a"].to_numpy()])  # [n, L, d]
        C = np.einsum("ild,jld->lij", P, A)  # prompt of list i vs answer of list j, same layer
        n = len(m)
        w, bl = m["wording_p"].to_numpy(), m["base_list_p"].to_numpy()
        other = bl[:, None] != bl[None, :]  # other lists: other base lists (not just another wording)
        masks = {"same": np.eye(n, dtype=bool), "other_same": (w[:, None] == w[None, :]) & other,
                 "other_diff": (w[:, None] != w[None, :]) & other}
        ub, inv = np.unique(bl, return_inverse=True)
        for k, (s, label) in enumerate(SERIES):
            mean = C[:, masks[s]].mean(1)
            boots = []
            for _ in range(args.boot):
                draw = rng.integers(0, len(ub), len(ub))  # resample base lists
                cnt = np.bincount(draw, minlength=len(ub)).astype(float)[inv]
                wt = cnt[:, None] * cnt[None, :] * masks[s] if s != "same" else np.diag(cnt)
                boots.append((C * wt).sum((1, 2)) / wt.sum())
            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
            ax.fill_between(layers, lo, hi, color=SERIES_COLORS[k], alpha=0.15, linewidth=0)
            ax.plot(layers, mean, color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=6, linewidth=2,
                    label=label)
            rows += [{"position": kind, "series": s, "layer": L, "mean": mean[j], "lo": lo[j], "hi": hi[j],
                      "n_lists": n, "n_followed": int(m["gate_followed_p"].sum())} for j, L in enumerate(layers)]
        layer_maps[kind] = (np.einsum("ild,ikd->lk", P, A) / n, n)
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
        ax.set_title(f"{title}\n({n} lists, Ignore followed in {int(m['gate_followed_p'].sum())})", fontsize=10)
        ax.set_xticks(layers)
        ax.set_xlabel("Layer (same in prompt and answer)", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        _style_axes(ax)
    axes[0].set_ylabel("Cosine similarity: target's difference\nin the prompt vs at its answer", fontsize=9)
    axes[0].set_ylim(-0.1, 0.6)
    fig.suptitle("Does the Ignore - Do-not-ignore difference at the target in the prompt reappear at its answer?\n"
                 "(Llama 3.1 8B, gate listed first; 95% bootstrap CI over lists)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_dir / "ndif_prompt_answer_by_layer.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(args.out_dir / "ndif_prompt_answer.csv", index=False)

    fig, axes = plt.subplots(1, len(POSITIONS), figsize=(11, 4.8))
    for ax, (kind, title) in zip(axes, POSITIONS):
        M, n = layer_maps[kind]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-0.5, vmax=0.5, origin="lower")
        for i in range(len(layers)):
            for j in range(len(layers)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 0.3 else "#333")
        ax.set_xticks(range(len(layers)), layers)
        ax.set_yticks(range(len(layers)), layers)
        ax.set_xlabel("Layer at the answer", fontsize=9)
        ax.set_ylabel("Layer at the target in the prompt", fontsize=9)
        ax.set_title(f"{title}\n(same list, mean over {n} lists)", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Cosine similarity")
    fig.suptitle("Target's Ignore - Do-not-ignore difference: every prompt layer against every answer layer",
                 fontsize=11)
    fig.savefig(args.out_dir / "ndif_prompt_answer_layers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote two figures and ndif_prompt_answer.csv to", args.out_dir)


if __name__ == "__main__":
    main()
