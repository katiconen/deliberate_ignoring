"""Figures for ndif_position_transfer.py (position decoders trained on one condition, tested on the others).

ndif_position_transfer_layers.png: one panel per decoder; for each test condition, r by layer when the decoder is
trained on the same condition (solid, 95% CI over base lists) and the mean r when it is trained on each of the
other three conditions (dashed).
ndif_position_transfer_L{layer}.png: the full train x test matrix of r for each decoder at one layer.

Example:
    python scripts/plot_ndif_position_transfer.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402
from ndif_position_transfer import CONDS, DECODERS, SHORT  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("results/ndif_analysis/position_transfer"))
    p.add_argument("--matrix-layers", type=int, nargs="+", default=[12, 24])
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = pd.read_csv(args.dir / "ndif_position_transfer.csv")
    layers = sorted(res["layer"].unique())

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), sharex=True)
    for ax, (name, kind, title) in zip(axes.flat, DECODERS):
        d = res[res["decoder"] == name]
        for k, c in enumerate(CONDS):
            same = d[(d["train"] == c) & (d["test"] == c)].sort_values("layer")
            other = d[(d["train"] != c) & (d["test"] == c)].groupby("layer")["r"].mean()
            ax.fill_between(same["layer"], same["lo"], same["hi"], color=SERIES_COLORS[k], alpha=0.12, linewidth=0)
            ax.plot(same["layer"], same["r"], color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=5,
                    linewidth=1.8, label=f"{SHORT[c]}: trained on {SHORT[c]}")
            ax.plot(other.index, other.values, color=SERIES_COLORS[k], linestyle="--", linewidth=1.4,
                    label=f"{SHORT[c]}: trained on the others (mean)")
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
        ax.set_ylim(-0.1 if kind == "res" else 0, 1.0)
        ax.set_xticks(layers)
        ax.set_title(title + ("\n(r beyond the current position)" if kind == "res" else "\n(r with the position)"),
                     fontsize=9.5)
        _style_axes(ax)
    axes.flat[0].legend(fontsize=7, frameon=False, loc="lower right", ncol=1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Held-out r on the test condition", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle("Do position decoders transfer across conditions? Colour = test condition; solid = trained on the "
                 "same condition (95% CI over base lists), dashed = trained on another condition (mean of three)\n"
                 "(Llama 3.1 8B, full set, 360 lists per condition; ridge probes; folds hold out base lists in both "
                 "conditions)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.dir / "ndif_position_transfer_layers.png", dpi=140)
    plt.close(fig)

    labels = [SHORT[c] for c in CONDS]
    for L in args.matrix_layers:
        fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))
        for ax, (name, kind, title) in zip(axes.flat, DECODERS):
            d = res[(res["decoder"] == name) & (res["layer"] == L)]
            m = d.pivot(index="train", columns="test", values="r").loc[CONDS, CONDS].to_numpy()
            # colour scaled to each panel's diagonal so that "how much is kept" reads the same across panels
            vmax = max(np.nanmax(np.diag(m)), 0.05)
            ax.imshow(m, cmap="Blues", vmin=0, vmax=vmax)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if m[i, j] > 0.6 * vmax else "#1a1a1a",
                            fontweight="bold" if i == j else "normal")
            ax.set_xticks(range(4), labels, fontsize=8, rotation=20)
            ax.set_yticks(range(4), labels, fontsize=8)
            ax.set_title(title, fontsize=9.5)
        for ax in axes[:, 0]:
            ax.set_ylabel("Trained on", fontsize=9)
        for ax in axes[-1]:
            ax.set_xlabel("Tested on", fontsize=9)
        fig.suptitle(f"Position decoders, trained on one condition and tested on each, layer {L}: held-out r "
                     "(top row: r with the position; bottom row: r beyond the current position).\n"
                     "Shading runs from 0 to the panel's best diagonal value.", fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(args.dir / f"ndif_position_transfer_L{L}.png", dpi=140)
        plt.close(fig)
    print("Wrote figures to", args.dir)


if __name__ == "__main__":
    main()
