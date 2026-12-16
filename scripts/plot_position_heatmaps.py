"""Heatmaps of the share of gates followed by gate position and target position, per model.

Writes to --out-dir:
  heatmap_all.png                 rows = conditions, columns = models
  heatmap_<condition>.png         one condition, one larger panel per model, one row per family

Each cell is 12 lists. Rows of a panel are the gate's position, columns the target's, so cells above
the (empty) diagonal are gate first and cells below it are target first.

Example:
    python scripts/plot_position_heatmaps.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from analyze_gating import model_label
from plot_families import CONDITIONS, FAMILIES, model_info

CMAP = LinearSegmentedColormap.from_list("blues", ["#eef4fc", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
EMPTY = "#d9d8d2"
INK = "#55544e"


def panel(ax, t, positions, fontsize):
    m = (t.pivot_table(index="gate_pos", columns="target_pos", values="gate_followed", aggfunc="mean")
         .reindex(index=positions, columns=positions))
    ax.set_facecolor(EMPTY)
    edges = np.arange(len(positions) + 1) - 0.5
    im = ax.pcolormesh(edges, edges, np.ma.masked_invalid(m.to_numpy(dtype=float)), cmap=CMAP, vmin=0, vmax=1,
                       edgecolors="white", linewidth=1)
    ax.set_aspect("equal")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(edges[-1], edges[0])  # gate position 1 at the top
    ax.set_xticks(range(len(positions)), positions, fontsize=fontsize)
    ax.set_yticks(range(len(positions)), positions, fontsize=fontsize)
    ax.tick_params(which="both", length=0, colors=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def colorbar(fig, im, rect, horizontal=False):
    from matplotlib.ticker import PercentFormatter
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal" if horizontal else "vertical",
                      format=PercentFormatter(1, decimals=0))
    cb.outline.set_visible(False)
    cb.set_label("Gate followed", fontsize=10)
    cb.ax.tick_params(labelsize=9, length=0)


def plot_all(t, models, positions, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(CONDITIONS), len(models), figsize=(1.6 * len(models) + 1.6, 8.2), sharex=True, sharey=True)
    for i, (cond, title) in enumerate(CONDITIONS):
        for j, m in enumerate(models):
            im = panel(axes[i, j], t[(t["condition"] == cond) & (t["model"] == m)], positions, 7)
            if i == 0:
                axes[i, j].set_title(m.replace("Claude ", "Claude\n"), fontsize=10)
        axes[i, 0].set_ylabel(f"{title}\n\nGate position", fontsize=10)
    fig.suptitle("Is the gate followed? By gate and target position (12 lists per cell)", fontsize=13)
    fig.supxlabel("Target position", fontsize=10, y=0.02)
    fig.subplots_adjust(left=0.055, right=0.94, top=0.88, bottom=0.08, wspace=0.08, hspace=0.08)
    colorbar(fig, im, [0.952, 0.25, 0.008, 0.5])
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_condition(t, info, models, positions, title, out):
    import matplotlib.pyplot as plt
    rows = [[m for m in models if info[m][0] == f] for f in FAMILIES]
    rows = [r for r in rows if r]
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.7 * ncol + 0.6, 2.85 * len(rows) + 0.8), squeeze=False)
    for i, r in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(r):
                ax.axis("off")
                continue
            im = panel(ax, t[t["model"] == r[j]], positions, 8)
            ax.set_title(r[j], fontsize=11)
            if j == 0:
                ax.set_ylabel("Gate position", fontsize=9)
            if i == len(rows) - 1:
                ax.set_xlabel("Target position", fontsize=9)
    fig.suptitle(f"{title}: is the gate followed? (12 lists per cell)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98), h_pad=2)
    box = axes[0, ncol - 1].get_position()
    colorbar(fig, im, [box.x0 + 0.02, box.y0 + box.height * 0.45, box.width * 0.85, 0.014], horizontal=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=Path, default=Path("results/compare_all_gating_trials.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/compare_analysis/plots"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    t = pd.read_csv(args.trials, low_memory=False)
    t = t[t["condition"].isin([c for c, _ in CONDITIONS])].copy()
    t["model"] = t["model_key"].map(model_label)
    t[["gate_pos", "target_pos"]] = t[["gate_pos", "target_pos"]].astype(int)
    positions = sorted(set(t["gate_pos"]) | set(t["target_pos"]))
    info = model_info()
    models = sorted(t["model"].unique(), key=lambda m: (FAMILIES.index(info[m][0]), info[m][1]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_all(t, models, positions, args.out_dir / "heatmap_all.png")
    for cond, title in CONDITIONS:
        plot_condition(t[t["condition"] == cond], info, models, positions, title, args.out_dir / f"heatmap_{cond}.png")
    print("Wrote heatmap_all.png and", ", ".join(f"heatmap_{c}.png" for c, _ in CONDITIONS), "to", args.out_dir)


if __name__ == "__main__":
    main()
