"""One figure comparing the position decoders across conditions.

Reads the per-condition CSVs that ndif_decode_position.py and ndif_position_offsets.py write with
--conditions <c> --tag _<c> (see docs/mechanistic.md) and draws each decoder's score by layer, one line per condition.

Top row (ndif_decode_position): gate and target position at the last prompt token (R^2), and the gate's position
at lines after it (R^2; dashed: the current-position-only baseline).
Bottom rows (ndif_position_offsets; r beyond the current position, 95% CI over base lists): gate after the gate
only, gate after both, target named only, target listed only, target after both.

Example:
    python scripts/plot_ndif_positions_by_condition.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import SERIES_COLORS, SERIES_MARKERS, _style_axes  # noqa: E402

CONDS = [("ignore", "Ignore"), ("dont_ignore", "Do not ignore"), ("reference", "Reference"), ("replace", "Replace")]
TOP = [("gate_at_end", "Gate position, last prompt token"), ("target_at_end", "Target position, last prompt token"),
       ("gate_after", "Gate position, lines after the gate"), ("target_named", "Target position, named not listed")]
OFFS = [("gate", "gate_only", "Gate, after the gate only"), ("gate", "both", "Gate, after gate and target"),
        ("target", "named", "Target, named by the gate only"), ("target", "listed", "Target, listed only (control)"),
        ("target", "both", "Target, after gate and target")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("results/ndif_analysis/positions_by_condition"))
    args = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dec = pd.concat([pd.read_csv(args.dir / f"ndif_decode_position_{c}.csv").assign(cond=c) for c, _ in CONDS])
    off = pd.concat([pd.read_csv(args.dir / f"ndif_position_offsets_{c}.csv").assign(cond=c) for c, _ in CONDS])
    off = off[off["offset"].astype(str) == "all"]
    layers = sorted(dec["layer"].unique())

    fig, axes = plt.subplots(3, 4, figsize=(17, 12), sharex=True)
    for ax, (name, title) in zip(axes[0], TOP):
        for k, (c, label) in enumerate(CONDS):
            r = dec[(dec["decoder"] == name) & (dec["cond"] == c)]
            ax.fill_between(r["layer"], r["r2"] - 1.96 * r["se"], r["r2"] + 1.96 * r["se"],
                            color=SERIES_COLORS[k], alpha=0.12, linewidth=0)
            ax.plot(r["layer"], r["r2"], color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=5,
                    linewidth=1.8, label=label)
        b = dec[(dec["decoder"] == name)]["baseline_r2"].iloc[0]
        if pd.notna(b):
            ax.axhline(b, color="#777777", linestyle="--", linewidth=1.2, label="Baseline (design only)")
        ax.set_title(f"{title}\n(held-out R²)", fontsize=10)
        ax.set_ylim(-0.1, 1.02)
    for ax, (var, sit, title) in zip(list(axes[1]) + list(axes[2]), OFFS):
        for k, (c, label) in enumerate(CONDS):
            r = off[(off["variable"] == var) & (off["situation"] == sit) & (off["cond"] == c)]
            ax.fill_between(r["layer"], r["lo"], r["hi"], color=SERIES_COLORS[k], alpha=0.12, linewidth=0)
            ax.plot(r["layer"], r["r"], color=SERIES_COLORS[k], marker=SERIES_MARKERS[k], markersize=5,
                    linewidth=1.8, label=label)
        ax.set_title(f"{title}\n(r beyond the current position)", fontsize=10)
        ax.set_ylim(-0.15, 1.0)
    for ax in axes.flat[:4 + len(OFFS)]:
        ax.axhline(0, color="#9c9b94", linewidth=0.8)
        ax.set_xticks(layers)
        _style_axes(ax)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    for ax in axes.flat[4 + len(OFFS):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Layer", fontsize=9)
    fig.suptitle("Gate and target position by condition (Llama 3.1 8B, full set, 360 lists per condition; "
                 "ridge probes, folds hold out base lists; 95% CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.dir / "positions_by_condition.png", dpi=140)
    print("Wrote", args.dir / "positions_by_condition.png")


if __name__ == "__main__":
    main()
