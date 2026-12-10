"""Round 3 figure: learning curves of the chosen and the refused Stow hole, 4 SAC seeds each.

Left: the skill's contract at Stage 4's stopping point (C_exec) on validation scenes 4000-4019.
Right: the complete signed restoration on the same scenes, the full plan run by the executive.
Thin lines are seeds; thick lines the median over seeds. Colours are the reference palette's slots 1
and 2; the refused hole is also dashed, so identity never rests on colour alone.

Run from the repository root:  PYTHONNOUSERSITE=1 python artifacts/round3_20261210/figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "paper"
STYLE = {"chosen": dict(color="#2a78d6", ls="-", label="chosen: clear_of_walls(A)"),
         "refused": dict(color="#eb6834", ls="--", label="refused: in_region(A, src_a)")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name in ("learning_curves.png", "learning_curves.pdf"):
        if (OUT / name).exists():
            raise SystemExit(f"{OUT / name} exists; never overwritten")
    results = json.loads((HERE / "results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    panels = (("skill_curve", "Skill contract at the stop (validation)"),
              ("goal_curve", "Complete restoration (validation)"))
    for ax, (key, title) in zip(axes, panels):
        for hole, style in STYLE.items():
            curves = [np.array(run[key], dtype=float) for run in results[hole]]
            x = curves[0][:, 0] / 1000
            for c in curves:
                ax.plot(c[:, 0] / 1000, c[:, 1], color=style["color"], ls=style["ls"], lw=0.8, alpha=0.35)
            median = np.median(np.stack([c[:, 1] for c in curves]), axis=0)
            ax.plot(x, median, color=style["color"], ls=style["ls"], lw=2.0, label=style["label"])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("interactions (thousands)", fontsize=8, color=MUTED)
        ax.set_xlim(0, 122)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(labelsize=7, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylabel("share of 20 scenes", fontsize=8, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "learning_curves.png", dpi=200)
    fig.savefig(OUT / "learning_curves.pdf")
    print(f"wrote {OUT}/learning_curves.png and .pdf")


if __name__ == "__main__":
    main()
