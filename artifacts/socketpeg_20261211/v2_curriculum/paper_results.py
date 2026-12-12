"""SocketPeg, second attempt: the manuscript's figure and table, from results_v2.json (summarize_v2.py).

Figure, socketpeg_learning.{png,pdf} with the data behind it in socketpeg_learning_data.csv:
validation scenes 500-519 at every checkpoint, four measures kept apart, as you asked:
  target reached where the executive stops; the contract there (target and fences, C_exec); a fence
  not robustly held there; complete restoration (the full plan, at 21 of the 30 checkpoints).
One row per run (top: with fences; bottom: target only), one cell per checkpoint, shaded by the
share of the 20 scenes (white to dark blue; grey: not measured, complete restoration only). The
runs jump between 0 and 1 from one checkpoint to the next, so a mean or median line would describe
no run. A white dot marks each run's selected checkpoint; dotted lines follow the curriculum's 30k
checkpoint and the primary budget (60k).

Table, socketpeg_table.{md,tex} with socketpeg_table_data.csv: each run at its selected checkpoint on
the final test scenes 4000-4049, and the references. Wilson intervals per run; four runs per
condition support no strong statistical claim.

Writes into paper/ (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python artifacts/socketpeg_20261211/v2_curriculum/paper_results.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
STYLE = {"with_fences": dict(label="with fences (the method)"),
         "target_only": dict(label="target only (P4 ablation)")}
INK, MUTED, NOT_MEASURED = "#0b0b0b", "#52514e", "#d9d8d4"
SCENES = 20
PANELS = (("target_reached", "Target reached"),       # at the executive's stop
          ("contract", "Contract (C_exec)"),            # at the stop
          ("fence_not_held", "A fence not held"),       # at the stop
          ("complete_restoration", "Complete restoration"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def interval(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return f"[{100 * low:.0f}, {100 * high:.0f}]%"


def value(row: dict, key: str):
    if key == "fence_not_held":
        return row["fence_not_held_at_stop"] / SCENES
    return row[key]


def figure(results: dict, out: Path) -> None:
    """One row per run, one column per checkpoint, one panel per measure; the selected checkpoint marked."""
    checkpoints = [c["interactions"] for c in next(iter(results["runs"].values()))["checkpoints"]]
    edges = np.array([checkpoints[0] - 2500, *[c + 2500 for c in checkpoints]]) / 1000
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(NOT_MEASURED)
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 2.9), sharex=True, sharey=True)
    rows, mesh = [], None
    for r, condition in enumerate(STYLE):
        runs = sorted((run for run in results["runs"].values() if run["reward"] == condition), key=lambda run: run["seed"])
        for c, (key, title) in enumerate(PANELS):
            ax = axes[r, c]
            grid = np.full((len(runs), len(checkpoints)), np.nan)
            for i, run in enumerate(runs):
                for j, point in enumerate(run["checkpoints"]):
                    share = value(point, key)
                    if share is not None:
                        grid[i, j] = share
                        rows.append({"panel": key, "condition": condition, "seed": run["seed"],
                                     "interactions": point["interactions"], "share": share})
                selected = (run["test"] or {}).get("selected", {}).get("timesteps")
                if selected is not None:
                    ax.plot(selected / 1000, i, "o", ms=3.2, mfc="white", mec=INK, mew=0.7)
            mesh = ax.pcolormesh(edges, np.arange(len(runs) + 1) - 0.5, np.ma.masked_invalid(grid), cmap=cmap,
                                 vmin=0, vmax=1, edgecolors="face", linewidth=0)
            for i in range(len(runs) - 1):   # white rules between runs
                ax.axhline(i + 0.5, color="white", lw=1.5)
            for x in (32.5, 62.5):   # after the curriculum's last ramp checkpoint (30k) and the primary budget (60k)
                ax.axvline(x, color=INK, lw=0.6, ls=":")
            ax.set_ylim(len(runs) - 0.5, -0.5)
            ax.set_yticks(range(len(runs)), [f"seed {run['seed']}" for run in runs])
            ax.tick_params(labelsize=6.5, colors=MUTED, length=2)
            for side in ax.spines.values():
                side.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=7.5, color=INK, loc="left")
            else:
                ax.set_xlabel("interactions (thousands)", fontsize=7, color=MUTED)
        axes[r, 0].set_ylabel(STYLE[condition]["label"].replace(" (", "\n("), fontsize=7, color=INK)
    bar = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label(f"share of {SCENES} validation scenes", fontsize=7, color=MUTED)
    bar.ax.tick_params(labelsize=6.5, colors=MUTED)
    bar.outline.set_visible(False)
    fig.savefig(out / "socketpeg_learning.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "socketpeg_learning.pdf", bbox_inches="tight")
    with open(out / "socketpeg_learning_data.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["panel", "condition", "seed", "interactions", "share"])
        writer.writeheader()
        writer.writerows(rows)


def table(results: dict, out: Path) -> None:
    rows = []
    for name, run in sorted(results["runs"].items(), key=lambda item: (item[1]["reward"] != "with_fences", item[1]["seed"])):
        test, s4 = run["test"] or {}, run["stage4"] or {}
        full, relearned, positive = s4.get("full") or {}, s4.get("relearned"), s4.get("positive_only")
        n = full.get("episodes", 0)
        rows.append({
            "run": f"{STYLE[run['reward']]['label'].split(' (')[0]}, SAC seed {run['seed']}",
            "selected_at": test.get("selected", {}).get("timesteps"),
            "validation_contract": test.get("selected", {}).get("contract_rate_at_stop"),
            "test_target": round(50 * test.get("reached_rate", 0)), "test_contract": round(50 * test.get("contract_rate_at_stop", 0)),
            "test_fence_not_held_at_stop": test.get("episodes_with_a_fence_not_held_at_stop"),
            "test_fence_broken_during": test.get("episodes_with_a_fence_broken_during"),
            "full": full.get("complete_goal_met"), "full_boolean": full.get("complete_goal_met_boolean"), "n": n,
            "relearned": relearned and ("no plan" if relearned["plans"] == ["no plan"] else relearned["complete_goal_met"]),
            "positive_g_plus": positive and positive["positive_goal_met"], "positive_g": positive and positive["complete_goal_met"],
            "persistent_displacement": run["displacement"]["persistent"],
        })
    refs = results["references"] or {}
    note = ("Each run at its validation-selected checkpoint (budget 60k unless the pre-registered rule extended it), "
            "on 50 final test configurations (4000-4049) that no earlier SocketPeg run used. Target and contract are "
            "judged where the executive stops the skill; the complete signed restoration goal is judged robustly "
            "after the planned inverse (Boolean in brackets). Training used a start-state curriculum; validation, "
            "test and execution start at the 60 mm handoff. Wilson intervals per run; four runs per condition do "
            "not support strong statistical claims.")
    header = ["Run", "Selected at", "Test: target", "Test: contract", "Fence not held at stop", "Complete goal (Stage 4)",
              "95% interval", "Relearned", "Positive-only plan: G+ / G"]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    tex = ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
           "\\caption{SocketPeg: the learned securing skill and the full inverse on 50 unseen configurations (4000--4049).}",
           "\\label{tab:socketpeg}", "\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
           " & ".join(h.replace("%", "\\%") for h in header) + " \\\\", "\\midrule"]
    for r in rows:
        cells = [r["run"], f"{r['selected_at'] / 1000:g}k" if r["selected_at"] else "—",
                 f"{r['test_target']}/50", f"{r['test_contract']}/50", f"{r['test_fence_not_held_at_stop']}",
                 f"{r['full']}/{r['n']} ({r['full_boolean']})" if r["n"] else "—",
                 interval(r["full"], r["n"]) if r["n"] else "—",
                 "—" if r["relearned"] is None else r["relearned"] if r["relearned"] == "no plan" else f"{r['relearned']}/50",
                 f"{r['positive_g_plus']} / {r['positive_g']}" if r["positive_g_plus"] is not None else "—"]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("%", "\\%") for c in cells) + " \\\\")
    for key, label in (("scripted", "scripted securing grasp"), ("scripted_positive_only", "scripted, positive-only plan"),
                       ("library_only", "library only")):
        s = refs.get(key)
        if s:
            cells = [label, "—", "—", "—", "—", f"{s['complete_goal_met']}/{s['episodes']} ({s['complete_goal_met_boolean']})",
                     interval(s["complete_goal_met"], s["episodes"]), "—",
                     f"{s['positive_goal_met']} / {s['complete_goal_met']}" if key == "scripted_positive_only" else "—"]
            md.append("| " + " | ".join(cells) + " |")
            tex.append(" & ".join(c.replace("%", "\\%") for c in cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "", f"\\vspace{{2pt}}\\parbox{{\\textwidth}}{{\\scriptsize {note}}}",
            "\\end{table*}"]
    (out / "socketpeg_table.md").write_text("\n".join(md) + f"\n\n{note}\n")
    (out / "socketpeg_table.tex").write_text("\n".join(tex) + "\n")
    with open(out / "socketpeg_table_data.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE / "results_v2.json")
    ap.add_argument("--out-dir", type=Path, default=HERE / "paper")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = ("socketpeg_learning.png", "socketpeg_learning.pdf", "socketpeg_learning_data.csv",
             "socketpeg_table.md", "socketpeg_table.tex", "socketpeg_table_data.csv")
    for name in names:
        if (args.out_dir / name).exists():
            raise SystemExit(f"{args.out_dir / name} exists; never overwritten")
    results = json.loads(args.results.read_text())
    figure(results, args.out_dir)
    table(results, args.out_dir)
    print(f"wrote {', '.join(names)} into {args.out_dir}")


if __name__ == "__main__":
    main()
