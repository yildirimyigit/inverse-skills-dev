"""SocketPress reaching handoff, option A: collect the results (artifacts/press_reach_train_20261217/PROTOCOL.md §4, §6-8).

Reads each run's summary.json under A/, the Stage 4 records under A/stage4/ and the references under
stage4/. Writes:
- A/results.json: per run and per condition, the measures the protocol names, the pass marks, and the
  medians and ranges over the 4 SAC seeds;
- A/learning_curves.{png,pdf} and A/learning_curves_data.csv: the validation record of every run;
- A/training_return.{png,pdf}: the mean return of the training episodes between validations (its data
  is in results.json, under each run's validation_history).
Refuses to overwrite any of them.

Run from the repository root:  PYTHONNOUSERSITE=1 python scripts/press_reach_summarize.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FOLDER = Path("artifacts/press_reach_train_20261217")
RUNS = FOLDER / "A"
OUTPUTS = [RUNS / name for name in ("results.json", "learning_curves.png", "learning_curves.pdf",
                                    "learning_curves_data.csv", "training_return.png", "training_return.pdf")]
EPISODE_STEPS = 40
VALIDATION_SCENES = 20
# The SocketPeg figure's colours and line styles, so the two domains' figures read the same way.
STYLE = {"with_fences": dict(color="#2a78d6", ls="-", label="with fences (main)"),
         "fence_free": dict(color="#eb6834", ls="--", label="fence-free (ablation)")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
STAGE4_KEYS = ("episodes", "complete_goal_met", "complete_goal_met_boolean", "positive_goal_met", "concealed",
               "unmet_literals", "extracted", "stabilized", "restored_after_first_extract",
               "complete_goal_met_and_stabilized", "complete_goal_met_not_stabilized", "max_rise_mm",
               "median_max_rise_mm", "pressing_robust_throughout_lift", "pressing_robustly_false_at_lowest",
               "forward_again_ok", "forward_rerolls", "diverging_steps", "plans")


def spread(values) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(values)), "min": min(values), "max": max(values)}


def run_record(run: Path) -> dict:
    s = json.loads((run / "summary.json").read_text())
    return {
        "run": run.name, "reward": s["reward"], "seed": s["seed"], "stop": s["stop"], "decisions": s["decisions"],
        "minutes": round(s["minutes"], 1), "discovered_at": s["discovered_at"], "resumes": s["resumes"],
        "selected_decisions": s["selected"]["timesteps"],
        "validation_c_exec": s["selected"]["contract_rate_at_stop"],
        "first_validation_at_90": s["first_validation_at_90"],
        "best_reproduces_its_record": s["best_reproduces_its_record"],
        "passed": s["passed"],
        "reference_scripted_c_exec": s["reference_scripted"]["contract_rate_at_stop"],
        "validation_history": [{k: v for k, v in h.items() if k != "episodes"} for h in s["history"]],
        "test": {k: v for k, v in s["test"].items() if k != "episodes"},
    }


def stage4_record(record: dict) -> dict:
    out = {"checkpoint": record["inputs"].get("checkpoint")}
    for name, result in record["conditions"].items():
        s = result["summary"]
        out[name] = {k: s.get(k) for k in STAGE4_KEYS}
        if "learned" in s:
            out[name]["learned"] = s["learned"]
    if "learned_operator" in record:
        op = record["learned_operator"]
        out["learned_operator"] = {"pre": op["action"]["pre"], "pre_absent": op["action"]["pre_absent"],
                                   "add": op["action"]["add"], "delete": op["action"]["delete"],
                                   "effects_contain_the_target": op["effects_contain_the_target"],
                                   "plan_at_the_stage2_start": op["plan_at_the_stage2_start"],
                                   "rollouts": op["rollouts"], "handoff_summary": op["handoff_summary"]}
    return out


def figure(runs: list[dict]) -> list[dict]:
    """Three panels from the validation record; one line per run, ending where the run stopped."""
    panels = (("contract_rate_at_stop", "Skill contract at the stop (C_exec)"),
              ("reached_rate", "Target reached"),
              ("episodes_with_a_fence_broken_during", "A fence broken during the skill"))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.8), sharey=True)
    rows = []
    for ax, (key, title) in zip(axes, panels):
        for r in runs:
            style = STYLE[r["reward"]]
            x = [h["timesteps"] / 1000 for h in r["validation_history"]]
            y = [h[key] / (VALIDATION_SCENES if key.startswith("episodes") else 1) for h in r["validation_history"]]
            label = style["label"] if r["seed"] == 0 else None
            ax.plot(x, y, color=style["color"], ls=style["ls"], lw=1.0, alpha=0.8, label=label)
            rows += [{"panel": key, "condition": r["reward"], "seed": r["seed"], "decisions": int(a * 1000), "share": b}
                     for a, b in zip(x, y)]
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("decisions (thousands)", fontsize=8, color=MUTED)
        ax.set_xlim(0, 1010)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(labelsize=7, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylabel(f"share of {VALIDATION_SCENES} validation scenes", fontsize=8, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RUNS / "learning_curves.png", dpi=200)
    fig.savefig(RUNS / "learning_curves.pdf")
    return rows


def return_figure(runs: list[dict]) -> None:
    """Mean training return per episode between validations: -40 is its minimum (the target never reached)."""
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for r in runs:
        style = STYLE[r["reward"]]
        x = [h["timesteps"] / 1000 for h in r["validation_history"]]
        y = [h["training"]["mean_return"] for h in r["validation_history"]]
        ax.plot(x, y, color=style["color"], ls=style["ls"], lw=1.0, alpha=0.8,
                label=style["label"] if r["seed"] == 0 else None)
    ax.axhline(-EPISODE_STEPS, color=MUTED, lw=0.6, ls=":")
    ax.set_title("Training return per episode (each run's own reward)", fontsize=9, color=INK, loc="left")
    ax.set_xlabel("decisions (thousands)", fontsize=8, color=MUTED)
    ax.set_xlim(0, 1010)
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(labelsize=7, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RUNS / "training_return.png", dpi=200)
    fig.savefig(RUNS / "training_return.pdf")


def main() -> None:
    for path in OUTPUTS:
        if path.exists():
            raise SystemExit(f"{path} exists; results are never overwritten")
    run_dirs = sorted((p for p in RUNS.iterdir() if (p / "summary.json").exists()),
                      key=lambda p: (p.name.split("_seed")[0] != "with_fences", int(p.name.split("_seed")[1].split("_")[0])))
    runs = [run_record(p) for p in run_dirs]
    results = {"runs": runs, "stage4": {}, "references": {}}
    for path in sorted((RUNS / "stage4").glob("*.json")):
        results["stage4"][path.stem] = stage4_record(json.loads(path.read_text()))
    for path in sorted((FOLDER / "stage4").glob("references_*.json")):
        record = json.loads(path.read_text())
        for name, result in record["conditions"].items():
            results["references"][name] = {k: result["summary"].get(k) for k in STAGE4_KEYS}

    # Pass marks (§4 for every run; §6 for the main runs) and option B's rule (§7)
    passes = {}
    for r in runs:
        key = f"{r['reward']}_seed{r['seed']}"
        entry = {"validation_c_exec_at_least_0.9": r["passed"]}
        record = results["stage4"].get(key)
        if r["reward"] == "with_fences" and record:
            entry.update({
                "full_complete_goal_at_least_40": record["full"]["complete_goal_met"] >= 40,
                "full_stabilized_at_least_40": record["full"]["stabilized"] >= 40,
                "relearned_complete_goal_at_least_40": record["relearned"]["complete_goal_met"] >= 40,
                "relearned_effects_contain_the_target": record["learned_operator"]["effects_contain_the_target"],
            })
        passes[key] = entry
    main_passing = sum(passes[f"with_fences_seed{r['seed']}"]["validation_c_exec_at_least_0.9"]
                       for r in runs if r["reward"] == "with_fences")
    results["pass_marks"] = passes
    results["option_b"] = {"main_runs_meeting_the_validation_mark": main_passing, "runs": main_passing < 3}

    spreads = {}
    for reward in STYLE:
        group = [r for r in runs if r["reward"] == reward]
        records = [results["stage4"].get(f"{reward}_seed{r['seed']}", {}) for r in group]
        spreads[reward] = {
            "runs": len(group),
            "decisions": spread([r["decisions"] for r in group]),
            "validation_c_exec": spread([r["validation_c_exec"] for r in group]),
            "selected_decisions": spread([r["selected_decisions"] for r in group]),
            "test_c_exec": spread([r["test"]["contract_rate_at_stop"] for r in group]),
            **{f"{c}_{m}": spread([rec.get(c, {}).get(m) for rec in records])
               for c in ("full", "positive_only", "relearned")
               for m in ("complete_goal_met", "stabilized", "complete_goal_met_and_stabilized", "concealed")},
        }
    results["over_seeds"] = spreads

    rows = figure(runs)
    return_figure(runs)
    with open(RUNS / "learning_curves_data.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["panel", "condition", "seed", "decisions", "share"])
        writer.writeheader()
        writer.writerows(rows)
    (RUNS / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"pass_marks": passes, "option_b": results["option_b"], "over_seeds": spreads}, indent=1))
    print("wrote " + ", ".join(str(p) for p in OUTPUTS))


if __name__ == "__main__":
    main()
