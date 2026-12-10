"""Round 3 summary (PLAN.md §4): reads the training summaries and R2_eval/, writes results.json.

  4.1  complete restoration on the test scenes, per policy
  4.2  learning efficiency: the skill's C_exec curve and the complete-goal validation curve, per run
  4.3  downstream failures on the test scenes, by first failing step
  4.4  the skill test (C_exec on 5000-5049) and Stage 3's verdict, from training

Run from the repository root:  PYTHONNOUSERSITE=1 python artifacts/round3_20261210/summarize.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "results.json"


def first_at(curve, level):
    """The first interactions count at which the curve reaches `level`, and whether it stays there."""
    for i, (steps, value) in enumerate(curve):
        if value >= level:
            return steps, all(v >= level for _, v in curve[i:])
    return None, False


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    result = {}
    for hole in ("chosen", "refused"):
        test = json.loads((HERE / "R2_eval" / f"test_{hole}.json").read_text())["policies"]
        runs = []
        for seed in range(4):
            folder = next((HERE / "R1_training" / hole / f"seed{seed}").glob("*/summary.json")).parent
            summary = json.loads((folder / "summary.json").read_text())
            policy = str(folder / "sac_hole_best.zip")
            t = test[policy]
            skill_curve = [(h["timesteps"], h["contract_rate_at_stop"]) for h in summary["history"]]
            val = json.loads((HERE / "R2_eval" / f"validation_{hole}_seed{seed}.json").read_text())["policies"]
            goal_curve = sorted((int(Path(p).stem.split("_")[1]), v["goal_met"] / v["episodes"]) for p, v in val.items())
            failures = Counter()
            for f in t["failures"]:
                if f["kind"] == "none":
                    continue
                if f["kind"] == "library":
                    failures[f"library: {f['step']}"] += 1
                elif f["kind"] == "hole":
                    failures["hole: " + ("fence broken" if f["fences_broken"] else "target not reached")] += 1
                else:
                    failures["goal unmet: " + ", ".join(f["unmet"])] += 1
            hole_steps = [s for r in t["rows"] for s in r["steps"] if s["action"].startswith("HOLE")]
            runs.append({
                "sac_seed": seed, "run": str(folder),
                "stage3_passed": summary["passed"], "selected_interactions": summary["selected"]["timesteps"],
                "validation_c_exec_selected": summary["selected"]["contract_rate_at_stop"],
                "skill_test_c_exec": summary["test"]["contract_rate_at_stop"],
                "test_goal_met": t["goal_met"], "test_goal_met_boolean": t["goal_met_boolean"], "test_episodes": t["episodes"],
                "test_hole_attempts_mean": float(np.mean([s["attempts"] for s in hole_steps])) if hole_steps else None,
                "skill_first_090": first_at(skill_curve, 0.9), "skill_first_100": first_at(skill_curve, 1.0),
                "goal_first_090": first_at(goal_curve, 0.9), "goal_best": max(v for _, v in goal_curve),
                "goal_at_selected": dict(goal_curve).get(summary["selected"]["timesteps"]),
                "goal_curve": goal_curve, "skill_curve": skill_curve,
                "test_failures": dict(failures),
            })
        result[hole] = runs
    OUT.write_text(json.dumps(result, indent=2))
    for hole, runs in result.items():
        print(f"\n{hole}")
        for r in runs:
            print(f"  seed {r['sac_seed']}: test goal {r['test_goal_met']}/50 (Boolean {r['test_goal_met_boolean']}); "
                  f"skill test C_exec {r['skill_test_c_exec']:.2f}; selected {r['selected_interactions']}; "
                  f"skill >=0.9 at {r['skill_first_090']}, 1.0 at {r['skill_first_100']}; "
                  f"goal >=0.9 at {r['goal_first_090']}, best {r['goal_best']:.2f}, at selected {r['goal_at_selected']}; "
                  f"failures {r['test_failures']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
