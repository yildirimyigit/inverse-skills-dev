"""The feasibility checks after the reset fix, against the records committed before it.

The reset fix (d7753a7) rebuilds the scene at every reset. Stages 0-2 were rerun with the same
scripts, seeds and arguments as the committed records, into new files:

  Stage 0  artifacts/socket/stage0_gate_calibrated.json (the confirming run; sweep scenes 103-105)
  Stage 1  artifacts/socket/stage1_operator.json
  Stage 2  artifacts/socket/stage2_plan.json and artifacts/socket/hole_spec.json

This compares them: each verdict scene by scene, the largest score difference, and whether the
symbolic results (the goal, the plans, the hole sets, the learning problem) are identical.

Writes compare.json beside this script (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python artifacts/socketpeg_20261211/F_feasibility/compare.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "socket"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def largest_difference(old: dict, new: dict) -> float:
    return max(abs(old[k] - new[k]) for k in old)


def stage0(old: dict, new: dict) -> dict:
    a = [{"seed": o["seed"], "restored_before": o["restored_robustly"], "restored_after": n["restored_robustly"],
          "divergent_steps_after": sum(bool(s["divergence"]) for s in n["steps"]),
          "largest_score_difference": largest_difference(o["final_scores"], n["final_scores"])}
         for o, n in zip(old["A"], new["A"], strict=True)]
    b = [{"seed": o["seed"], "left_home_before": o["socket_left_home"], "left_home_after": n["socket_left_home"],
          "shift_mm_before": o["socket_shift_mm"], "shift_mm_after": n["socket_shift_mm"]}
         for o, n in zip(old["B"], new["B"], strict=True)]
    c_changed = [{"seed": o["seed"], "offset_mm": o["offset_mm"], "grip_command": o["grip_command"],
                  "secured_before": o["secured_score"], "secured_after": n["secured_score"],
                  "succeeded_before": o["extraction_succeeded"], "succeeded_after": n["extraction_succeeded"]}
                 for o, n in zip(old["C"], new["C"], strict=True)
                 if o["extraction_succeeded"] != n["extraction_succeeded"]]
    d = [{"seed": o["seed"], "left_home_before": o["socket_left_home"], "left_home_after": n["socket_left_home"]}
         for o, n in zip(old["D_default_numerics"], new["D_default_numerics"], strict=True)]
    return {"same_seeds": old["seeds"] == new["seeds"] and old["sweep_seeds"] == new["sweep_seeds"],
            "summary_before": old["summary"], "summary_after": new["summary"],
            "C_confusion_before": old["C_confusion"], "C_confusion_after": new["C_confusion"],
            "A": a, "B": b, "C_outcomes_changed": c_changed, "C_grips": len(new["C"]), "D": d}


def stage1(old: dict, new: dict) -> dict:
    def signed(record):
        return sorted((t["key"], t["polarity"]) for t in record["operator"]["inverse_target_terms"])
    return {"same_seeds": old["seeds"] == new["seeds"],
            "same_goal": signed(old) == signed(new),
            "same_signed_operator": old["signed"] == new["signed"],
            "goal": [f"{'' if p == 'positive' else 'not '}{k}" for k, p in signed(new)],
            "designed_effects_extracted": new["designed_effects_extracted"]}


def stage2(old: dict, new: dict, old_spec: dict, new_spec: dict) -> dict:
    same_states = [o["state"] == n["state"] for o, n in zip(old["seeds"], new["seeds"], strict=True)]
    return {"same_seeds": [r["seed"] for r in old["seeds"]] == [r["seed"] for r in new["seeds"]],
            "same_measured_states": all(same_states),
            "same_plan": old["plan"] == new["plan"],
            "same_library_only": old["library_only"] == new["library_only"],
            "same_with_scripted_secure": old["with_scripted_secure"] == new["with_scripted_secure"],
            "same_hole_sets": old["alternatives"] == new["alternatives"],
            "same_hole_spec": old_spec == new_spec,
            "passed_after": new["passed"], "plan": new["plan"]}


def main() -> None:
    out = HERE / "compare.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    result = {
        "stage0": stage0(load(OLD / "stage0_gate_calibrated.json"), load(HERE / "stage0_gate_after_reset_fix.json")),
        "stage1": stage1(load(OLD / "stage1_operator.json"), load(HERE / "stage1_operator_after_reset_fix.json")),
        "stage2": stage2(load(OLD / "stage2_plan.json"), load(HERE / "stage2_plan_after_reset_fix.json"),
                         load(OLD / "hole_spec.json"), load(HERE / "hole_spec_after_reset_fix.json")),
    }
    s0 = result["stage0"]
    print("Stage 0 summary  before:", s0["summary_before"])
    print("                 after: ", s0["summary_after"])
    print("C confusion      before:", s0["C_confusion_before"])
    print("                 after: ", s0["C_confusion_after"])
    print(f"C outcomes changed: {len(s0['C_outcomes_changed'])} of {s0['C_grips']} grips")
    print("Stage 1:", {k: v for k, v in result["stage1"].items() if k != "goal"})
    print("Stage 2:", {k: v for k, v in result["stage2"].items() if k != "plan"})
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
