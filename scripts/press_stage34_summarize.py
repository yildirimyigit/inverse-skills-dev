"""SocketPress Stages 3 and 4: collect the results (artifacts/press_stage34_20261216/PROTOCOL.md §4-5, §7).

Reads every run's summary.json under stage3/ and the Stage 4 records under stage4/, and writes
results.json: per run and per condition, the measures the protocol names, the pass marks, and the
medians and ranges over the 4 SAC seeds. Also checks the pairing the protocol states: a run with fences
and the fence-free run with the same SAC seed have the same policy weights at every checkpoint until a
fence term first differs from zero in training.

Run: PYTHONNOUSERSITE=1 python scripts/press_stage34_summarize.py
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

FOLDER = Path("artifacts/press_stage34_20261216")
OUT = FOLDER / "results.json"
EPISODE_STEPS = 40
LEARNING_STARTS = 1_000


def weights(checkpoint: Path) -> str:
    """The hash of the policy's weights inside a checkpoint (the zip itself carries timestamps)."""
    with zipfile.ZipFile(checkpoint) as z:
        return hashlib.sha256(z.read("policy.pth")).hexdigest()


def spread(values) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"median": None, "min": None, "max": None}
    return {"median": float(np.median(values)), "min": min(values), "max": max(values)}


def stage3(run: Path) -> dict:
    s = json.loads((run / "summary.json").read_text())
    episodes = s["training_episodes"]
    random_phase = episodes[:LEARNING_STARTS // EPISODE_STEPS]           # before the first gradient step
    first_penalty = next((k * EPISODE_STEPS for k, e in enumerate(episodes) if e["fence_penalty_steps"]), None)
    test = s["test"]
    return {
        "run": run.name, "reward": s["reward"], "seed": s["seed"], "minutes": round(s["minutes"], 1),
        "selected_interactions": s["selected"]["timesteps"],
        "validation_c_exec": s["selected"]["contract_rate_at_stop"],
        "first_validation_at_90": s["first_validation_at_90"],
        "best_reproduces_its_record": s["best_reproduces_its_record"],
        "passed": s["passed"],
        "validation_c_exec_by_checkpoint": {h["timesteps"]: h["contract_rate_at_stop"] for h in s["history"]},
        "validation_fence_broken_during_by_checkpoint": {h["timesteps"]: h["episodes_with_a_fence_broken_during"]
                                                         for h in s["history"]},
        "reference_scripted_c_exec": s["reference_scripted"]["contract_rate_at_stop"],
        "test": {k: test[k] for k in ("contract_rate_at_stop", "reached_rate", "contract_rate_at_40", "mean_steps",
                                      "episodes_with_a_fence_broken_at_stop", "episodes_with_a_fence_not_held_at_stop",
                                      "episodes_with_a_fence_broken_during", "fence_broken_steps", "fence_not_held_steps",
                                      "episodes_peg_left_socket", "max_socket_shift_mm", "max_socket_rise_mm",
                                      "median_press_force_at_stop_n", "max_hand_offset_at_stop_mm", "handoffs_valid")},
        "training": {
            "episodes": len(episodes),
            "reached_target": sum(e["first_satisfied_step"] is not None for e in episodes),
            "random_phase_episodes": len(random_phase),
            "random_phase_reached_target": sum(e["first_satisfied_step"] is not None for e in random_phase),
            "episodes_with_a_fence_penalty": sum(bool(e["fence_penalty_steps"]) for e in episodes),
            "fence_penalty_steps": sum(e["fence_penalty_steps"] for e in episodes),
            "episodes_with_a_fence_robustly_broken": sum(bool(e["fence_broken_steps"]) for e in episodes),
            "first_fence_penalty_at_interaction": first_penalty,
            "max_socket_shift_mm": max(e["max_socket_shift_mm"] for e in episodes),
        },
        "checkpoint_weights": {name: weights(run / f"{name}.zip") for name in s["checkpoints"]},
    }


def stage4(record: dict) -> dict:
    out = {}
    for name, result in record["conditions"].items():
        s = result["summary"]
        out[name] = {k: s.get(k) for k in ("episodes", "complete_goal_met", "complete_goal_met_boolean", "positive_goal_met",
                                           "concealed", "unmet_literals", "stabilized", "extracted",
                                           "restored_after_first_extract", "complete_goal_met_and_stabilized",
                                           "complete_goal_met_not_stabilized", "max_rise_mm", "median_max_rise_mm",
                                           "pressing_robust_throughout_lift", "pressing_robustly_false_at_lowest",
                                           "forward_again_ok", "forward_rerolls", "diverging_steps", "plans", "plan_found")}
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


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    runs = sorted((p for p in (FOLDER / "stage3").iterdir() if (p / "summary.json").exists()),
                  key=lambda p: (p.name.split("_seed")[0], int(p.name.split("_seed")[1].split("_")[0])))
    results = {"stage3": [stage3(r) for r in runs], "stage4": {}}
    for path in sorted((FOLDER / "stage4").glob("*.json")):
        results["stage4"][path.stem] = stage4(json.loads(path.read_text()))

    # the pairing: identical weights until the first fence penalty of the run with fences
    by = {(r["reward"], r["seed"]): r for r in results["stage3"]}
    pairs = []
    for seed in sorted({r["seed"] for r in results["stage3"]}):
        a, b = by.get(("with_fences", seed)), by.get(("fence_free", seed))
        if a and b:
            names = sorted((n for n in a["checkpoint_weights"] if n.startswith("ckpt_")), key=lambda n: int(n[5:]))
            same = [n for n in names if a["checkpoint_weights"][n] == b["checkpoint_weights"].get(n)]
            pairs.append({"seed": seed, "checkpoints": len(names), "identical_checkpoints": len(same),
                          "last_identical": same[-1] if same else None,
                          "first_different": next((n for n in names if n not in same), None),
                          "first_fence_penalty_at_interaction": a["training"]["first_fence_penalty_at_interaction"],
                          "same_selected_checkpoint": a["checkpoint_weights"]["sac_hole_best"] == b["checkpoint_weights"]["sac_hole_best"]})
    results["pairs"] = pairs

    # pass marks (§4-5) and the spread over seeds
    passes = {}
    for r in results["stage3"]:
        key = f"{r['reward']}_seed{r['seed']}"
        record = results["stage4"].get(key, {})
        entry = {"stage3_validation_c_exec_at_least_0.9": r["passed"]}
        if r["reward"] == "with_fences" and record:
            full, relearned = record.get("full", {}), record.get("relearned", {})
            entry.update({
                "full_complete_goal_at_least_40": (full.get("complete_goal_met") or 0) >= 40,
                "full_stabilized_at_least_40": (full.get("stabilized") or 0) >= 40,
                "relearned_complete_goal_at_least_40": (relearned.get("complete_goal_met") or 0) >= 40,
                "relearned_effects_contain_the_target": record.get("learned_operator", {}).get("effects_contain_the_target"),
            })
        passes[key] = entry
    results["pass_marks"] = passes
    spreads = {}
    for reward in ("with_fences", "fence_free"):
        group = [r for r in results["stage3"] if r["reward"] == reward]
        records = [results["stage4"].get(f"{reward}_seed{r['seed']}", {}) for r in group]
        spreads[reward] = {
            "runs": len(group),
            "validation_c_exec": spread([r["validation_c_exec"] for r in group]),
            "selected_interactions": spread([r["selected_interactions"] for r in group]),
            "test_c_exec": spread([r["test"]["contract_rate_at_stop"] for r in group]),
            **{f"{c}_{m}": spread([rec.get(c, {}).get(m) for rec in records])
               for c in ("full", "positive_only", "relearned")
               for m in ("complete_goal_met", "stabilized", "positive_goal_met", "concealed")},
        }
    results["over_seeds"] = spreads
    OUT.write_text(json.dumps(results, indent=2))
    print(json.dumps({"pass_marks": passes, "pairs": pairs, "over_seeds": spreads}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
