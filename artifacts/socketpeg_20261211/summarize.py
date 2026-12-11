"""SocketPeg: every measure of PROTOCOL.md §3, per run, from the recorded outputs. Nothing is rerun.

Inputs, in this folder:
  T_training/<run>/summary.json     Stage 3: selection, validation history, the test (1000-1049)
  E_stage4/stage4_<run>.json        Stage 4 per run: full; relearned and positive_only for the main runs
  E_stage4/stage4_scripted.json     the references: scripted, scripted_positive_only, library_only
  E_curves/curve_<run>.json         complete restoration on validation at every checkpoint (main runs)

Writes results.json (refuses to overwrite) and prints the tables.
Run: python artifacts/socketpeg_20261211/summarize.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONDITIONS = ("with_fences", "target_only")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def runs() -> dict[str, dict]:
    """Each training run by name, <reward>_seed<k>, with its folder."""
    found = {}
    for path in sorted((HERE / "T_training").glob("*/summary.json")):
        summary = load(path)
        name = f"{summary['reward']}_seed{summary['seed']}"
        if name in found:
            raise SystemExit(f"two runs named {name}")
        found[name] = {"dir": path.parent, "summary": summary}
    return found


def fence_steps(stats: dict) -> int:
    return sum(stats["fence_broken_steps"].values())


def stage3(summary: dict) -> dict:
    test = summary["test"]
    episodes = test["episodes"]
    history = summary["history"]
    return {
        "selected_at": summary["selected"]["timesteps"],
        "validation_c_exec": summary["selected"]["contract_rate_at_stop"],
        "first_validation_at_90": summary["first_validation_at_90"],
        "passed": summary["passed"],
        "reproduces": summary["best_reproduces_its_record"],
        "test_c_exec": test["contract_rate_at_stop"],
        "test_target_reached": test["reached_rate"],
        "test_mean_steps": test["mean_steps"],
        "test_fence_broken_at_stop": test["episodes_with_a_fence_broken_at_stop"],
        "test_fence_broken_during": test["episodes_with_a_fence_broken_during"],
        "test_fence_broken_steps": test["fence_broken_steps"],
        "test_fence_not_held_steps": test["fence_not_held_steps"],
        "test_peg_left_socket": test["episodes_peg_left_socket"],
        "test_max_socket_shift_mm": test["max_socket_shift_mm"],
        "test_median_peak_pinch_n": float(np.median([e["peak_pinch_n"] for e in episodes])),
        "test_handoffs_valid": test["handoffs_valid"],
        "test_episodes": len(episodes),
        "validation_history": [{"interactions": h["timesteps"], "c_exec": h["contract_rate_at_stop"],
                                "fence_broken_during": h["episodes_with_a_fence_broken_during"],
                                "fence_broken_steps": fence_steps(h)} for h in history],
    }


def stage4(record: dict) -> dict:
    out = {}
    for name, condition in record["conditions"].items():
        s = condition["summary"]
        out[name] = {k: s[k] for k in ("episodes", "complete_goal_met", "complete_goal_met_boolean", "positive_goal_met",
                                       "concealed", "unmet_literals", "forward_rerolls", "diverging_steps", "plans")}
        for key in ("learned", "after_first_extraction", "plan_found"):
            if key in s:
                out[name][key] = s[key]
        unsecured_failures = [r["seed"] for r in condition["rows"] if r["after_first_extraction"]
                              and not r["after_first_extraction"]["succeeded"]]
        if unsecured_failures:
            out[name]["extraction_failed_after_accepted_securing"] = unsecured_failures
    if "learned_operator" in record:
        op = record["learned_operator"]
        action = op["action"]
        out["learned_operator"] = {
            "effects_contain_the_target": op["effects_contain_the_target"],
            "pre": sorted(action["pre"]) + [f"not {a}" for a in sorted(action["pre_absent"])],
            "add": sorted(action["add"]), "delete": sorted(action["delete"]),
            "handoff_summary": op["handoff_summary"],
        }
    return out


def curve(record: dict) -> dict:
    points = [{"interactions": c["interactions"],
               "complete_goal": c["summary"]["complete_goal_met"] / c["summary"]["episodes"]} for c in record["curve"]]
    first = next((p["interactions"] for p in points if p["complete_goal"] >= 0.9), None)
    return {"points": points, "first_at_90": first}


def spread(values) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values)), "n": len(values)}


def main() -> None:
    out = HERE / "results.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    result = {"runs": {}, "references": None}
    for name, run in runs().items():
        entry = {"stage3": stage3(run["summary"])}
        path = HERE / "E_stage4" / f"stage4_{name}.json"
        if path.exists():
            entry["stage4"] = stage4(load(path))
        path = HERE / "E_curves" / f"curve_{name}.json"
        if path.exists():
            entry["curve"] = curve(load(path))
        result["runs"][name] = entry
    path = HERE / "E_stage4" / "stage4_scripted.json"
    if path.exists():
        result["references"] = stage4(load(path))

    by_condition = {}
    for condition in CONDITIONS:
        rows = [r for n, r in result["runs"].items() if n.startswith(condition)]
        full = [r["stage4"]["full"] for r in rows if "stage4" in r]
        by_condition[condition] = {
            "runs": len(rows),
            "test_c_exec": spread([r["stage3"]["test_c_exec"] for r in rows]),
            "first_validation_at_90": spread([r["stage3"]["first_validation_at_90"] for r in rows]),
            "test_fence_broken_during": spread([r["stage3"]["test_fence_broken_during"] for r in rows]),
            "full_complete_goal": spread([f["complete_goal_met"] / f["episodes"] for f in full]),
            "full_fence_broken_during": spread([f["learned"]["episodes_with_a_fence_broken_during"] for f in full]),
        }
    result["by_condition"] = by_condition

    print("Stage 3 (test 1000-1049; one execution, judged at the stop)")
    print("| run | selected at | val C_exec | first val >= 90% | test C_exec | fence broken at stop | during (episodes) |"
          " broken steps | peg left socket | largest shift (mm) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, r in result["runs"].items():
        s = r["stage3"]
        print(f"| {name} | {s['selected_at']} | {s['validation_c_exec']:.2f} | {s['first_validation_at_90']} | "
              f"{s['test_c_exec']:.2f} | {s['test_fence_broken_at_stop']} | {s['test_fence_broken_during']} | "
              f"{sum(s['test_fence_broken_steps'].values())} | {s['test_peg_left_socket']} | {s['test_max_socket_shift_mm']:.1f} |")
    print("\nStage 4 (test 1000-1049)")
    print("| run | condition | complete goal (Boolean) | G+ | concealed | fence broken at end / during | attempts uncertain |"
          " extraction ok after accepted securing |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in list(result["runs"].items()) + [("references", {"stage4": result["references"] or {}})]:
        for condition, s in r.get("stage4", {}).items():
            if condition == "learned_operator":
                continue
            learned = s.get("learned", {})
            extraction = s.get("after_first_extraction")
            extraction_text = f"{extraction['succeeded']}/{extraction['extractions']}" if extraction else "-"
            fences_text = (f"{learned.get('episodes_with_a_fence_broken_at_end', '-')} / "
                           f"{learned.get('episodes_with_a_fence_broken_during', '-')}")
            print(f"| {name} | {condition} | {s['complete_goal_met']}/{s['episodes']} ({s['complete_goal_met_boolean']}) | "
                  f"{s['positive_goal_met']} | {s['concealed']} | {fences_text} | "
                  f"{learned.get('attempts_ending_uncertain', '-')} | {extraction_text} |")
    print("\nby condition:", json.dumps(by_condition, indent=1))
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
