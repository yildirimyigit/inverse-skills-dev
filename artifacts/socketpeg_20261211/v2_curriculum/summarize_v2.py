"""SocketPeg, second attempt: every measure of PROTOCOL_V2.md §5-6, from the recorded outputs.

Inputs, in this folder:
  T_training/<run>/summary.json      training: the validation history, the training windows, selections
  T_test/test_<run>.json             the budget rule's choice and the Stage 3 test on 4000-4049
  E_stage4/stage4_<run>.json         Stage 4: full (all); relearned and positive_only (main runs)
  E_stage4/stage4_scripted.json      the references on 4000-4049
  E_curves/curve_<run>.json          complete restoration on validation at 21 checkpoints

Writes results_v2.json (refuses to overwrite) and prints the tables. Nothing is rerun.
Run: python artifacts/socketpeg_20261211/v2_curriculum/summarize_v2.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOME = "in_region(socket,home)"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def per_checkpoint(history: list[dict], curve: dict | None) -> list[dict]:
    """Target achievement, contract, fences, socket shift and complete restoration, each separately."""
    restored = {c["interactions"]: c["summary"]["complete_goal_met"] / c["summary"]["episodes"]
                for c in (curve or {}).get("curve", [])}
    rows = []
    for h in history:
        reaching = [e for e in h["episodes"] if e["stop_step"] is not None]
        rows.append({
            "interactions": h["timesteps"],
            "target_reached": h["reached_rate"],
            "contract": h["contract_rate_at_stop"],
            "fence_not_held_at_stop": h["episodes_with_a_fence_not_held_at_stop"],
            "home_not_held_at_stop_among_reaching": (sum(HOME in e["fences_not_held_at_stop"] for e in reaching)
                                                     / len(reaching)) if reaching else None,
            "fence_broken_during_episodes": h["episodes_with_a_fence_broken_during"],
            "fence_broken_during_steps": sum(h["fence_broken_steps"].values()),
            "median_socket_shift_at_stop_mm": h["median_socket_shift_at_stop_mm"],
            "complete_restoration": restored.get(h["timesteps"]),
            "training": h["training_window"],
        })
    return rows


def displacement(rows: list[dict]) -> dict:
    """PROTOCOL_V2 §5: persistent if, from the first checkpoint with the target reached in >= 90% of
    validation scenes, the home fence is not held at the stop in >= 50% of the reaching episodes at
    every checkpoint."""
    start = next((i for i, r in enumerate(rows) if r["target_reached"] >= 0.9), None)
    if start is None:
        return {"first_target_at_90": None, "persistent": None}
    later = rows[start:]
    return {"first_target_at_90": rows[start]["interactions"],
            "persistent": all((r["home_not_held_at_stop_among_reaching"] or 0.0) >= 0.5 for r in later),
            "checkpoints_from_there": len(later),
            "checkpoints_with_home_not_held_in_half": sum((r["home_not_held_at_stop_among_reaching"] or 0.0) >= 0.5
                                                          for r in later)}


def stage4(record: dict | None) -> dict | None:
    if record is None:
        return None
    out = {}
    for name, condition in record["conditions"].items():
        s = condition["summary"]
        out[name] = {k: s.get(k) for k in ("episodes", "complete_goal_met", "complete_goal_met_boolean",
                                           "positive_goal_met", "concealed", "unmet_literals", "learned",
                                           "after_first_extraction", "plan_found", "plans")}
    if "learned_operator" in record:
        op = record["learned_operator"]
        out["learned_operator"] = {"effects_contain_the_target": op["effects_contain_the_target"],
                                   "pre": sorted(op["action"]["pre"]) + [f"not {a}" for a in sorted(op["action"]["pre_absent"])],
                                   "add": sorted(op["action"]["add"]), "delete": sorted(op["action"]["delete"])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results_v2.json")
    out = ap.parse_args().out
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    runs = {}
    for path in sorted((HERE / "T_training").glob("*/summary.json")):
        summary = json.loads(path.read_text())
        name = f"{summary['reward']}_seed{summary['seed']}"
        rows = per_checkpoint(summary["history"], load(HERE / "E_curves" / f"curve_{name}.json"))
        test = load(HERE / "T_test" / f"test_{name}.json")
        s4 = stage4(load(HERE / "E_stage4" / f"stage4_{name}.json"))
        stage3_pass = bool(test and test["selected"]["contract_rate_at_stop"] >= 0.9)
        full = (s4 or {}).get("full")
        stage4_pass = bool(full and full["complete_goal_met"] / full["episodes"] >= 0.8)
        runs[name] = {"reward": summary["reward"], "seed": summary["seed"], "checkpoints": rows,
                      "displacement": displacement(rows), "selections": summary["selections"],
                      "firsts": summary["firsts"],
                      "test": None if test is None else {
                          "budget": test["budget"], "selected": test["selected"],
                          "reproduces": test["reproduces_its_validation_record"],
                          **{k: test["test"][k] for k in ("reached_rate", "contract_rate_at_stop",
                                                          "episodes_with_a_fence_not_held_at_stop",
                                                          "episodes_with_a_fence_broken_at_stop",
                                                          "episodes_with_a_fence_broken_during", "fence_broken_steps",
                                                          "episodes_peg_left_socket", "max_socket_shift_mm",
                                                          "median_socket_shift_at_stop_mm", "handoffs_valid")}},
                      "stage4": s4, "passes_stage3": stage3_pass, "passes_stage4_full": stage4_pass}
    main_passing = sum(r["passes_stage3"] and r["passes_stage4_full"] for n, r in runs.items() if n.startswith("with_fences"))
    result = {"runs": runs, "references": stage4(load(HERE / "E_stage4" / "stage4_scripted.json")),
              "main_runs_passing_both": main_passing, "attempt_succeeds": main_passing >= 3}

    for name, r in runs.items():
        print(f"\n{name}: displacement {r['displacement']}")
        print("| interactions | target | contract | fence not held at stop | home not held (of reaching) | broken during (eps / steps) | socket shift at stop | restored |")
        print("|---|---|---|---|---|---|---|---|")
        for c in r["checkpoints"]:
            home = c["home_not_held_at_stop_among_reaching"]
            restored = c["complete_restoration"]
            print(f"| {c['interactions']} | {c['target_reached']:.2f} | {c['contract']:.2f} | {c['fence_not_held_at_stop']} | "
                  f"{'-' if home is None else f'{home:.2f}'} | {c['fence_broken_during_episodes']} / {c['fence_broken_during_steps']} | "
                  f"{c['median_socket_shift_at_stop_mm']:.1f} | {'-' if restored is None else f'{restored:.2f}'} |")
    print("\nfinal (4000-4049)")
    for name, r in runs.items():
        t, s4 = r["test"], r["stage4"] or {}
        full = s4.get("full") or {}
        print(f"  {name}: budget {t and t['budget']}, selected {t and t['selected']['checkpoint']}, test target "
              f"{t and t['reached_rate']}, C_exec {t and t['contract_rate_at_stop']}; full "
              f"{full.get('complete_goal_met')}/{full.get('episodes')}; passes Stage 3 {r['passes_stage3']}, Stage 4 {r['passes_stage4_full']}")
    print(f"\nmain runs passing both: {main_passing}/4 -> the attempt {'SUCCEEDS' if result['attempt_succeeds'] else 'FAILS'}")
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
