"""SocketPress reaching handoff: feasibility of the tightened in_region(socket,home)
(artifacts/press_home_20261218/PROTOCOL.md §5). Everything runs with press_reach_home.bound(), the
reaching revision with only that predicate's two constants changed. The scripts it reuses run unchanged.

  h1  soundness: the calibration's trial (scripts/press_home_calibrate.py) with drags drawn at random,
      scenes 9500-9549, 4 per scene
  h2  the scripted reference: press_reach_stage4.py's scripted mode, scenes 9550-9599
  h3  Stages 1 and 2 again (press_reach_stage12.py's functions): demonstrations 9600-9619, planning
      9620-9629; the symbols compared with the reaching revision's
  h4  the existing learned presses: press_reach_stage4.py's policy mode, "full" only, the four main runs'
      selected checkpoints, scenes 9650-9674

"Restored" (§5): the complete goal, with the tightened predicate, robustly met; the socket rises at
most 1 mm in the first lift; the forward skill works again.
Outputs go to artifacts/press_home_20261218/feasibility/ and are never overwritten.
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_home_feasibility.py h1 (or h2, h3, h4 [--run <dir>])
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import press_home_calibrate as cal
import press_reach_stage12 as st12
import press_reach_stage4 as r4
import press_stage4_execute as s4
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs import press_reach_home as prh
from inverse_skills.envs.press_hole_env import load_spec, make_scene
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import spec_fences, spec_target

OUT = Path("artifacts/press_home_20261218/feasibility")
HOME = pdm.SOCKET_HOME
H1_SEEDS, H1_PER_SCENE, H1_RNG = tuple(range(9500, 9550)), 4, 20261220
H2_SEEDS = tuple(range(9550, 9600))
H3_DEMONSTRATIONS, H3_PLANNING = tuple(range(9600, 9620)), tuple(range(9620, 9630))
H4_SEEDS = tuple(range(9650, 9675))


def fresh(path: Path) -> Path:
    if path.exists():
        raise SystemExit(f"{path} exists; results are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def restored(row: dict) -> bool:
    """A Stage 4 row, or an h1 row: the complete goal robustly met, stabilized, the forward skill again."""
    again = row.get("forward_again")
    stabilized = bool(row["first_extraction"] and row["first_extraction"]["stabilized"])
    return row["complete_goal"]["met"] and stabilized and bool(again and again["ok"])


def h1() -> None:
    out = fresh(OUT / "h1.json")
    stage12 = r4.STAGE12
    spec = load_spec(stage12 / "hole_spec.json")
    target, fences = spec_target(spec), spec_fences(spec)
    goal = s4.goal_from_operator(stage12 / "stage1_operator.json")
    forward = s4.forward_effects(stage12 / "stage1_operator.json")
    start = next(iter({frozenset(r["state"]) for r in json.loads((stage12 / "stage2_plan.json").read_text())["seeds"]}))
    domain = pdm.domain()
    planned = hp.plan(domain, start, *goal)
    if list(planned.actions) != spec["plan"]:
        raise SystemExit("the plan differs from the trained one")
    suffix = [s for s in planned.steps if s.name in (r4.EXTRACT, "withdraw(left)")]
    rng = np.random.default_rng(H1_RNG)
    draws = [(seed, int(rng.choice(cal.DIRECTIONS_DEG)), int(rng.integers(0, 19)))
             for seed in H1_SEEDS for _ in range(H1_PER_SCENE)]
    env = make_scene()
    started, rows = time.time(), []
    with prh.bound():
        for seed, theta, d in draws:
            row = cal.trial(env, seed, theta, d, start, forward, goal, domain, suffix, target, fences)
            s = row["before_extract"]["scores"]
            row["contract"] = row["valid_press_state"] and s[HOME] >= 0.8
            row["restored"] = restored(row)
            rows.append(row)
            print(f"seed {seed} theta {theta:3d} drag {d:2d} mm: shift {row['before_extract']['shift_linf_mm']:5.1f} mm "
                  f"home {s[HOME]:.2f} contract {row['contract']!s:5} restored {row['restored']}", flush=True)
    env.close()
    held = [r for r in rows if r["contract"]]
    failed = [r for r in rows if r["valid_press_state"] and not r["restored"]]
    summary = {"trials": len(rows), "contract_held": len(held), "restored_where_held": sum(r["restored"] for r in held),
               "valid_but_not_restored": len(failed),
               "of_those_rejected_by_the_contract": sum(not r["contract"] for r in failed)}
    summary["gate"] = len(held) >= 50 and summary["restored_where_held"] >= 0.98 * len(held)
    out.write_text(json.dumps({"draws": draws, "rng": H1_RNG, "home": prh.constants(), "summary": summary,
                               "minutes": round((time.time() - started) / 60, 1), "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1), f"\nwrote {out}")


def stage4(args: list[str]) -> None:
    """press_reach_stage4.main with these arguments, with the tightened predicate bound."""
    saved = sys.argv
    sys.argv = ["press_reach_stage4.py", *args]
    try:
        with prh.bound():
            r4.main()
    finally:
        sys.argv = saved


def h2() -> None:
    out = fresh(OUT / "h2.json")
    stage4(["scripted", "--out", str(out), "--seeds", ",".join(map(str, H2_SEEDS))])
    rows = json.loads(out.read_text())["conditions"]["scripted"]["rows"]
    print(f"H2: valid handoff {sum(handoff_valid(r, r4.PRESS) for r in rows)}/50, restored {sum(restored(r) for r in rows)}/50")


def handoff_valid(row: dict, action: str) -> bool:
    """The executive reached the press (or the hole) and its preconditions held there."""
    return any(step["action"].startswith(action.split("(")[0]) and "precondition" not in step["detail"]
               for step in row["steps"])


def h3() -> None:
    folder = OUT / "h3"
    paths = [fresh(folder / name) for name in ("stage1_operator.json", "stage2_plan.json", "hole_spec.json")]
    st12.DEMONSTRATIONS, st12.PLANNING, st12.OPERATOR = H3_DEMONSTRATIONS, H3_PLANNING, paths[0]
    env = make_scene()
    with prh.bound():
        one = st12.stage1(env)
        paths[0].write_text(json.dumps(one, indent=2, default=str))
        two, spec = st12.stage2(env)
    env.close()
    paths[1].write_text(json.dumps(two, indent=2))
    paths[2].write_text(json.dumps(spec, indent=2))
    old = json.loads((r4.STAGE12 / "hole_spec.json").read_text())
    keys = ("plan", "target", "achieve", "start", "start_absent", "preserve", "preserve_absent", "fences",
            "handoff_state", "handoff_conditions", "prefix", "suffix")
    same = {k: spec.get(k) == old.get(k) for k in keys}
    old_op = json.loads((r4.STAGE12 / "stage1_operator.json").read_text())["signed"]
    same["operator"] = one["signed"] == old_op
    print(json.dumps({"stage1_passed": one["passed"], "stage2_passed": two["passed"], "same_symbols": same}, indent=1))
    print("H3:", "PASS" if one["passed"] and two["passed"] and all(same.values()) else "FAIL")


def h4(run: Path) -> None:
    out = fresh(OUT / f"h4_{run.name.split('_17')[0]}.json")
    stage4(["policy", str(run), "--conditions", "full", "--out", str(out), "--seeds", ",".join(map(str, H4_SEEDS))])
    rows = json.loads(out.read_text())["conditions"]["full"]["rows"]
    held = [r for r in rows if r["learned_execution"]["target_at_end"] and not r["learned_execution"]["fences_not_held_at_end"]]
    print(f"H4 {run.name}: contract held at the press's end {len(held)}/25, restored where held "
          f"{sum(restored(r) for r in held)}/{len(held)}, restored in all {sum(restored(r) for r in rows)}/25")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("h1", "h2", "h3", "h4"))
    ap.add_argument("--run", type=Path, help="h4: a main run's folder")
    args = ap.parse_args()
    if args.part == "h4":
        if args.run is None:
            raise SystemExit("h4 needs --run")
        h4(args.run)
    else:
        {"h1": h1, "h2": h2, "h3": h3}[args.part]()


if __name__ == "__main__":
    main()
