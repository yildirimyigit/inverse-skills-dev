"""Round 3 evaluation (PLAN.md §4): the complete inverse, Stage 4's "full" condition, for a hole's
policies, on validation or test scenes.

Stage 4's own functions run every episode: the forward skill with its re-roll (`stowed`), planning
from the measured state, and the unchanged executive (`execute_plan`). The chosen hole is planned
by the planner. The refused hole is planned by the planner's own uniform-cost search, given the
refused set, keeping the plan with the chosen plan's steps (feasibility report §1.1).

  --regression   Round 2's policy, chosen hole, test scenes: must reproduce Round 2's "full" rows
                 (artifacts/round2_20261112/R2_stage4/stow_stage4.json) row for row.
  --hole H --policies P [P ...] --scenes validation|test --out FILE

Run from the repository root with PYTHONNOUSERSITE=1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from stable_baselines3 import SAC

sys.path.insert(0, "scripts")
import stow_stage4_execute as s4  # noqa: E402  (Stage 4's functions, unchanged)

from inverse_skills.envs import stow_domain as sd  # noqa: E402
from inverse_skills.envs import stow_executive as ex  # noqa: E402
from inverse_skills.envs import stow_primitives as prim  # noqa: E402
from inverse_skills.operators import exact_hole_planner as xp  # noqa: E402
from inverse_skills.operators import hole_planner as hp  # noqa: E402
from inverse_skills.operators.literals import join, pos, satisfied  # noqa: E402

torch.set_num_threads(1)
OPERATOR = Path("artifacts/signed_literals_20261111/E1_stage1/stow_stage1_operator.json")
STAGE2 = Path("artifacts/signed_literals_20261111/E2_stage2/stow_stage2_plan.json")
ROUND2_POLICY = Path("artifacts/round2_20261112/R1_training/stow/1794476593/sac_hole_best")
ROUND2_STAGE4 = Path("artifacts/round2_20261112/R2_stage4/stow_stage4.json")
REFUSED = pos("in_region(cube_a,src_a)")
SCENES = {"validation": tuple(range(4000, 4020)), "test": tuple(range(5000, 5050))}


def plan_for(hole: str, domain, state, goal_pos, goal_neg):
    """The plan of this hole from a measured state."""
    chosen = hp.plan(domain, state, goal_pos, goal_neg, max_delegated=2)
    if hole == "chosen" or not chosen:
        return chosen
    goal = join(goal_pos, goal_neg)
    i = chosen.hole_indices[0]
    holes = xp._HoleSets(domain, state, goal, 2).holes([REFUSED])
    _cost, tied, _ = xp._cheapest_plans(domain, state, lambda s: satisfied(goal, s), holes)
    same = [p for p in tied if [a.name for a in p[:i]] == list(chosen.actions[:i])
            and [a.name for a in p[i + 1:]] == list(chosen.actions[i + 1:])]
    if len(same) != 1:
        raise RuntimeError(f"expected one refused plan with the chosen steps, found {len(same)}")
    return same[0]


def episodes(hole: str, policy_path: Path, seeds) -> list[dict]:
    """Stage 4's "full" loop (stow_stage4_execute.main), for one policy."""
    model = SAC.load(policy_path, device="cuda")
    goal = sd.goal_from_operator(OPERATOR)
    forward = s4.forward_effects(OPERATOR)
    start = frozenset(json.loads(STAGE2.read_text())["seeds"][0]["state"])
    domain = sd.domain()
    target = pos("clear_of_walls(cube_a)") if hole == "chosen" else REFUSED
    at_start = plan_for(hole, domain, start, *goal)
    at_start = [s.name for s in (at_start.steps if hasattr(at_start, "steps") else at_start)]
    env = prim.make_env()
    rows = []
    for seed in seeds:
        obs, regions, rerolls = s4.stowed(env, seed, start, forward)
        row = {"seed": seed, "forward_rerolls": rerolls}
        state = s4.measured(obs, regions)
        try:
            planned = plan_for(hole, domain, state, *goal)
        except hp.InconsistentState as error:
            planned, row["plan_refused"] = None, str(error)
        steps = list(planned.steps if hasattr(planned, "steps") else planned) if planned else []
        row.update(measured_state=sorted(state), plan=[s.name for s in steps],
                   plan_as_planned_at_the_start=[s.name for s in steps] == at_start)
        obs, report = ex.execute_plan(env, obs, steps, regions=regions, goal=goal, domain=domain,
                                      learned={target: model})
        rows.append({**row, **report.to_dict()})
    env.close()
    return rows


def first_failure(row: dict) -> dict:
    """PLAN §4.3: the first failing step and why, or the goal literals unmet at the end."""
    if row["goal_met"]:
        return {"kind": "none"}
    for step in row["steps"]:
        if step["action"].startswith("HOLE") and (not step["ok"] or step.get("fences_broken")):
            return {"kind": "hole", "step": step["action"], "detail": step["detail"],
                    "fences_broken": step.get("fences_broken", [])}
        if not step["ok"]:
            return {"kind": "library", "step": step["action"], "detail": step["detail"]}
    return {"kind": "goal", "unmet": row["goal_unmet"]}


def regression() -> dict:
    saved = json.loads(ROUND2_STAGE4.read_text())["results"]["full"]
    seeds = [row["seed"] for row in saved]
    new = episodes("chosen", ROUND2_POLICY, seeds)
    same = [a == b for a, b in zip(saved, new)]
    differing = [{"seed": a["seed"], "keys": sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}
                 for a, b, s in zip(saved, new, same) if not s]
    return {"rows": len(saved), "identical": sum(same), "differing": differing, "passed": all(same)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regression", action="store_true")
    ap.add_argument("--hole", choices=("chosen", "refused"))
    ap.add_argument("--policies", nargs="*", type=Path, default=[])
    ap.add_argument("--scenes", choices=tuple(SCENES))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    started = time.time()
    if args.regression:
        result = regression()
        print(f"regression: {result['identical']}/{result['rows']} rows identical -> "
              f"{'PASS' if result['passed'] else 'FAIL'}", flush=True)
        for d in result["differing"][:5]:
            print("  differs:", d)
    else:
        result = {"hole": args.hole, "scenes": args.scenes, "policies": {}}
        for path in args.policies:
            rows = episodes(args.hole, path, SCENES[args.scenes])
            failures = [first_failure(r) for r in rows]
            result["policies"][str(path)] = {
                "goal_met": sum(r["goal_met"] for r in rows),
                "goal_met_boolean": sum(r["goal_met_boolean"] for r in rows),
                "episodes": len(rows), "failures": failures, "rows": rows}
            print(f"{path}: complete goal {result['policies'][str(path)]['goal_met']}/{len(rows)}", flush=True)
    result["minutes"] = round((time.time() - started) / 60, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
