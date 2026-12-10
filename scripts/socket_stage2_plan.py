"""Stage 2 for SocketPeg-v1: plan the inverse from the scene the forward skill leaves, and write
the hole's learning problem.

Runs the forward skill, reads the predicate scores off the scene as a Boolean state, and plans
against the signed restoration goal extracted in Stage 1 with the frozen exact planner. Every seed's
plan is replayed with the transition model. Passes when every seed gets the same plan and it
replays to the goal.

Also records, for the comparison of capabilities, every subset-minimal hole set, whether the upstream
preference admits it, and the learning problem the planner's own `hole_spec` derives for each,
from the planner's own uniform-cost search given that set.

Writes artifacts/socket/stage2_plan.json and artifacts/socket/hole_spec.json (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python scripts/socket_stage2_plan.py
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import gymnasium as gym

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_domain as sdm
from inverse_skills.envs import socket_executive as ex
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.operators import exact_hole_planner as xp
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import join, satisfied


def alternatives(domain, start, goal_pos, goal_neg) -> list[dict]:
    goal = join(goal_pos, goal_neg)
    sets = xp._HoleSets(domain, start, goal, 2)
    rows = []
    for size in (1, 2):
        for combo in itertools.combinations(sorted(sets.candidates), size):
            hole_set = frozenset(combo)
            if not sets.minimal(hole_set):
                continue
            cost, plans, expanded = xp._cheapest_plans(domain, start, lambda s: satisfied(goal, s), sets.holes(hole_set))
            steps = plans[0]
            indices = tuple(i for i, a in enumerate(steps) if a.hole_for)
            result = xp.ExactPlanResult(actions=tuple(a.name for a in steps), steps=steps,
                                        delegated=tuple(sorted(hole_set)), collateral=cost[0], hole_literals=0,
                                        hole_indices=indices, expanded=expanded)
            specs = [hp.hole_spec(domain, start, result, goal_pos, goal_neg, index=k) for k in range(len(indices))]
            rows.append({"holes": [str(l) for l in sorted(hole_set)], "admissible": sets.admissible(hole_set),
                         "planning_cost": [len(hole_set), *cost], "plan": list(result.actions),
                         "equally_cheap_plans": len(plans),
                         "specs": [{k: s[k] for k in ("target", "start", "start_absent", "preserve", "preserve_absent",
                                                       "handoff_conditions")} for s in specs]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[300, 301, 302, 303, 304])
    ap.add_argument("--operator", type=Path, default=Path("artifacts/socket/stage1_operator.json"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/socket/stage2_plan.json"))
    ap.add_argument("--spec-out", type=Path, default=Path("artifacts/socket/hole_spec.json"))
    args = ap.parse_args()
    for path in (args.out, args.spec_out):
        if path.exists():
            raise SystemExit(f"{path} exists; results are never overwritten")
    goal_pos, goal_neg = sdm.goal_from_operator(args.operator)
    domain = sdm.domain()
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    rows, states = [], []
    for seed in args.seeds:
        obs = prim.forward_insert(env, prim.reset(env, seed))
        state = hp.symbolic_state(ex.scores(obs))
        states.append(state)
        result = hp.plan(domain, state, goal_pos, goal_neg)
        problems = hp.replay_problems(domain, state, result.steps, goal_pos, goal_neg) if result else ["no plan"]
        rows.append({"seed": seed, "state": sorted(state), "plan": list(result.actions) if result else None,
                     "replay_problems": problems})
        print(f"seed {seed}: {sorted(state)}\n   {' -> '.join(result.actions) if result else 'NO PLAN'}", flush=True)
    env.close()
    start = states[0]
    result = hp.plan(domain, start, goal_pos, goal_neg)
    spec = hp.hole_spec(domain, start, result, goal_pos, goal_neg)
    library_only = hp.plan(domain, start, goal_pos, goal_neg, max_delegated=0)
    with_scripted = hp.plan(sdm.domain(extra_actions=[sdm.scripted_secure()]), start, goal_pos, goal_neg, max_delegated=0)
    alts = alternatives(domain, start, goal_pos, goal_neg)
    plans = {tuple(r["plan"]) for r in rows if r["plan"]}
    passed = len(plans) == 1 and all(not r["replay_problems"] for r in rows)
    print("\nhole:", spec["hole"], "| start", spec["start"], "| fences", spec["preserve"], spec["preserve_absent"])
    print("library only:", "no plan" if not library_only else " -> ".join(library_only.actions))
    print("with the scripted securing grasp:", " -> ".join(with_scripted.actions) if with_scripted else "no plan")
    for a in alts:
        print(f"  {a['holes']} cost {a['planning_cost']} {'ADMISSIBLE' if a['admissible'] else 'refused'}: {' -> '.join(a['plan'])}")
    print("STAGE 2:", "PASS" if passed else "FAIL")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"goal_positive": sorted(goal_pos), "goal_negative": sorted(goal_neg),
                                    "seeds": rows, "passed": passed, "plan": list(result.actions),
                                    "library_only": list(library_only.actions) if library_only else None,
                                    "with_scripted_secure": list(with_scripted.actions) if with_scripted else None,
                                    "alternatives": alts}, indent=2))
    args.spec_out.write_text(json.dumps(spec, indent=2))
    print(f"wrote {args.out} and {args.spec_out}")


if __name__ == "__main__":
    main()
