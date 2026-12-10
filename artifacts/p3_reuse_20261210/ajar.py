"""P3: the ajar drawer. Is the learned operator's refusal conservative, or justified? (PLAN_S2.md §A)

The drawer starts ajar (20-60 mm: neither robustly open nor robustly closed) and the hand at home,
where every forward ends. Per scene:
  symbolic   plan from the measured state with the library plus each policy's extracted operator
             (S1's learned_operators.json, unchanged): with no holes, and with holes allowed
  anyway     each policy run anyway: approach_handle, the policy until handle_grasped robustly holds
             (at most 40 steps), pull_open if it does; the complete goal, judged robustly
  scripted   approach_handle, Stage 0's scripted grasp, pull_open; the complete goal

Run from the repository root:  PYTHONNOUSERSITE=1 python artifacts/p3_reuse_20261210/ajar.py
Writes ajar.json, never overwriting it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import s1  # noqa: E402  (S1's tested helpers: the environment, the policies, the goal)

from inverse_skills.envs import drawer_domain as dd  # noqa: E402
from inverse_skills.envs import drawer_executive as ex  # noqa: E402
from inverse_skills.envs import drawer_predicates as dp  # noqa: E402
from inverse_skills.envs import drawer_primitives as prim  # noqa: E402
from inverse_skills.envs.motion import step_in_place  # noqa: E402
from inverse_skills.operators import hole_planner as hp  # noqa: E402
from inverse_skills.operators.literals import Literal, join, robustly_unmet  # noqa: E402

OUT = s1.HERE / "ajar.json"
OPENINGS = (0.02, 0.03, 0.04, 0.05, 0.06)
SEEDS = tuple(range(8400, 8420))
GRASPED = Literal(s1.GRASPED, True)


def start(env, seed: int, opening: float):
    obs, _ = env.reset(seed=seed, options={"reconfigure": True, "opening": opening})
    obs = step_in_place(env, obs, 2, gripper_cmd=1.0)
    return prim.go_home(env, obs)


def finish(env, obs, grasp, goal) -> dict:
    """After the grasp: pull_open if the grasp holds, then judge the complete goal."""
    grasped = GRASPED.robustly_holds(s1.scores(obs)[s1.GRASPED])
    if grasped:
        obs = prim.pull_open(env, obs)
    final = s1.scores(obs)
    unmet = [str(l) for l in robustly_unmet(join(*goal), final)]
    return {"grasp": bool(grasped), "final_opening_mm": round(prim.opening(obs) * 1000, 1),
            "goal_met": not unmet, "goal_unmet": unmet}


def anyway(env, seed, opening, policy, goal) -> dict:
    obs = prim.approach_handle(env, start(env, seed, opening))
    handoff = s1.at_handoff(obs)
    obs = ex.run_learned(env, obs, policy, dp.registry().get(s1.GRASPED))
    return {"handoff_state": handoff["state"], **finish(env, obs, None, goal)}


def scripted(env, seed, opening, goal) -> dict:
    obs = prim.approach_handle(env, start(env, seed, opening))
    obs = prim.test_grasp(env, obs)
    return finish(env, obs, None, goal)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    forward, goal, spec = s1.inputs()
    policies = s1.load_policies()
    operators = {k: s1.learned_action_of(k) for k in policies}
    env = s1.make_env()
    record = {"openings_mm": [round(o * 1000) for o in OPENINGS], "seeds": list(SEEDS), "rows": []}
    for opening in OPENINGS:
        counts = {k: {"refused": 0, "conservative": 0, "policy_infeasible": 0, "physically_infeasible": 0}
                  for k in policies}
        for seed in SEEDS:
            obs = start(env, seed, opening)
            measured = s1.scores(obs)
            state = hp.symbolic_state(measured)
            reference = scripted(env, seed, opening, goal)
            row = {"opening_mm": round(opening * 1000), "seed": seed, "measured_state": sorted(state),
                   "start_scores": {k: round(v, 4) for k, v in measured.items()}, "scripted": reference,
                   "policies": {}}
            for k, policy in sorted(policies.items()):
                domain = dd.domain(extra_actions=[operators[k]])
                no_holes = hp.plan(domain, state, *goal, max_delegated=0)
                holes = hp.plan(domain, state, *goal)
                unmet_pre = [str(l) for l in sorted(operators[k].precondition_literals)
                             if (l.atom in state) != l.positive]
                run = anyway(env, seed, opening, policy, goal)
                refused = not no_holes
                if refused:
                    counts[k]["refused"] += 1
                    if run["goal_met"]:
                        verdict = "conservative"
                    elif reference["goal_met"]:
                        verdict = "policy_infeasible"
                    else:
                        verdict = "physically_infeasible"
                    counts[k][verdict] += 1
                else:
                    verdict = "not refused"
                row["policies"][str(k)] = {
                    "plan_no_holes": list(no_holes.actions) if no_holes else None,
                    "plan_holes_allowed": list(holes.actions) if holes else None,
                    "precondition_literals_unmet": unmet_pre, "run_anyway": run, "refusal": verdict}
            record["rows"].append(row)
        scripted_ok = sum(r["scripted"]["goal_met"] for r in record["rows"] if r["opening_mm"] == round(opening * 1000))
        print(f"{opening * 1000:.0f} mm: scripted {scripted_ok}/{len(SEEDS)}; " +
              "; ".join(f"SAC {k}: refused {c['refused']}, conservative {c['conservative']}, "
                        f"policy-infeasible {c['policy_infeasible']}, physically {c['physically_infeasible']}"
                        for k, c in counts.items()), flush=True)
    env.close()
    OUT.write_text(json.dumps(record, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
