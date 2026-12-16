"""SocketPress Stage 2: plan the inverse from the extracted restoration goal
(artifacts/press_stage12_20261216/PROTOCOL.md, Stage 2).

Reads G = Pre from Stage 1's extracted operator (its inverse_target_terms, as SocketPeg's
goal_from_operator). On each scene: the forward skill, the measured Boolean state, the frozen planner,
and a replay of the plan with the transition model. Then, from the first scene's state: the hole's
learning problem (hole_spec), every subset-minimal hole set and whether the upstream preference
admits it, the library alone, the library with Stage 0's scripted press, and the positive-only goal.

The gates compare the plan and the spec with the intended ones: those derived from Stage 0b's
hand-written goal (audit §2.4-2.5), which this stage replaces.

Writes artifacts/press_stage12_20261216/stage2_plan.json and hole_spec.json (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python scripts/press_stage2_plan.py
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import gymnasium as gym

import inverse_skills.envs  # noqa: F401  (registers SocketPress-v1)
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.operators import exact_hole_planner as xp
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import join, satisfied

FOLDER = Path("artifacts/press_stage12_20261216")
OPERATOR = FOLDER / "stage1_operator.json"
OUT, SPEC_OUT = FOLDER / "stage2_plan.json", FOLDER / "hole_spec.json"
SEEDS = tuple(range(6800, 6810))
INTENDED_PLAN = ["grasp(peg,right)", "approach(socket,left)", f"HOLE[{pdm.PRESSING}]", "extract(peg,right)", "withdraw(left)"]
INTENDED = {"target": {"atom": pdm.PRESSING, "polarity": "positive"},
            "preserve": sorted([pdm.GRASPED, pdm.PEG_IN, pdm.SOCKET_HOME, pdm.LEFT_NEAR]), "preserve_absent": [],
            "handoff_conditions": {"hold": sorted([pdm.GRASPED, pdm.PEG_IN, pdm.SOCKET_HOME, pdm.LEFT_NEAR]),
                                   "absent": [pdm.PRESSING]}}
HAND_WRITTEN = ([pdm.GRASPED, pdm.ABOVE, pdm.SOCKET_HOME], [pdm.PEG_IN, pdm.PRESSING, pdm.LEFT_NEAR])   # Stage 0b's


def goal_from_operator(path: Path) -> tuple[list[str], list[str]]:
    """The positive and negative goal literals of an extracted operator's inverse target."""
    terms = json.loads(path.read_text())["operator"]["inverse_target_terms"]
    return (sorted(t["key"] for t in terms if t["polarity"] == "positive"),
            sorted(t["key"] for t in terms if t["polarity"] == "negative"))


def alternatives(domain, start, goal_pos, goal_neg) -> list[dict]:
    """Every subset-minimal hole set within the budget, as socket_stage2_plan.py records them."""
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
                         "upstream_of_each": {str(l): sorted(map(str, sets.upstream[l])) for l in hole_set},
                         "specs": [{k: s[k] for k in ("target", "start", "start_absent", "preserve", "preserve_absent",
                                                       "handoff_conditions")} for s in specs]})
    return sorted(rows, key=lambda r: r["planning_cost"])


def names(result) -> list[str] | None:
    return list(result.actions) if result else None


def main() -> None:
    for path in (OUT, SPEC_OUT):
        if path.exists():
            raise SystemExit(f"{path} exists; results are never overwritten")
    if not json.loads(OPERATOR.read_text())["passed"]:
        raise SystemExit("Stage 1 did not pass")
    goal_pos, goal_neg = goal_from_operator(OPERATOR)
    domain = pdm.domain()
    env = gym.make("SocketPress-v1", obs_mode="state_dict", control_mode=prim.CONTROL_MODE, sim_backend="cpu")
    rows, states = [], []
    for seed in SEEDS:
        obs = prim.forward(env, prim.reset(env, seed))
        state = hp.symbolic_state(pex.scores(obs))
        states.append(state)
        result = hp.plan(domain, state, goal_pos, goal_neg)
        problems = hp.replay_problems(domain, state, result.steps, goal_pos, goal_neg) if result else ["no plan"]
        rows.append({"seed": seed, "state": sorted(state), "plan": names(result), "replay_problems": problems})
        print(f"seed {seed}: {sorted(state)}\n   {' -> '.join(result.actions) if result else 'NO PLAN'}", flush=True)
    env.close()

    start = states[0]
    result = hp.plan(domain, start, goal_pos, goal_neg)
    spec = hp.hole_spec(domain, start, result, goal_pos, goal_neg)
    hand = hp.plan(domain, start, *HAND_WRITTEN)
    hand_spec = hp.hole_spec(domain, start, hand, *HAND_WRITTEN)
    library_only = hp.plan(domain, start, goal_pos, goal_neg, max_delegated=0)
    with_press = hp.plan(pdm.domain(extra_actions=[pdm.scripted_press()]), start, goal_pos, goal_neg, max_delegated=0)
    positive_only = hp.plan(domain, start, goal_pos, [])
    alts = alternatives(domain, start, goal_pos, goal_neg)

    derived = {k: spec[k] for k in INTENDED}
    gates = {"same_plan_on_every_scene_and_it_replays": len({tuple(r["plan"] or ()) for r in rows}) == 1
             and all(not r["replay_problems"] for r in rows),
             "plan_is_the_intended_plan": list(result.actions) == INTENDED_PLAN,
             "target_fences_handoff_are_the_intended_ones": derived == INTENDED,
             "spec_equals_the_hand_written_goal's_spec": spec == hand_spec,
             "library_alone_has_no_plan": not library_only}
    above = next((a for a in alts if a["holes"] == [pdm.ABOVE]), None)
    out = {"goal_positive": goal_pos, "goal_negative": goal_neg,
           "goal_equals_the_hand_written_goal": (goal_pos, goal_neg) == tuple(sorted(g) for g in HAND_WRITTEN),
           "seeds": rows, "plan": list(result.actions), "cost": list(result.cost),
           "ties": [list(a) for a in result.alternative_names],
           "spec": {k: spec[k] for k in ("target", "preserve", "preserve_absent", "handoff_conditions", "handoff_state",
                                          "prefix", "suffix")},
           "alternatives": alts,
           "without_upstream_preference": alts[0] if alts else None,
           "cheaper_above_hole_refused": bool(above and not above["admissible"]
                                              and above["planning_cost"] < next(a for a in alts if a["admissible"])["planning_cost"]),
           "library_only": names(library_only), "with_scripted_press": names(with_press),
           "positive_only_goal": names(positive_only),
           "gates": gates, "passed": all(gates.values())}
    print("\nplan:", " -> ".join(result.actions), "| cost", list(result.cost), "| ties", out["ties"])
    print("target", spec["target"], "| fences", spec["preserve"], spec["preserve_absent"],
          "| handoff", spec["handoff_conditions"])
    for a in alts:
        print(f"  {a['holes']} cost {a['planning_cost']} {'ADMISSIBLE' if a['admissible'] else 'refused'}: {' -> '.join(a['plan'])}")
    print("library only:", out["library_only"], "| with scripted press:", out["with_scripted_press"],
          "| G+ only:", out["positive_only_goal"])
    print(json.dumps(gates, indent=1))
    print("STAGE 2:", "PASS" if out["passed"] else "FAIL")
    OUT.write_text(json.dumps(out, indent=2))
    SPEC_OUT.write_text(json.dumps(spec, indent=2))
    print(f"wrote {OUT} and {SPEC_OUT}")


if __name__ == "__main__":
    main()
