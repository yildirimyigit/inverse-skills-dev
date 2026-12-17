"""SocketPress with a reaching handoff, Stages 1 and 2 again: the forward operator extracted from fresh
demonstrations, and the inverse planned from it, with tcp_near widened (press_reach).

The procedure and the gates are SocketPress's (scripts/press_stage1_extract.py, press_stage2_plan.py;
artifacts/press_stage12_20261216/PROTOCOL.md), and their functions are reused. Only the predicate
registry (press_reach.registry) and the scenes differ. The frozen extractor (min_max rule) and the
frozen planner run unchanged; the domain is press_domain's, unchanged.

One gate is added: the learning problem's symbols equal SocketPress's (its hole_spec.json), so that
what changed is where approach leaves the hand, not what the planner asks the skill to do.

Writes artifacts/press_reach_20261217/stage12/{stage1_operator.json, stage2_plan.json, hole_spec.json}
(never overwritten).
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_stage12.py
"""

from __future__ import annotations

import json
from pathlib import Path

import press_stage1_extract as s1
import press_stage2_plan as s2
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_hole_env as phe
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.extractor import OperatorExtractor
from inverse_skills.operators.stage1_checks import signed_summary, stage1_checks, stage1_table, uncertain_at_start

FOLDER = Path("artifacts/press_reach_20261217/stage12")
OPERATOR, PLAN, SPEC = FOLDER / "stage1_operator.json", FOLDER / "stage2_plan.json", FOLDER / "hole_spec.json"
DEMONSTRATIONS = tuple(range(8300, 8320))
PLANNING = tuple(range(8400, 8410))
SOCKETPRESS_SPEC = Path("artifacts/press_stage12_20261216/hole_spec.json")


def stage1(env) -> dict:
    rollouts = [s1.demonstrate(env, seed) for seed in DEMONSTRATIONS]
    registry = pr.registry()
    result = OperatorExtractor(registry).extract("insert", rollouts)
    operator = result.operator
    for line in stage1_table(result.scores):
        print(line)
    checks = stage1_checks(operator, s1.DESIGNED_EFFECTS, set(registry.robot_relative_keys()))
    pre = operator.precondition_literals()
    gates = {"effects_are_the_designed_effects": checks["effects_match_the_designed_skill"],
             "effects_complement_in_preconditions": checks["effects_complement_in_preconditions"],
             "goal_is_pre": checks["goal_is_pre"]}
    reported = {"no_robot_relative_effects (expected false by design: the skill releases the peg)":
                checks["no_robot_relative_effects"],
                "preconditions_equal_the_designed_ones": pre == frozenset(s1.DESIGNED_PRECONDITIONS),
                "designed_but_not_extracted": sorted(map(str, s1.DESIGNED_PRECONDITIONS - pre)),
                "extracted_but_not_designed": sorted(map(str, pre - s1.DESIGNED_PRECONDITIONS)),
                "uncertain_at_some_start": uncertain_at_start(result.scores)}
    return {"seeds": list(DEMONSTRATIONS), "extractor": {"mode": "min_max", "true_at": 0.8, "false_at": 0.2},
            "registry": "press_reach.registry (tcp_near within 20 cm of the press point)",
            "operator": operator.to_dict(), "signed": signed_summary(operator), "scores": result.scores,
            "gates": gates, "passed": all(gates.values()), "reported": reported}


def stage2(env) -> tuple[dict, dict]:
    goal_pos, goal_neg = s2.goal_from_operator(OPERATOR)
    domain = pdm.domain()
    rows, states = [], []
    for seed in PLANNING:
        obs = prim.forward(env, prim.reset(env, seed))
        state = hp.symbolic_state(pr.scores(obs))
        states.append(state)
        result = hp.plan(domain, state, goal_pos, goal_neg)
        problems = hp.replay_problems(domain, state, result.steps, goal_pos, goal_neg) if result else ["no plan"]
        rows.append({"seed": seed, "state": sorted(state), "plan": s2.names(result), "replay_problems": problems})
        print(f"seed {seed}: {sorted(state)}\n   {' -> '.join(result.actions) if result else 'NO PLAN'}", flush=True)

    start = states[0]
    result = hp.plan(domain, start, goal_pos, goal_neg)
    spec = hp.hole_spec(domain, start, result, goal_pos, goal_neg)
    hand = hp.plan(domain, start, *s2.HAND_WRITTEN)
    hand_spec = hp.hole_spec(domain, start, hand, *s2.HAND_WRITTEN)
    library_only = hp.plan(domain, start, goal_pos, goal_neg, max_delegated=0)
    with_press = hp.plan(pdm.domain(extra_actions=[pdm.scripted_press()]), start, goal_pos, goal_neg, max_delegated=0)
    positive_only = hp.plan(domain, start, goal_pos, [])
    alts = s2.alternatives(domain, start, goal_pos, goal_neg)

    derived = {k: spec[k] for k in s2.INTENDED}
    gates = {"same_plan_on_every_scene_and_it_replays": len({tuple(r["plan"] or ()) for r in rows}) == 1
             and all(not r["replay_problems"] for r in rows),
             "plan_is_the_intended_plan": list(result.actions) == s2.INTENDED_PLAN,
             "target_fences_handoff_are_the_intended_ones": derived == s2.INTENDED,
             "spec_equals_the_hand_written_goal's_spec": spec == hand_spec,
             "library_alone_has_no_plan": not library_only,
             "spec_symbols_equal_socketpress's": spec == phe.load_spec(SOCKETPRESS_SPEC)}
    above = next((a for a in alts if a["holes"] == [pdm.ABOVE]), None)
    out = {"goal_positive": goal_pos, "goal_negative": goal_neg,
           "goal_equals_the_hand_written_goal": (goal_pos, goal_neg) == tuple(sorted(g) for g in s2.HAND_WRITTEN),
           "seeds": rows, "plan": list(result.actions), "cost": list(result.cost),
           "ties": [list(a) for a in result.alternative_names],
           "spec": {k: spec[k] for k in ("target", "preserve", "preserve_absent", "handoff_conditions", "handoff_state",
                                          "prefix", "suffix")},
           "alternatives": alts, "without_upstream_preference": alts[0] if alts else None,
           "cheaper_above_hole_refused": bool(above and not above["admissible"]
                                              and above["planning_cost"] < next(a for a in alts if a["admissible"])["planning_cost"]),
           "library_only": s2.names(library_only), "with_scripted_press": s2.names(with_press),
           "positive_only_goal": s2.names(positive_only), "gates": gates, "passed": all(gates.values())}
    print("\nplan:", " -> ".join(result.actions), "| cost", list(result.cost), "| ties", out["ties"])
    print("target", spec["target"], "| fences", spec["preserve"], spec["preserve_absent"],
          "| handoff", spec["handoff_conditions"])
    for a in alts:
        print(f"  {a['holes']} cost {a['planning_cost']} {'ADMISSIBLE' if a['admissible'] else 'refused'}: {' -> '.join(a['plan'])}")
    print("library only:", out["library_only"], "| with scripted press:", out["with_scripted_press"],
          "| G+ only:", out["positive_only_goal"])
    return out, spec


def main() -> None:
    for path in (OPERATOR, PLAN, SPEC):
        if path.exists():
            raise SystemExit(f"{path} exists; results are never overwritten")
    FOLDER.mkdir(parents=True, exist_ok=True)
    env = phe.make_scene()
    one = stage1(env)
    print(json.dumps({k: one[k] for k in ("signed", "gates", "reported")}, indent=1))
    print("STAGE 1:", "PASS" if one["passed"] else "FAIL")
    OPERATOR.write_text(json.dumps(one, indent=2, default=str))
    if not one["passed"]:
        env.close()
        raise SystemExit("Stage 1 did not pass; Stage 2 not run")
    two, spec = stage2(env)
    env.close()
    print(json.dumps(two["gates"], indent=1))
    print("STAGE 2:", "PASS" if two["passed"] else "FAIL")
    PLAN.write_text(json.dumps(two, indent=2))
    SPEC.write_text(json.dumps(spec, indent=2))
    print(f"wrote {OPERATOR}, {PLAN} and {SPEC}")


if __name__ == "__main__":
    main()
