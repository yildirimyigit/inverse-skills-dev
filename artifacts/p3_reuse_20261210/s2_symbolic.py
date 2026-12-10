"""P3 S2, symbolic feasibility only: the Drawer's learned grasp in a different plan (PLAN.md §8).

The S2 task, on paper. A cube starts on the table at its source; the drawer is open. The forward
demonstration puts the cube into the drawer and pushes the drawer shut. The inverse must open the
drawer, take the cube out and put it back at its source. No environment exists for it yet.

The learned operator is the one extracted in S1 (`learned_operators.json`, SAC seed 0; all four
seeds gave the same operator), from executions of the unchanged Round 2 policy in the Drawer task,
where there was no cube. It is used here exactly as extracted. The question: does the frozen planner
put it into the new task's inverse plan, and does its precondition hold where it is used?

Atoms:
  drawer_open, drawer_closed, at_handle_standoff, handle_grasped   the Drawer registry, unchanged
  in_region(cube,src)                                              new, scored
  in_drawer(cube)                                                  new, scored (relative to the drawer)
  holding(cube)                                                    bookkeeping, unscored (as in Stow)

Library: the Drawer's approach_handle and pull_open, unchanged; pick and place for the cube, new. The
cube is picked from the drawer only while the drawer is open, and only by a free hand. push_close is
not in the inverse library, as in the Drawer task.

Goal: the generic rule applied to the forward's start: what the forward changed, with its start sign,
and the robot-relative literals false at the start.

Checks:
  1. with the learned operator in the library and no holes allowed: the plan, and whether it uses
     the learned operator;
  2. its precondition at the point of use, literal by literal, labelled required or incidental (S1);
  3. without the learned operator, holes allowed: the planner's hole, and its spec (the gap the
     learned skill fills, and the fences it would be trained with now);
  4. the library alone, no holes: no plan, and the gap;
  5. the original Drawer plan beside the S2 plan;
  6. the incidental preconditions at work: the same task with the drawer left ajar by the forward
     (neither open nor closed). drawer_closed is then false, so the operator does not apply; what the
     planner does instead.

Run from the repository root:  PYTHONNOUSERSITE=1 python artifacts/p3_reuse_20261210/s2_symbolic.py
Writes s2_symbolic.json, never overwriting it.
"""

from __future__ import annotations

import json
from pathlib import Path

from inverse_skills.envs import drawer_domain as dd
from inverse_skills.envs import drawer_predicates as dp
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import Action, Domain
from inverse_skills.operators.literals import Literal

HERE = Path("artifacts/p3_reuse_20261210")
OUT = HERE / "s2_symbolic.json"

OPEN, CLOSED = "drawer_open(drawer)", "drawer_closed(drawer)"
STANDOFF, GRASPED = "at_handle_standoff(drawer)", "handle_grasped(drawer)"
CUBE_SRC, CUBE_IN = "in_region(cube,src)", "in_drawer(cube)"
HOLDING = "holding(cube)"


def f(*atoms) -> frozenset[str]:
    return frozenset(atoms)


def cube_actions() -> list[Action]:
    return [
        Action("pick(cube,src)", pre=f(CUBE_SRC), pre_absent=f(HOLDING, GRASPED), add=f(HOLDING), delete=f(CUBE_SRC)),
        Action("pick(cube,drawer)", pre=f(CUBE_IN, OPEN), pre_absent=f(HOLDING, GRASPED), add=f(HOLDING), delete=f(CUBE_IN)),
        Action("place(cube,src)", pre=f(HOLDING), add=f(CUBE_SRC), delete=f(HOLDING)),
        Action("place(cube,drawer)", pre=f(HOLDING, OPEN), add=f(CUBE_IN), delete=f(HOLDING)),
    ]


def domain(learned: Action | None) -> Domain:
    registry = dp.registry()
    return Domain(
        actions=dd.library() + cube_actions() + ([learned] if learned else []),
        scored=frozenset(registry.keys()) | f(CUBE_SRC, CUBE_IN),
        robot_relative=frozenset(registry.robot_relative_keys()),
        mutex_groups=[f(OPEN, CLOSED), f(STANDOFF, GRASPED), f(CUBE_SRC, CUBE_IN)],
    )


def describe(result) -> dict:
    if not result:
        return {"plan": None, "capability_gaps": list(result.capability_gaps)}
    return {"plan": list(result.actions), "holes": [str(l) for l in result.delegated]}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    s1 = json.loads((HERE / "learned_operators.json").read_text())
    learned = Action.from_dict(s1["policies"]["0"]["action"])
    labels = s1["policies"]["0"]["precondition_labels"]
    same = all(p["action"] == s1["policies"]["0"]["action"] for p in s1["policies"].values())

    start = f(CLOSED, CUBE_IN)                       # after the forward: cube in the shut drawer, hand away
    goal = ({OPEN, CUBE_SRC}, {CLOSED, CUBE_IN, STANDOFF, GRASPED})
    record = {"learned_operator": learned.to_dict(), "all_four_seeds_identical": same, "start": sorted(start),
              "goal": {"true": sorted(goal[0]), "false": sorted(goal[1])}}

    # 1-2. the learned operator in the library, no holes
    with_learned = domain(learned)
    result = hp.plan(with_learned, start, *goal, max_delegated=0)
    record["with_learned_operator"] = describe(result)
    if result:
        steps = list(result.steps)
        index = next(i for i, s in enumerate(steps) if s.learned_for is not None)
        before = hp.state_before(with_learned, start, steps, index)
        record["with_learned_operator"]["state_before_learned_step"] = sorted(before)
        record["with_learned_operator"]["precondition_at_use"] = {
            str(l): {"holds": (l.atom in before) == l.positive, "label": labels[str(l)]}
            for l in sorted(learned.precondition_literals)}
        record["with_learned_operator"]["new_atoms_unmentioned_by_the_operator"] = sorted(
            a for a in (CUBE_SRC, CUBE_IN) if a not in learned.pre | learned.pre_absent | learned.add | learned.delete)

    # 3. without it, holes allowed: the gap the learned skill fills here
    library = domain(None)
    holed = hp.plan(library, start, *goal)
    record["library_with_holes"] = describe(holed)
    if holed:
        spec = hp.hole_spec(library, start, holed, *goal)
        record["library_with_holes"]["hole_spec"] = {k: spec[k] for k in
                                                     ("hole", "target", "start", "preserve", "preserve_absent",
                                                      "handoff_conditions", "plan")}
    # 4. the library alone, no holes
    record["library_only"] = describe(hp.plan(library, start, *goal, max_delegated=0))

    # 5. the original Drawer task
    drawer_goal = dd.goal_from_operator("artifacts/signed_literals_20261111/E1_stage1/drawer_stage1_operator.json")
    original = hp.plan(dd.domain(extra_actions=[learned]), f(CLOSED), *drawer_goal, max_delegated=0)
    record["original_drawer_plan_with_learned_operator"] = describe(original)

    # 6. the drawer left ajar by the forward: drawer_closed false
    ajar = f(CUBE_IN)
    record["ajar"] = {"with_learned_operator_no_holes": describe(hp.plan(with_learned, ajar, *goal, max_delegated=0)),
                      "with_learned_operator_holes_allowed": describe(hp.plan(with_learned, ajar, *goal))}

    OUT.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
