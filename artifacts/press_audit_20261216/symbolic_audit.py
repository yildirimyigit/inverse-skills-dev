"""SocketPress audit (2026-12-16), symbolic only: no simulation, nothing changed.

Reads the committed press domain (press_domain.py) and the goal Stage 0b used
(press_stage0b_common.GOAL_POSITIVE / GOAL_NEGATIVE), plans with the frozen planner, and writes:
  * the library, each action as signed literals;
  * the plan the planner returns (exact mode, the upstream preference on, as frozen);
  * every subset-minimal hole set within the budget, its cost and whether the upstream preference
    admits it; the cheapest of them is the plan without the preference;
  * the hole spec of the returned plan: target, fences, handoff conditions, prefix.

Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python artifacts/press_audit_20261216/symbolic_audit.py
"""

import itertools
import json
from pathlib import Path

from press_stage0b_common import AFTER_FORWARD_TRUE, GOAL_NEGATIVE, GOAL_POSITIVE

from inverse_skills.envs import press_domain as pdm
from inverse_skills.operators import exact_hole_planner as ex
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import join, satisfied

OUT = Path(__file__).with_suffix(".json")


def literals(positive, negative) -> list[str]:
    return sorted(str(l) for l in join(positive, negative))


def main() -> None:
    domain = pdm.domain()
    start = frozenset(AFTER_FORWARD_TRUE)                 # measured after the forward, 50/50 (E1)
    goal = join(GOAL_POSITIVE, GOAL_NEGATIVE)
    result = hp.plan(domain, start, list(GOAL_POSITIVE), list(GOAL_NEGATIVE))
    spec = hp.hole_spec(domain, start, result, list(GOAL_POSITIVE), list(GOAL_NEGATIVE))

    sets = ex._HoleSets(domain, start, goal, 2)
    minimal = []
    for size in (1, 2):
        for combo in itertools.combinations(sorted(sets.candidates), size):
            hole_set = frozenset(combo)
            if not sets.minimal(hole_set):
                continue
            cost, plans, _ = ex._cheapest_plans(domain, start, lambda s: satisfied(goal, s), sets.holes(hole_set))
            minimal.append({"holes": sorted(map(str, hole_set)), "cost": [len(hole_set), *cost],
                            "admissible": sets.admissible(hole_set),
                            "upstream_of_each": {str(l): sorted(map(str, sets.upstream[l])) for l in hole_set},
                            "plans": [[a.name for a in p] for p in plans]})
    minimal.sort(key=lambda m: m["cost"])

    out = {
        "start": sorted(start),
        "goal": literals(GOAL_POSITIVE, GOAL_NEGATIVE),
        "goal_source": "press_stage0b_common.GOAL_POSITIVE/GOAL_NEGATIVE (hand-written; no extraction yet)",
        "library": [{"name": a.name, "pre": literals(a.pre, a.pre_absent),
                     "add": sorted(a.add), "delete": sorted(a.delete)} for a in domain.actions],
        "mutex_groups": [sorted(g) for g in domain.mutex_groups],
        "implications": {k: sorted(v) for k, v in domain.implications.items()},
        "candidates": sorted(map(str, sets.candidates)),
        "with_upstream_preference": {"plan": list(result.actions), "cost": list(result.cost),
                                     "ties": [list(a) for a in result.alternative_names]},
        "minimal_hole_sets": minimal,
        "without_upstream_preference": minimal[0],
        "hole_spec": spec,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("start", "goal", "with_upstream_preference",
                                          "without_upstream_preference")}, indent=2))
    for m in minimal:
        print(m["holes"], m["cost"], "ADMISSIBLE" if m["admissible"] else "refused", m["plans"])
    print(json.dumps({k: spec[k] for k in ("target", "fences", "handoff_conditions", "handoff_state")}, indent=1))
    print(json.dumps(out["library"], indent=1))


if __name__ == "__main__":
    main()
