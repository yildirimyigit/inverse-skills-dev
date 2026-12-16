"""Scratch check (not a repository file): the proposed simplified SocketPeg domain, planned with the
frozen planner. Prints the plan, its ties, the derived hole spec, every subset-minimal hole set with
its cost, and which sets the upstream preference refuses. Variant B drops above(peg,socket)."""

import itertools
import sys

from inverse_skills.operators import exact_hole_planner as ex
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import Action, Domain
from inverse_skills.operators.literals import join, satisfied

PEG_IN, ABOVE, HOME = "in_socket(peg)", "above(peg,socket)", "in_region(socket,home)"
GRASPED, PRESS, NEAR_L = "grasped(peg,right)", "pressing(socket,left)", "tcp_near(socket,left)"
f = lambda *a: frozenset(a)


def domain(with_above: bool) -> Domain:
    scored = {PEG_IN, HOME, GRASPED, PRESS, NEAR_L} | ({ABOVE} if with_above else set())
    actions = [
        Action("grasp(peg,right)", pre=f(PEG_IN), pre_absent=f(GRASPED), add=f(GRASPED)),
        Action("extract(peg,right)", pre=f(GRASPED, PEG_IN, PRESS),
               add=f(ABOVE) if with_above else f(), delete=f(PEG_IN)),
        Action("approach(socket,left)", pre_absent=f(NEAR_L), add=f(NEAR_L)),
        Action("withdraw(left)", pre=f(NEAR_L), delete=f(NEAR_L, PRESS)),
    ]
    return Domain(actions=actions, scored=frozenset(scored),
                  robot_relative=f(GRASPED, PRESS, NEAR_L),
                  mutex_groups=[f(PEG_IN, ABOVE)] if with_above else [],
                  implications={PRESS: f(NEAR_L)}, disturbances=[])


def report(with_above: bool) -> None:
    dom = domain(with_above)
    demo_start = f(GRASPED, HOME, *([ABOVE] if with_above else []))     # the forward skill's start
    start = f(PEG_IN, HOME)                                               # where the forward ends
    goal_pos, goal_neg = sorted(demo_start), sorted(dom.scored - demo_start)
    print(f"\n=== {'A: with' if with_above else 'B: without'} above(peg,socket) ===")
    print("goal:", goal_pos, "and not", goal_neg)
    result = hp.plan(dom, start, goal_pos, goal_neg)
    print("plan:", " -> ".join(result.actions), "| cost", result.planning_cost,
          "| ties", [list(a) for a in result.alternative_names])
    spec = hp.hole_spec(dom, start, result, goal_pos, goal_neg)
    for k in ("start", "start_absent", "preserve", "preserve_absent", "handoff_conditions"):
        print(f"   {k}: {spec[k]}")
    sets = ex._HoleSets(dom, start, join(goal_pos, goal_neg), 2)
    goal = join(goal_pos, goal_neg)
    print("candidates:", sorted(map(str, sets.candidates)))
    for size in (1, 2):
        for combo in itertools.combinations(sorted(sets.candidates), size):
            hs = frozenset(combo)
            if not sets.minimal(hs):
                continue
            cost, plans, _ = ex._cheapest_plans(dom, start, lambda s: satisfied(goal, s), sets.holes(hs))
            verdict = "ADMISSIBLE" if sets.admissible(hs) else "refused by the upstream preference"
            print(f"   minimal {sorted(map(str, hs))}: cost {[len(hs), *cost]} -> {verdict}")
            for p in plans:
                print("        ", " -> ".join(a.name for a in p))


if __name__ == "__main__":
    report(True)
    report(False)
    sys.exit(0)
