"""Feasibility study 2, bimanual peg extraction, symbolic part (2026-12-09).

A minimal symbolic model of the proposed task, written with the frozen planner's own `Action` and
`Domain`, and planned with the frozen `hole_planner.plan` (exact mode). No environment exists; the
atoms are the ones a registry would have to score. Nothing here touches the pipeline.

The task. Right arm: the forward skill picks the peg from its source and inserts it into a
movable socket on the table, then retreats; the left arm stays idle. Inverse: take the peg out and
put it back. The library's `extract` needs the socket secured, because pulling a retained peg out
of an unsecured socket lifts the socket (the physics spike tests this). The library has no skill
that secures the socket: that is the expected hole.

Atoms (scored unless marked):
  in_socket(peg)                 the peg is inserted
  in_region(peg,src)             the peg is at its source (a per-episode region)
  in_region(socket,home)         the socket is where it started (a per-episode region, so the
                                 model holds wherever the socket is put)
  secured(socket,left)           robot-relative: the left gripper is closed on the socket
  tcp_near(socket,left)          robot-relative: the left hand is next to the socket
  tcp_near(peg,right)            robot-relative
  gripper_open(right), gripper_open(left)
  holding(peg,right)             unscored bookkeeping, as holding() in Stow

The goal is what the strict extraction rule gives for the designed insertion demonstrations,
G = Pre(insert): every scored atom constant at the demonstrations' start, with its sign. That
includes the left arm's idle literals, so the inverse must also release the socket.

Checks:
  1. the plan, its hole, the hole's start, fences and handoff (the planner's own hole_spec);
  2. every subset-minimal hole set, and which the upstream preference refuses, with the reason;
  3. the plan the refused set would get, and whether it ties with the chosen one on cost;
  4. without the left-arm release in the library: NoPlan (limitation L1: no context for
     not secured), as predicted in November;
  5. with no securing requirement on extract (the socket glued down): the library alone suffices,
     so the hole exists only because of the physics.

Run: PYTHONNOUSERSITE=1 python artifacts/feasibility_20261209/bimanual/symbolic.py
"""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path

from inverse_skills.operators import exact_hole_planner as ex
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import Action, Domain
from inverse_skills.operators.literals import join, satisfied

HERE = Path(__file__).parent
OUT = HERE / "symbolic.json"

PEG_IN = "in_socket(peg)"
PEG_SRC = "in_region(peg,src)"
SOCKET_HOME = "in_region(socket,home)"
SECURED = "secured(socket,left)"
LEFT_NEAR = "tcp_near(socket,left)"
RIGHT_NEAR = "tcp_near(peg,right)"
OPEN_R, OPEN_L = "gripper_open(right)", "gripper_open(left)"
HOLDING = "holding(peg,right)"

SCORED = frozenset({PEG_IN, PEG_SRC, SOCKET_HOME, SECURED, LEFT_NEAR, RIGHT_NEAR, OPEN_R, OPEN_L})
ROBOT_RELATIVE = frozenset({SECURED, LEFT_NEAR, RIGHT_NEAR, OPEN_R, OPEN_L})


def f(*atoms) -> frozenset[str]:
    return frozenset(atoms)


def library(release: bool = True, extract_needs_secured: bool = True) -> list[Action]:
    actions = [
        # right arm
        Action("pick(peg,right)", pre_absent=f(PEG_IN, HOLDING),
               add=f(HOLDING, RIGHT_NEAR), delete=f(OPEN_R, PEG_SRC)),
        Action("extract(peg,right)", pre=f(PEG_IN, SECURED) if extract_needs_secured else f(PEG_IN),
               pre_absent=f(HOLDING), add=f(HOLDING, RIGHT_NEAR), delete=f(PEG_IN, OPEN_R)),
        Action("place(peg,src,right)", pre=f(HOLDING), add=f(PEG_SRC, OPEN_R), delete=f(HOLDING)),
        Action("insert(peg,right)", pre=f(HOLDING, SOCKET_HOME), add=f(PEG_IN, OPEN_R), delete=f(HOLDING)),
        Action("retreat(right)", pre=f(OPEN_R), pre_absent=f(HOLDING), delete=f(RIGHT_NEAR)),
        # left arm: it can reach the socket and let go of it, but nothing in the library secures it
        Action("approach(socket,left)", pre=f(OPEN_L), pre_absent=f(SECURED), add=f(LEFT_NEAR)),
        Action("retreat(left)", pre=f(OPEN_L), pre_absent=f(SECURED), delete=f(LEFT_NEAR)),
    ]
    if release:
        actions.append(Action("release(socket,left)", pre=f(SECURED), add=f(OPEN_L),
                              delete=f(SECURED, LEFT_NEAR)))
    return actions


def domain(**kwargs) -> Domain:
    return Domain(actions=library(**kwargs), scored=SCORED, robot_relative=ROBOT_RELATIVE,
                  mutex_groups=[f(PEG_IN, PEG_SRC), f(SECURED, OPEN_L)],
                  implications={}, disturbances=[])


# The designed insertion demonstrations start with the peg at its source, the socket at home, both
# grippers open and both hands away; the strict rule turns every constant scored atom into a goal
# literal of that sign. The inverse starts where insertion ends.
DEMO_START = f(PEG_SRC, SOCKET_HOME, OPEN_R, OPEN_L)
GOAL_POS = sorted(DEMO_START)
GOAL_NEG = sorted(SCORED - DEMO_START)
START = f(PEG_IN, SOCKET_HOME, OPEN_R, OPEN_L)


def forced(dom, hole_sets, hole_set):
    goal = join(GOAL_POS, GOAL_NEG)
    cost, plans, _ = ex._cheapest_plans(dom, START, lambda s: satisfied(goal, s), hole_sets.holes(hole_set))
    return cost, [[a.name for a in p] for p in plans]


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; saved results are never overwritten")
    record = {"goal_positive": GOAL_POS, "goal_negative": GOAL_NEG, "start": sorted(START)}
    dom = domain()
    result = hp.plan(dom, START, GOAL_POS, GOAL_NEG)
    spec = hp.hole_spec(dom, START, result, GOAL_POS, GOAL_NEG)
    print("1. plan:", " -> ".join(result.actions), "| cost", result.planning_cost,
          "| ties", [list(a) for a in result.alternative_names])
    for k in ("start", "start_absent", "preserve", "preserve_absent", "handoff_conditions"):
        print(f"   {k}: {spec[k]}")
    record["plan"] = {"actions": list(result.actions), "planning_cost": list(result.planning_cost),
                      "ties": [list(a) for a in result.alternative_names],
                      "spec": {k: spec[k] for k in ("hole", "target", "start", "start_absent", "preserve",
                                                    "preserve_absent", "handoff_state", "handoff_conditions")},
                      "replay_problems": hp.replay_problems(dom, START, result.steps, GOAL_POS, GOAL_NEG)}

    hole_sets = ex._HoleSets(dom, START, join(GOAL_POS, GOAL_NEG), 2)
    rows = []
    for size in (1, 2):
        for combo in itertools.combinations(sorted(hole_sets.candidates), size):
            hs = frozenset(combo)
            if not hole_sets.minimal(hs):
                continue
            cost, plans = forced(dom, hole_sets, hs)
            refusers = {}
            for l in sorted(hs):
                pool = sorted((hs - {l}) | hole_sets.upstream[l])
                n = min(2, len(pool))
                r = next((c for c in itertools.combinations(pool, n) if hole_sets.feasible(c)), None)
                if r is not None:
                    refusers[str(l)] = [str(x) for x in r]
            rows.append({"holes": [str(l) for l in sorted(hs)], "admissible": hole_sets.admissible(hs),
                         "refused_by": refusers, "planning_cost": [len(hs), *cost], "plans": plans})
    print("2-3. minimal hole sets (k = 2):")
    for row in rows:
        print(f"   {row['holes']} cost {row['planning_cost']} "
              f"{'ADMISSIBLE' if row['admissible'] else 'refused, replaced by ' + str(row['refused_by'])}")
        for p in row["plans"]:
            print("      ", " -> ".join(p))
    record["minimal_sets"] = rows
    record["upstream"] = {str(l): sorted(map(str, u)) for l, u in hole_sets.upstream.items()}

    no_release = hp.plan(domain(release=False), START, GOAL_POS, GOAL_NEG)
    print("4. without release(socket,left):",
          "NoPlan; no context for " + ", ".join(map(str, no_release.no_context)) if not no_release
          else " -> ".join(no_release.actions))
    record["without_release"] = {"plan": list(no_release.actions) if no_release else None,
                                 "no_context": [str(l) for l in no_release.no_context],
                                 "unmet_needs": [str(l) for l in getattr(no_release, "unmet_needs", ())]}

    glued = hp.plan(domain(extract_needs_secured=False), START, GOAL_POS, GOAL_NEG)
    print("5. extract without the securing requirement:", " -> ".join(glued.actions) if glued else "NoPlan",
          "| holes:", [str(l) for l in glued.delegated] if glued else None)
    record["socket_glued"] = {"plan": list(glued.actions) if glued else None,
                              "holes": [str(l) for l in glued.delegated] if glued else None}
    OUT.write_text(json.dumps(record, indent=2, default=str))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
