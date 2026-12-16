"""SocketPress: what the frozen planner does with the press domain (symbolic only, no simulation).

The forward skill's precondition is the restoration goal; the forward skill ends with the peg in the
socket, the socket home and the right hand gone (the measured state, Stage 0 E1).
"""

import itertools

from inverse_skills.envs import press_domain as pdm
from inverse_skills.operators import exact_hole_planner as ex
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import join, satisfied

START = frozenset({pdm.PEG_IN, pdm.SOCKET_HOME})
GOAL_POSITIVE = [pdm.GRASPED, pdm.ABOVE, pdm.SOCKET_HOME]
GOAL_NEGATIVE = [pdm.PEG_IN, pdm.PRESSING, pdm.LEFT_NEAR]


def test_the_planner_asks_for_the_press_and_reuses_the_library_around_it():
    result = hp.plan(pdm.domain(), START, GOAL_POSITIVE, GOAL_NEGATIVE)
    assert list(result.actions) == ["grasp(peg,right)", "approach(socket,left)", f"HOLE[{pdm.PRESSING}]",
                                    "extract(peg,right)", "withdraw(left)"]
    spec = hp.hole_spec(pdm.domain(), START, result, GOAL_POSITIVE, GOAL_NEGATIVE)
    assert str(hp.spec_target(spec)) == pdm.PRESSING
    assert sorted(map(str, hp.spec_fences(spec))) == sorted([pdm.GRASPED, pdm.SOCKET_HOME, pdm.PEG_IN, pdm.LEFT_NEAR])


def test_the_cheaper_direct_hole_is_refused_by_the_upstream_preference():
    domain = pdm.domain()
    goal = join(GOAL_POSITIVE, GOAL_NEGATIVE)
    sets = ex._HoleSets(domain, START, goal, 2)
    minimal = [frozenset(c) for size in (1, 2) for c in itertools.combinations(sorted(sets.candidates), size)
               if sets.minimal(frozenset(c))]
    costs = {hs: ex._cheapest_plans(domain, START, lambda s: satisfied(goal, s), sets.holes(hs))[0] for hs in minimal}
    above = next(hs for hs in minimal if {str(l) for l in hs} == {pdm.ABOVE})
    press = next(hs for hs in minimal if {str(l) for l in hs} == {pdm.PRESSING})
    assert costs[above] < costs[press]            # the direct hole is cheaper...
    assert not sets.admissible(above)             # ...and refused: pressing lies upstream of above
    assert sets.admissible(press)


def test_a_positive_only_goal_leaves_the_left_hand_pressing():
    result = hp.plan(pdm.domain(), START, GOAL_POSITIVE, [])
    assert "withdraw(left)" not in result.actions
