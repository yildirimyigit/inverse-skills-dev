"""The symbolic library for SlidingDrawerCube-v1 (P3, S2).

The Drawer's library (approach_handle, pull_open) unchanged, plus the cube's pick and place. Taking the
cube from the drawer needs the drawer open; any pick needs a free hand (no cube held, the handle not
held). holding(cube) is bookkeeping: unscored, false at the start, changed only by these transitions.
push_close is not in the inverse library, as in the Drawer task. As s2_symbolic.py, with the action
names made distinct, because the executive binds controllers by name.
"""

from __future__ import annotations

from inverse_skills.envs import drawer_cube_predicates as cp
from inverse_skills.envs import drawer_domain as dd
from inverse_skills.operators.hole_planner import Action, Domain

OPEN, CLOSED = dd.OPEN, dd.CLOSED
STANDOFF, GRASPED = dd.STANDOFF, dd.GRASPED
CUBE_SRC, CUBE_IN = "in_region(cube,src)", "in_drawer(cube)"
HOLDING = "holding(cube)"


def _f(*atoms) -> frozenset[str]:
    return frozenset(atoms)


def cube_actions() -> list[Action]:
    return [
        Action("pick_from_src(cube)", pre=_f(CUBE_SRC), pre_absent=_f(HOLDING, GRASPED),
               add=_f(HOLDING), delete=_f(CUBE_SRC)),
        Action("pick_from_drawer(cube)", pre=_f(CUBE_IN, OPEN), pre_absent=_f(HOLDING, GRASPED),
               add=_f(HOLDING), delete=_f(CUBE_IN)),
        Action("place_at_src(cube)", pre=_f(HOLDING), add=_f(CUBE_SRC), delete=_f(HOLDING)),
        Action("place_in_drawer(cube)", pre=_f(HOLDING, OPEN), add=_f(CUBE_IN), delete=_f(HOLDING)),
    ]


def domain(extra_actions: list[Action] | None = None) -> Domain:
    registry = cp.registry()
    return Domain(
        actions=dd.library() + cube_actions() + list(extra_actions or []),
        scored=frozenset(registry.keys()),
        robot_relative=frozenset(registry.robot_relative_keys()),
        mutex_groups=[_f(OPEN, CLOSED), _f(STANDOFF, GRASPED), _f(CUBE_SRC, CUBE_IN)],
    )
