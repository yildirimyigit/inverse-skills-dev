"""SlidingDrawerCube (P3, S2): the symbolic model and the two cube predicates, without simulation."""

from __future__ import annotations

import numpy as np

from inverse_skills.core import ObjectState, Pose, RobotState, SceneGraph
from inverse_skills.envs import drawer_cube_domain as cd
from inverse_skills.envs import drawer_cube_env as geo
from inverse_skills.envs import drawer_cube_predicates as cp
from inverse_skills.envs import drawer_env as dgeo
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE, pos

START = frozenset({cd.CLOSED, cd.CUBE_IN})
GOAL = ({cd.OPEN, cd.CUBE_SRC}, {cd.CLOSED, cd.CUBE_IN, cd.STANDOFF, cd.GRASPED})
# The operator S1 extracted from the Drawer grasp policies (learned_operators.json), written out.
LEARNED = hp.Action("LEARNED[handle_grasped(drawer)]", pre=frozenset({cd.STANDOFF, cd.CLOSED}),
                    pre_absent=frozenset({cd.OPEN, cd.GRASPED}), add=frozenset({cd.GRASPED}),
                    delete=frozenset({cd.STANDOFF}), learned_for=pos(cd.GRASPED))
Q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def test_the_learned_grasp_is_planned_into_the_cube_task():
    result = hp.plan(cd.domain(extra_actions=[LEARNED]), START, *GOAL, max_delegated=0)
    assert list(result.actions) == ["approach_handle(drawer)", "LEARNED[handle_grasped(drawer)]", "pull_open(drawer)",
                                    "pick_from_drawer(cube)", "place_at_src(cube)"]


def test_without_it_the_same_hole_with_the_cube_as_a_fence():
    library = cd.domain()
    assert not hp.plan(library, START, *GOAL, max_delegated=0)
    result = hp.plan(library, START, *GOAL)
    assert result.delegated == (pos(cd.GRASPED),)
    spec = hp.hole_spec(library, START, result, *GOAL)
    assert spec["preserve"] == [cd.CUBE_IN]


def test_an_ajar_drawer_blocks_the_learned_grasp():
    ajar = frozenset({cd.CUBE_IN})
    assert not hp.plan(cd.domain(extra_actions=[LEARNED]), ajar, *GOAL, max_delegated=0)


def scene(cube, drawer_origin=(0.0, 0.0, 0.0), src=(-0.12, -0.20)):
    objects = {
        "drawer": ObjectState(name="drawer", semantic_class="drawer",
                              pose=Pose(position=np.asarray(drawer_origin, dtype=np.float32), quat_xyzw=Q),
                              metadata={"opening": 0.0}),
        "cube": ObjectState(name="cube", semantic_class="cube", pose=Pose(position=np.asarray(cube, dtype=np.float32), quat_xyzw=Q)),
        "src": ObjectState(name="src", semantic_class="region", pose=Pose(position=np.array([*src, 0.0], dtype=np.float32), quat_xyzw=Q)),
    }
    robot = RobotState(q=np.zeros(7, dtype=np.float32), gripper_width=0.08,
                       ee_pose=Pose(position=np.array([-0.1, 0.0, 0.25], dtype=np.float32), quat_xyzw=Q))
    return SceneGraph(timestep=0, robot=robot, objects=objects)


def scores(s):
    registry = cp.registry()
    return {k: registry.get(k).evaluate(s).score for k in (cd.CUBE_IN, cd.CUBE_SRC)}


def test_in_drawer_follows_the_drawer_and_counts_a_cube_against_a_wall():
    floor = dgeo.WALL + dgeo.CLEARANCE + dgeo.BOX_WALL
    origin = np.array([-0.07, 0.0, 0.0])                         # the drawer pulled 15 cm open
    resting = origin + np.array(geo.DRAWER_SLOT)
    assert scores(scene(resting, origin))[cd.CUBE_IN] >= ROBUST_TRUE
    against_front = origin + np.array([dgeo.FRONT_THICKNESS + geo.CUBE_HALF, 0.0, floor + geo.CUBE_HALF])
    assert scores(scene(against_front, origin))[cd.CUBE_IN] >= ROBUST_TRUE
    lifted = resting + np.array([0.0, 0.0, 0.05])
    assert scores(scene(lifted, origin))[cd.CUBE_IN] <= ROBUST_FALSE
    in_front_of_it = origin + np.array([-0.04, 0.0, geo.CUBE_HALF])
    assert scores(scene(in_front_of_it, origin))[cd.CUBE_IN] <= ROBUST_FALSE


def test_at_source_needs_the_cube_on_the_table_near_it():
    assert scores(scene((-0.12, -0.20, geo.CUBE_HALF)))[cd.CUBE_SRC] >= ROBUST_TRUE
    assert scores(scene((-0.12, -0.20, geo.CUBE_HALF + 0.05)))[cd.CUBE_SRC] <= ROBUST_FALSE
    assert scores(scene((-0.12, -0.15, geo.CUBE_HALF)))[cd.CUBE_SRC] <= ROBUST_FALSE
