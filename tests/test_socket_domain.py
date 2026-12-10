"""SocketPeg: the symbolic model and the predicates, without simulation."""

from __future__ import annotations

import numpy as np

from inverse_skills.core import ObjectState, Pose, RobotState, SceneGraph
from inverse_skills.envs import socket_domain as sdm
from inverse_skills.envs import socket_env as geo
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE, neg, pos

START = frozenset({sdm.PEG_IN, sdm.SOCKET_HOME, sdm.OPEN_R, sdm.OPEN_L})
DEMO_START = frozenset({sdm.PEG_SRC, sdm.SOCKET_HOME, sdm.OPEN_R, sdm.OPEN_L})
Q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def goal():
    scored = set(spr.registry().keys())
    return sorted(DEMO_START), sorted(scored - DEMO_START)


def test_the_plan_secures_the_socket():
    result = hp.plan(sdm.domain(), START, *goal())
    assert result.delegated == (pos(sdm.SECURED),)
    assert list(result.actions) == ["approach(socket,left)", "HOLE[secured(socket,left)]", "extract(peg,right)",
                                    "place(peg,src,right)", "retreat(right)", "release(socket,left)"]
    assert not hp.replay_problems(sdm.domain(), START, result.steps, *goal())


def test_the_library_alone_has_no_plan_and_the_scripted_grasp_fills_the_gap():
    assert not hp.plan(sdm.domain(), START, *goal(), max_delegated=0)
    assert hp.plan(sdm.domain(extra_actions=[sdm.scripted_secure()]), START, *goal(), max_delegated=0)


def test_a_glued_socket_needs_no_hole():
    library = [a for a in sdm.library() if a.name != "extract(peg,right)"]
    library.append(hp.Action("extract(peg,right)", pre=frozenset({sdm.PEG_IN}), pre_absent=frozenset({sdm.HOLDING}),
                             add=frozenset({sdm.HOLDING, sdm.RIGHT_NEAR}), delete=frozenset({sdm.PEG_IN, sdm.OPEN_R})))
    registry = spr.registry()
    domain = hp.Domain(actions=library, scored=frozenset(registry.keys()),
                       robot_relative=frozenset(registry.robot_relative_keys()),
                       mutex_groups=[frozenset({sdm.PEG_IN, sdm.PEG_SRC}), frozenset({sdm.SECURED, sdm.OPEN_L})])
    assert hp.plan(domain, START, *goal()).delegated == ()


def scene(left_tcp, left_pinch, peg_tip, socket=(0.0, 0.0, 0.0)):
    socket = np.asarray(socket, dtype=np.float64)
    hands = {"left": {"tcp": np.asarray(left_tcp), "width": 0.06, "pinch": np.asarray(left_pinch)},
             "right": {"tcp": np.array([0.0, 0.3, 0.25]), "width": 0.08, "pinch": np.zeros(2)}}
    return SceneGraph(
        timestep=0,
        robot=RobotState(q=np.zeros(7, dtype=np.float32), gripper_width=0.08,
                         ee_pose=Pose(position=np.array([0.0, 0.3, 0.25], dtype=np.float32), quat_xyzw=Q)),
        objects={"peg": ObjectState("peg", Pose(position=np.asarray(peg_tip, dtype=np.float32), quat_xyzw=Q),
                                    metadata={"bottom": np.asarray(peg_tip), "grasp_point": np.asarray(peg_tip) + [0, 0, 0.1]}),
                 "socket": ObjectState("socket", Pose(position=socket.astype(np.float32), quat_xyzw=Q),
                                       metadata={"home": socket, "grasp_point": socket + geo.LEFT_GRASP_OFFSET}),
                 "rack": ObjectState("rack", Pose(position=np.array([0.0, 0.15, 0.0], dtype=np.float32), quat_xyzw=Q))},
        metadata={"hands": hands})


GRASP = geo.LEFT_GRASP_OFFSET
SEATED = (0.0, 0.0, geo.FLOOR_TOP)


def score(key, s):
    return spr.registry().get(key).evaluate(s).score


def test_secured_needs_a_two_sided_pinch_at_the_grasp_point():
    assert score("secured(socket,left)", scene(GRASP, [40.0, 40.0], SEATED)) >= ROBUST_TRUE
    assert score("secured(socket,left)", scene(GRASP, [0.1, 0.1], SEATED)) <= ROBUST_FALSE       # touching
    assert score("secured(socket,left)", scene(GRASP, [40.0, 0.0], SEATED)) <= ROBUST_FALSE      # one side
    assert score("secured(socket,left)", scene(GRASP + [0, -0.06, 0.06], [40.0, 40.0], SEATED)) <= ROBUST_FALSE


def test_in_socket_means_engaged_not_seated():
    assert score("in_socket(peg)", scene(GRASP, [0, 0], SEATED)) >= ROBUST_TRUE
    assert score("in_socket(peg)", scene(GRASP, [0, 0], (0.0, 0.0, geo.FLOOR_TOP + 0.013))) >= ROBUST_TRUE
    assert score("in_socket(peg)", scene(GRASP, [0, 0], (0.0, 0.0, geo.WALL_TOP + 0.01))) <= ROBUST_FALSE
    assert score("in_socket(peg)", scene(GRASP, [0, 0], (0.0, 0.15, 0.0))) <= ROBUST_FALSE


def test_the_vocabulary_moves_with_the_socket():
    here = scene(GRASP, [40.0, 40.0], SEATED)
    there = scene(GRASP + [0.07, 0.04, 0.0], [40.0, 40.0], (0.07, 0.04, geo.FLOOR_TOP), socket=(0.07, 0.04, 0.0))
    for key in ("secured(socket,left)", "in_socket(peg)", "in_region(socket,home)", "tcp_near(socket,left)"):
        assert abs(score(key, here) - score(key, there)) < 1e-6
