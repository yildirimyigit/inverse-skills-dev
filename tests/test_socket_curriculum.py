"""SocketPeg: the second attempt's training-only start curriculum (v2_curriculum/PROTOCOL_V2.md).

The curriculum moves the open left hand a fraction u of the way from the socket's grasp point (u = 0)
to the handoff (u = 1). It must start where it says, meet the handoff conditions there (the target
not yet held, the fences held), be identical for both reward conditions, and stay out of validation.
"""

from pathlib import Path

import numpy as np
import pytest

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.envs.socket_hole_env import SocketHoleEnv, load_spec

SPEC = load_spec(Path(__file__).resolve().parents[1] / "artifacts" / "socket" / "hole_spec.json")


@pytest.fixture(scope="module")
def envs():
    with_fences = SocketHoleEnv(SPEC, start_curriculum=True)
    target_only = SocketHoleEnv(SPEC, start_curriculum=True, fence_reward=False)
    yield with_fences, target_only
    with_fences.close()
    target_only.close()


def grasp_distance_mm(env) -> float:
    return float(np.linalg.norm(prim.tcp(env._obs, "left") - prim.left_grasp_point(env._obs)) * 1000)


def test_validation_cannot_use_the_curriculum():
    with pytest.raises(ValueError):
        SocketHoleEnv(SPEC, start_curriculum=True, exact_handoff=True)


def test_progress_is_clamped(envs):
    env = envs[0]
    env.set_curriculum(1.7)
    assert env.curriculum_progress == 1.0
    env.set_curriculum(-0.2)
    assert env.curriculum_progress == 0.0


def test_at_zero_progress_the_hand_starts_open_at_the_grasp_point_and_nothing_holds_yet(envs):
    env = envs[0]
    env.set_curriculum(0.0)
    _obs, info = env.reset(seed=3)
    assert info["curriculum_u"] == 0.0 and info["curriculum_start_valid"]
    assert grasp_distance_mm(env) < 3.0
    scores = info["scores"]
    assert scores["secured(socket,left)"] <= 0.2                    # the target is not met at the start
    assert scores["gripper_open(left)"] >= 0.8
    assert scores["in_region(socket,home)"] >= 0.8 and scores["in_socket(peg)"] >= 0.8   # the fences hold


def test_the_start_lies_on_the_segment_from_the_grasp_point_to_the_handoff(envs):
    env = envs[0]
    obs_handoff, _a, _v = env._cached_handoff(3)                      # the handoff itself
    full = np.linalg.norm(prim.tcp(obs_handoff, "left") - prim.left_grasp_point(obs_handoff)) * 1000
    env.set_curriculum(1.0)
    _obs, info = env.reset(seed=3)                                   # the seed also fixes u
    assert info["curriculum_start_valid"]
    assert 0.0 <= info["curriculum_u"] <= 1.0
    assert abs(grasp_distance_mm(env) - info["curriculum_u"] * full) < 3.0


def test_both_reward_conditions_get_the_same_starts(envs):
    with_fences, target_only = envs
    for env in envs:
        env.set_curriculum(0.5)
    obs_a, info_a = with_fences.reset(seed=5)
    obs_b, info_b = target_only.reset(seed=5)
    assert info_a["curriculum_u"] == info_b["curriculum_u"]
    assert np.array_equal(obs_a, obs_b)
