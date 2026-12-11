"""SocketPeg: the P4 ablation's "target only" reward changes the reward and nothing else.

artifacts/p4_ablations_20261211/PLAN.md §B. The two conditions differ only in whether `hole_reward`
gets the spec's fences. The fences are still evaluated and reported in both.
"""

from pathlib import Path

import numpy as np
import pytest

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_skill_io as skill_io
from inverse_skills.envs.socket_hole_env import SocketHoleEnv, load_spec

SPEC = Path(__file__).resolve().parents[1] / "artifacts" / "socket" / "hole_spec.json"


@pytest.fixture(scope="module")
def envs():
    spec = load_spec(SPEC)
    with_fences, target_only = SocketHoleEnv(spec), SocketHoleEnv(spec, fence_reward=False)
    yield with_fences, target_only
    with_fences.close()
    target_only.close()


def test_a_broken_fence_costs_reward_only_with_fences(envs):
    with_fences, target_only = envs
    scores = {"secured(socket,left)": 0.6, "in_region(socket,home)": 0.1, "in_socket(peg)": 0.95}
    assert target_only.reward(scores) == pytest.approx(2 * 0.6 - 1)                  # the target's term alone
    assert with_fences.reward(scores) == pytest.approx((2 * 0.6 - 1) + (2 * 0.1 - 1))  # plus the broken fence


def test_the_same_actions_give_the_same_episode_apart_from_the_reward(envs):
    with_fences, target_only = envs
    assert with_fences.fences == target_only.fences and with_fences.fences            # still the spec's fences
    assert with_fences.action_space == target_only.action_space
    assert with_fences.observation_space == target_only.observation_space

    obs_a, info_a = with_fences.reset(seed=3)
    obs_b, info_b = target_only.reset(seed=3)
    assert np.array_equal(obs_a, obs_b)
    assert info_a == info_b

    for _ in range(25):                     # the scripted securing: the target's score moves, so does the reward
        action = skill_io.scripted_secure(obs_a)
        obs_a, reward_a, term_a, trunc_a, info_a = with_fences.step(action)
        obs_b, reward_b, term_b, trunc_b, info_b = target_only.step(action)
        assert np.array_equal(obs_a, obs_b)
        assert (term_a, trunc_a) == (term_b, trunc_b)
        assert info_a == info_b                                                    # scores, fences_held, ...
        scores = info_a["scores"]
        fence_terms = sum(min(0.0, f.signed_score(scores[f.atom])) for f in with_fences.fences)
        assert reward_b == pytest.approx(with_fences.target.signed_score(scores[with_fences.target.atom]))
        assert reward_a == pytest.approx(reward_b + fence_terms)
    assert info_a["postcondition"]          # the episode reached the target, so the comparison covered it
