"""SocketPress Stage 3: the training environment (press_hole_env) does what its protocol says.

artifacts/press_stage34_20261216/PROTOCOL.md §2. Checked here, on debugging scene 6000 (no training,
validation or test scene):
  * the observation is the documented 8 numbers, recomputed from the raw scene;
  * the reward is `hole_reward` with the spec's target and fences, nothing else;
  * the fence-free condition changes the reward's fence terms and nothing else;
  * episodes never terminate and are truncated at step 40;
  * the handoff is valid, and a cached handoff restores the fresh one.
"""

from pathlib import Path

import numpy as np
import pytest

from inverse_skills.envs import press_hole_env as phe
from inverse_skills.envs import press_primitives as prim
from inverse_skills.operators.restoration import hole_reward

SPEC = Path(__file__).resolve().parents[1] / "artifacts" / "press_stage12_20261216" / "hole_spec.json"
SEED, OTHER = 6000, 6001
DOWN, UP = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
# press straight down (the target), sideways a little, then lift away (tcp_near, a fence, breaks)
ACTIONS = [DOWN] * 6 + [np.array([0.5, -0.5, -1.0])] * 3 + [UP] * 25


@pytest.fixture(scope="module")
def envs():
    spec = phe.load_spec(SPEC)
    made = {"with_fences": phe.PressHoleEnv(spec), "fence_free": phe.PressHoleEnv(spec, fence_reward=False),
            "fresh": phe.PressHoleEnv(spec, exact_handoff=True)}
    yield made
    for env in made.values():
        env.close()


def fence_terms(env, scores):
    return sum(min(0.0, f.signed_score(scores[f.atom])) for f in env.fences)


def test_the_learning_problem_is_the_specs(envs):
    env = envs["with_fences"]
    assert str(env.target) == "pressing(socket,left)" and env.target.positive
    assert sorted(str(f) for f in env.fences) == ["grasped(peg,right)", "in_region(socket,home)", "in_socket(peg)",
                                                   "tcp_near(socket,left)"]
    assert all(f.positive for f in env.fences)
    assert [a.name for a in env._prefix] == ["grasp(peg,right)", "approach(socket,left)"]
    assert env.action_space.shape == (3,) and env.observation_space.shape == (8,)


def test_the_handoff_is_valid(envs):
    env = envs["fresh"]
    obs, info = env.reset(seed=SEED)
    s = info["scores"]
    assert info["handoff_valid"] and info["prefix_attempts"] == 1
    assert env.target.complement().robustly_holds(s[env.target.atom])          # pressing robustly false
    assert all(f.robustly_holds(s[f.atom]) for f in env.fences)                 # every fence robustly held


def test_the_observation_is_the_documented_one(envs):
    env = envs["fresh"]
    obs, _ = env.reset(seed=SEED)
    for step in range(len(ACTIONS) + 1):
        raw = env._obs
        point = prim.press_point(raw)
        force = min(float(np.min(prim.press_history(raw)[-3:])), prim.press_end(raw))
        zone = (0.02 - float(np.linalg.norm(prim.tcp(raw, "left")[:2] - point[:2]))) / 0.005
        expected = [min(zone, (force - 17.21) / 3.24), *((prim.tcp(raw, "left") - point) / 0.05), force / 20.0,
                    *((prim.socket_pos(raw) - prim.home(raw)) / 0.02)]
        assert obs.shape == (8,) and obs.dtype == np.float32
        np.testing.assert_allclose(obs, expected, rtol=1e-5, atol=1e-5)
        # the first entry is the reward's own predicate: score = (1 + tanh(margin / T)) / 2, T = 1
        score = env.scores(raw)[env.target.atom]
        assert score == pytest.approx(0.5 * (1 + np.tanh(obs[0])), abs=1e-5)
        if step < len(ACTIONS):
            obs, *_ = env.step(ACTIONS[step])


def test_the_reward_is_hole_reward(envs):
    env = envs["fresh"]
    env.reset(seed=SEED)
    for action in ACTIONS:
        _obs, reward, _term, _trunc, info = env.step(action)
        s = info["scores"]
        assert reward == hole_reward(env.target, env.fences, s)
        assert reward == pytest.approx(env.target.signed_score(s[env.target.atom]) + fence_terms(env, s))


def test_fence_free_changes_only_the_fence_terms(envs):
    a, b = envs["with_fences"], envs["fence_free"]
    assert a.fences == b.fences and a.target == b.target                       # still evaluated in both
    assert a.action_space == b.action_space and a.observation_space == b.observation_space
    obs_a, info_a = a.reset(seed=SEED)
    obs_b, info_b = b.reset(seed=SEED)
    assert np.array_equal(obs_a, obs_b) and info_a == info_b
    reached, broken = False, False
    for action in ACTIONS:
        obs_a, reward_a, term_a, trunc_a, info_a = a.step(action)
        obs_b, reward_b, term_b, trunc_b, info_b = b.step(action)
        assert np.array_equal(obs_a, obs_b)
        assert (term_a, trunc_a) == (term_b, trunc_b)
        assert info_a == info_b                                                 # scores, fences_held, physics
        s = info_a["scores"]
        assert reward_b == pytest.approx(b.target.signed_score(s[b.target.atom]))        # the target's term alone
        assert reward_a == pytest.approx(reward_b + fence_terms(a, s))
        reached |= info_a["postcondition"]
        broken |= fence_terms(a, s) < -0.5
    assert reached and broken            # the comparison covered the target reached and a fence broken


def test_episodes_are_truncated_at_40_and_never_terminate(envs):
    env = envs["with_fences"]
    env.reset(seed=SEED)
    for t in range(1, phe.MAX_STEPS + 1):
        _obs, _reward, terminated, truncated, _info = env.step(DOWN)
        assert terminated is False
        assert truncated == (t == phe.MAX_STEPS)


def test_a_cached_handoff_restores_the_fresh_one(envs):
    cached, fresh = envs["with_fences"], envs["fresh"]
    cached.reset(seed=OTHER)                                  # another scene first: nothing may carry over
    obs_c, _ = cached.reset(seed=SEED)
    obs_f, _ = fresh.reset(seed=SEED)
    u_c, u_f = cached._env.unwrapped, fresh._env.unwrapped
    np.testing.assert_allclose(obs_c, obs_f, atol=1e-4)
    for arm in prim.ARMS:
        np.testing.assert_allclose(prim.controller_target(cached._env, arm), prim.controller_target(fresh._env, arm),
                                   atol=1e-6)
        np.testing.assert_allclose(u_c.setpoint[arm], u_f.setpoint[arm], atol=1e-9)
    assert u_c.grip_cmd == u_f.grip_cmd
    assert list(u_c.press_history) == list(u_f.press_history) and u_c.press_end == u_f.press_end
    np.testing.assert_allclose(u_c.home.numpy(), u_f.home.numpy())
    # every score the reward reads after one step (contacts are recomputed by the step)
    _o, _r, _t, _tr, info_c = cached.step(DOWN)
    _o, _r, _t, _tr, info_f = fresh.step(DOWN)
    for atom in [cached.target.atom, *(f.atom for f in cached.fences)]:
        assert info_c["scores"][atom] == pytest.approx(info_f["scores"][atom], abs=1e-3)
