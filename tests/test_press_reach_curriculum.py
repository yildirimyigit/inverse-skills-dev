"""Option B's training-only curriculum (press_reach_curriculum) does what its protocol says.

artifacts/press_reach_train_20261217/PROTOCOL_B.md §1. On debugging scene 8000 (no training, validation or
test scene):
  * it cannot be combined with the fresh handoff that validation and testing use;
  * u = 0 starts at the hover point above the press point, u = 1 at the waiting pose, u = 0.5 halfway,
    each meeting every handoff condition robustly;
  * u is drawn from [0, p] (p = 0 always gives u = 0), anew at each reset without a seed, as in training;
  * the reward is still hole_reward with the spec's target and fences, and the fence-free condition still
    differs only in the fence terms.
"""

from pathlib import Path

import numpy as np
import pytest

from inverse_skills.envs import press_hole_env as phe
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs import press_reach_curriculum as prc
from inverse_skills.envs import press_reach_env as pre
from inverse_skills.operators.restoration import hole_reward

SPEC = Path(__file__).resolve().parents[1] / "artifacts" / "press_reach_20261217" / "stage12" / "hole_spec.json"
SEED = 8000


@pytest.fixture(scope="module")
def env():
    made = prc.PressReachCurriculumEnv(phe.load_spec(SPEC), seed_pool=(SEED,))
    yield made
    made.close()


def test_not_for_validation_or_testing():
    with pytest.raises(ValueError):
        prc.PressReachCurriculumEnv(phe.load_spec(SPEC), exact_handoff=True)


@pytest.mark.parametrize("u", [0.0, 0.5, 1.0])
def test_the_start_is_on_the_segment_and_meets_the_handoff(env, u):
    env._fixed_u = u
    try:
        obs, info = env.reset(seed=SEED)
    finally:
        env._fixed_u = None
    raw = env._obs
    hover = prim.hover_point(raw)
    expected = hover + u * (pr.WAIT_OFFSET - [0.0, 0.0, prim.HOVER])      # the waiting pose: 165 mm back, same height
    assert info["curriculum_u"] == u and info["curriculum_start_valid"] and info["handoff_valid"]
    np.testing.assert_allclose(prim.tcp(raw, "left"), expected, atol=0.005)
    s = info["scores"]
    assert env.target.complement().robustly_holds(s[env.target.atom])
    assert all(f.robustly_holds(s[f.atom]) for f in env.fences)
    assert env.episodes[-1]["curriculum_u"] == u


def test_u_is_drawn_from_zero_to_p(env):
    env.set_curriculum(0.0)
    _obs, info = env.reset(seed=SEED)
    assert info["curriculum_u"] == 0.0
    env.set_curriculum(0.3)
    us = [env.reset()[1]["curriculum_u"] for _ in range(4)]          # as in training: no seed after the first reset
    assert all(0.0 <= u <= 0.3 for u in us) and len(set(us)) == 4
    env.set_curriculum(7.0)
    assert env.curriculum_progress == 1.0


def test_the_reward_is_unchanged(env):
    env.set_curriculum(0.0)
    obs, _ = env.reset(seed=SEED)
    for _ in range(6):
        obs, reward, _t, _tr, info = env.step(pre.scripted_stand_in(obs))
        assert reward == hole_reward(env.target, env.fences, info["scores"])
    assert env.episodes[-1]["contract_at_first_target"] is True      # from the hover, the stand-in presses at once
