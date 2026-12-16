"""SocketPress-v1: an episode depends on its seed alone, and an arm keeps its set-point while the
other arm moves (the set-point rule)."""

import gymnasium as gym
import numpy as np

import inverse_skills.envs  # noqa: F401  (registers SocketPress-v1)
from inverse_skills.envs import press_primitives as prim


def make():
    return gym.make("SocketPress-v1", obs_mode="state_dict", control_mode="pd_ee_target_delta_pos", sim_backend="cpu")


def full_state(env) -> np.ndarray:
    state = env.unwrapped.get_state_dict()
    return np.concatenate([state[group][name].cpu().numpy().ravel()
                           for group in ("actors", "articulations") for name in sorted(state[group])])


def test_an_episode_does_not_depend_on_the_episode_before_it():
    env = make()
    try:
        prim.forward(env, prim.reset(env, 3))
        fresh = full_state(env)
        prim.extract(env, prim.grasp(env, prim.forward(env, prim.reset(env, 7))))   # heavy contact in between
        prim.forward(env, prim.reset(env, 3))
        again = full_state(env)
    finally:
        env.close()
    assert np.array_equal(fresh, again)


def test_a_press_outlasts_the_other_arms_motion():
    env = make()
    try:
        obs = prim.approach(env, prim.grasp(env, prim.forward(env, prim.reset(env, 3))))
        obs, touched = prim.press(env, obs, 0.008)
        left = env.unwrapped.setpoint["left"].copy()
        obs = prim.extract(env, obs)
    finally:
        env.close()
    assert touched
    assert np.array_equal(env.unwrapped.setpoint["left"], left)     # extract moved the right set-point only
    assert prim.press_history(obs)[-1] > 5.0                        # and the left hand still presses
