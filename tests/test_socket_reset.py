"""SocketPeg: an episode depends on its seed alone, not on the episodes run before it.

Before the fix (BIMANUAL_DRAFT §3.9) the state right after the reset was already identical, but the
same insertion then ended up to 9 mm apart, because the contact solver's caches carried over. So the
test compares the state both after the reset and after a contact-rich motion.
"""

import gymnasium as gym
import numpy as np

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_primitives as prim


def full_state(env) -> np.ndarray:
    state = env.unwrapped.get_state_dict()
    return np.concatenate([state[group][name].cpu().numpy().ravel()
                           for group in ("actors", "articulations") for name in sorted(state[group])])


def test_an_episode_does_not_depend_on_the_episode_before_it():
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    try:
        obs = prim.reset(env, 3)
        fresh_start = full_state(env)
        prim.forward_insert(env, obs)
        fresh_inserted = full_state(env)

        # Another scene in between, with heavy contact: insert the peg, then pull it out unsecured.
        prim.extract(env, prim.forward_insert(env, prim.reset(env, 7)))

        obs = prim.reset(env, 3)
        again_start = full_state(env)
        prim.forward_insert(env, obs)
        again_inserted = full_state(env)
    finally:
        env.close()
    assert np.array_equal(fresh_start, again_start)
    assert np.array_equal(fresh_inserted, again_inserted)
