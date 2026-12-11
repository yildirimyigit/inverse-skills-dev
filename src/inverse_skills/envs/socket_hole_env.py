"""A SocketPeg hole as a gym environment, built from the planner's hole spec (as stow_hole_env).

The spec is the whole learning problem: the target literal (the reward's active term), the fences
(one-sided penalties), the handoff conditions (checked before the skill takes over) and the prefix
(the plan up to the hole, run by the executive in `reset()`). The reward is
`restoration.hole_reward`, unchanged. Episodes run a fixed horizon.

Training restores each scene's handoff from a saved simulator state, cached per seed (the forward
skill and prefix take several seconds at 500 Hz). With `exact_handoff`, used for validation and
testing, every reset runs the handoff afresh, exactly as the executive will.

A handoff is valid when every prefix step met its model and the spec's handoff conditions robustly
hold; an invalid one is re-rolled at seed + 10,000 k, at most 5 tries, as in Stow.

`fence_reward=False` is the P4 ablation's "target only" condition (artifacts/p4_ablations_20261211,
PLAN.md §B): the same `hole_reward` called with no fences, so the reward is the target's term alone.
Nothing else changes: the fences are still evaluated and reported in `info` at every step.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from inverse_skills.envs import socket_domain as sdm
from inverse_skills.envs import socket_executive as ex
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.envs import socket_skill_io as skill_io
from inverse_skills.operators.hole_planner import Action, spec_fences, spec_target
from inverse_skills.operators.literals import join, robustly_unmet
from inverse_skills.operators.restoration import hole_reward

MAX_STEPS = 40
_MAX_PREFIX_ATTEMPTS = 5


def make_scene(render_mode: str | None = None):
    return gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                    sim_backend="cpu", render_mode=render_mode)


class SocketHoleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, spec: dict, max_steps: int = MAX_STEPS, seed_pool: tuple[int, ...] = tuple(range(32)),
                 exact_handoff: bool = False, render_mode: str | None = None, fence_reward: bool = True):
        super().__init__()
        self.fence_reward = fence_reward
        self._env = make_scene(render_mode)
        self.registry = spr.registry()
        self.spec = spec
        self.target = spec_target(spec)
        self.fences = spec_fences(spec)
        self.handoff = join(spec["handoff_conditions"]["hold"], spec["handoff_conditions"]["absent"])
        self._achieve = self.registry.get(self.target.atom)
        self._prefix = [Action.from_dict(a) for a in spec["prefix"]]
        if any(a.hole_for for a in self._prefix):
            raise ValueError("the prefix contains another hole; learn that one first")
        self.domain = sdm.domain()
        self.max_steps = max_steps
        self.seed_pool = tuple(seed_pool)
        self.exact_handoff = exact_handoff
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32)
        self._obs = None
        self._hold: dict = {}
        self._steps = 0
        self._first_satisfied = None
        self._handoffs: dict[int, tuple] = {}

    # -- handoff -------------------------------------------------------------------------------------

    def _run_prefix(self, scene_seed: int):
        obs = prim.forward_insert(self._env, prim.reset(self._env, scene_seed))
        obs, report = ex.execute_plan(self._env, obs, self._prefix, domain=self.domain)
        ok = len(report.steps) == len(self._prefix) and all(s.ok for s in report.steps)
        return obs, ok

    def _valid_prefix(self, episode_seed: int):
        attempts, valid, obs = 0, False, None
        for attempt in range(_MAX_PREFIX_ATTEMPTS):
            attempts = attempt + 1
            obs, ok = self._run_prefix(episode_seed + attempt * 10_000)
            valid = ok and not robustly_unmet(self.handoff, self.scores(obs))
            if valid:
                break
        return obs, attempts, valid

    def _cached_handoff(self, episode_seed: int):
        if episode_seed not in self._handoffs:
            obs, attempts, valid = self._valid_prefix(episode_seed)
            u = self._env.unwrapped
            self._handoffs[episode_seed] = (u.get_state_dict(), u.home.clone(), u.rack_xy.clone(),
                                            dict(u.grip_cmd), attempts, valid)
        state, home, rack_xy, grip, attempts, valid = self._handoffs[episode_seed]
        u = self._env.unwrapped
        u.set_state_dict(state)
        u.home, u.rack_xy, u.grip_cmd = home.clone(), rack_xy.clone(), dict(grip)
        return u.get_obs(), attempts, valid

    # -- measures --------------------------------------------------------------------------------------

    def scores(self, obs) -> dict[str, float]:
        return {k: float(r.score) for k, r in self.registry.evaluate_all(prim.obs_to_scene(obs)).items()}

    def _observation(self, obs) -> np.ndarray:
        return skill_io.observe(obs, self._achieve, self.target.positive)

    def reward(self, scores: dict[str, float]) -> float:
        """`hole_reward`, with the spec's fences, or with none in the "target only" ablation."""
        fences = self.fences if self.fence_reward else frozenset()
        return hole_reward(self.target, fences, scores)

    # -- gym API ------------------------------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        episode_seed = int(seed) if seed is not None else int(self.np_random.choice(self.seed_pool))
        if self.exact_handoff:
            obs, attempts, valid = self._valid_prefix(episode_seed)
        else:
            obs, attempts, valid = self._cached_handoff(episode_seed)
        self._obs = obs
        self._hold = {arm: prim.tcp(obs, arm) for arm in prim.ARMS}
        self._steps, self._first_satisfied = 0, None
        scores = self.scores(obs)
        info = {"prefix_attempts": attempts, "scores": scores,
                "handoff_valid": bool(valid and not self.target.robustly_holds(scores[self.target.atom]))}
        return self._observation(obs), info

    def step(self, action):
        self._obs = skill_io.act(self._env, self._obs, action, self._hold)
        self._steps += 1
        scores = self.scores(self._obs)
        satisfied = self.target.robustly_holds(scores[self.target.atom])
        if satisfied and self._first_satisfied is None:
            self._first_satisfied = self._steps
        truncated = self._steps >= self.max_steps
        info = {"scores": scores, "postcondition": satisfied, "first_satisfied_step": self._first_satisfied,
                "fences_held": not robustly_unmet(self.fences, scores)}
        return self._observation(self._obs), self.reward(scores), False, truncated, info

    def close(self):
        self._env.close()


def load_spec(path) -> dict:
    return json.loads(Path(path).read_text())
