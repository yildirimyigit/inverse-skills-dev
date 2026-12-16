"""A SocketPress hole as a gym environment, built from the planner's hole spec (as socket_hole_env).

The spec is the whole learning problem: the target literal (the reward's active term), the fences
(one-sided penalties), the handoff conditions (checked before the skill takes over) and the prefix
(the plan up to the hole, run by the press executive in `reset()`). The reward is
`restoration.hole_reward`, unchanged. There is no curriculum.

Observation, 8 numbers, all relative to the socket, so none depends on where the socket is:
  [0]    the target literal's signed margin over its temperature (positive once it holds; for
         pressing(socket,left) the smaller of its zone and force terms, each over its temperature)
  [1:4]  the left TCP's offset from the press point along x, y, z, in units of 5 cm
  [4]    the press force `pressing` reads (press_predicates.sustained_press), in units of 20 N
  [5:8]  the socket's displacement from home along x, y, z, in units of 2 cm (the home fence's half-width)

Action, 3 numbers in [-1, 1]: press_skill_io.act, unchanged (the left set-point moves by
action * (5, 5, 25) mm and stays within 8 mm of the left TCP; the gripper stays closed; the right arm
keeps its set-point).

Episodes run a fixed horizon of MAX_STEPS steps: `terminated` is always False and `truncated` is True
at the last step. The executive, not the environment, stops a skill at its first robust target.

Training restores each scene's handoff from a cached state (the forward skill and the prefix take
several seconds at 500 Hz). The cache keeps the simulator state, the arm controllers' targets (which
`set_state_dict` does not restore, and which pd_ee_target_delta_pos keeps between steps), each arm's
set-point and gripper command, home, and the press-force bookkeeping. With `exact_handoff`, used for
validation and testing, every reset runs the forward skill and the prefix afresh, as the executive will.

A handoff is valid when every prefix step met its model and the spec's handoff conditions robustly
hold; an invalid one is re-rolled at seed + 10,000 k, at most 5 tries, as in SocketPeg.

`fence_reward=False` is the fence-free condition: the same `hole_reward` called with no fences, so the
reward is the target's term alone. Nothing else changes: the fences are still evaluated and reported
in `info` at every step.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import inverse_skills.envs  # noqa: F401  (registers SocketPress-v1)
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_skill_io as skill_io
from inverse_skills.operators.hole_planner import Action, spec_fences, spec_target
from inverse_skills.operators.literals import Literal, join, robustly_unmet
from inverse_skills.operators.restoration import hole_reward

MAX_STEPS = 40
_MAX_PREFIX_ATTEMPTS = 5
_RE_ROLL = 10_000
_POSITION_UNIT = 0.05
_FORCE_UNIT = 20.0
_HOME_UNIT = 0.02


def make_scene(render_mode: str | None = None, env_id: str = "SocketPress-v1"):
    return gym.make(env_id, obs_mode="state_dict", control_mode=prim.CONTROL_MODE, sim_backend="cpu",
                    render_mode=render_mode)


def observe(obs, target: Literal) -> np.ndarray:
    """The skill's observation (the module docstring). Shared by training and execution."""
    result = ppr.registry().get(target.atom).evaluate(prim.obs_to_scene(obs))
    sign = 1.0 if target.positive else -1.0
    offset = (prim.tcp(obs, "left") - prim.press_point(obs)) / _POSITION_UNIT
    force = ppr.sustained_press(prim.press_history(obs), prim.press_end(obs)) / _FORCE_UNIT
    shift = (prim.socket_pos(obs) - prim.home(obs)) / _HOME_UNIT
    return np.array([sign * result.margin / result.temperature, *offset, force, *shift], dtype=np.float32)


def policy_for(model, target: Literal):
    """A trained SAC model as the executive's policy: raw observation -> action."""
    return lambda obs: model.predict(observe(obs, target), deterministic=True)[0]


def scripted_press_down(observation) -> np.ndarray:
    """The scripted reference in this interface: straight down (Stage 0b-0c's stand-in). It reads nothing."""
    return np.array([0.0, 0.0, -1.0], dtype=np.float32)


class PressHoleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, spec: dict, max_steps: int = MAX_STEPS, seed_pool: tuple[int, ...] = (),
                 exact_handoff: bool = False, fence_reward: bool = True, render_mode: str | None = None):
        super().__init__()
        self.fence_reward = fence_reward
        self.episodes: list[dict] = []          # one record per episode
        self._env = make_scene(render_mode)
        self.registry = ppr.registry()
        self.spec = spec
        self.target = spec_target(spec)
        self.fences = spec_fences(spec)
        self.handoff = join(spec["handoff_conditions"]["hold"], spec["handoff_conditions"]["absent"])
        self._prefix = [Action.from_dict(a) for a in spec["prefix"]]
        if any(a.hole_for for a in self._prefix):
            raise ValueError("the prefix contains another hole; learn that one first")
        self.domain = pdm.domain()
        self.max_steps = max_steps
        self.seed_pool = tuple(seed_pool)
        self.exact_handoff = exact_handoff
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        self._obs = None
        self._steps = 0
        self._first_satisfied = None
        self._handoffs: dict[int, tuple] = {}

    # -- handoff -------------------------------------------------------------------------------------

    def _run_prefix(self, scene_seed: int):
        obs = prim.forward(self._env, prim.reset(self._env, scene_seed))
        obs, report = pex.execute_plan(self._env, obs, self._prefix, domain=self.domain)
        ok = len(report.steps) == len(self._prefix) and all(s.ok for s in report.steps)
        return obs, ok

    def _valid_prefix(self, episode_seed: int):
        attempts, valid, obs = 0, False, None
        for attempt in range(_MAX_PREFIX_ATTEMPTS):
            attempts = attempt + 1
            obs, ok = self._run_prefix(episode_seed + attempt * _RE_ROLL)
            valid = ok and not robustly_unmet(self.handoff, self.scores(obs))
            if valid:
                break
        return obs, attempts, valid

    def _cached_handoff(self, episode_seed: int):
        u = self._env.unwrapped
        if episode_seed not in self._handoffs:
            _, attempts, valid = self._valid_prefix(episode_seed)
            self._handoffs[episode_seed] = (
                copy.deepcopy(u.get_state_dict()), u.home.clone(), dict(u.grip_cmd), {a: p.copy() for a, p in u.setpoint.items()},
                list(u.press_history), u.press_end, list(u.press_substeps), u._press_impulse, attempts, valid)
        state, home, grip, setpoint, history, end, substeps, impulse, attempts, valid = self._handoffs[episode_seed]
        state = copy.deepcopy(state)                            # the cache is never aliased by the sim
        u.set_state_dict(state)
        u.agent.set_controller_state(state["controller"])      # set_state_dict leaves the controllers' targets
        u.home, u.grip_cmd = home.clone(), dict(grip)
        u.setpoint = {a: p.copy() for a, p in setpoint.items()}
        u.press_history.clear()
        u.press_history.extend(history)
        u.press_end, u.press_substeps, u._press_impulse = end, list(substeps), impulse
        return u.get_obs(), attempts, valid

    # -- measures --------------------------------------------------------------------------------------

    def scores(self, obs) -> dict[str, float]:
        return {k: float(r.score) for k, r in self.registry.evaluate_all(prim.obs_to_scene(obs)).items()}

    def reward(self, scores: dict[str, float]) -> float:
        """`hole_reward`, with the spec's fences, or with none in the fence-free condition."""
        fences = self.fences if self.fence_reward else frozenset()
        return hole_reward(self.target, fences, scores)

    @staticmethod
    def physics(obs) -> dict:
        shift = (prim.socket_pos(obs) - prim.home(obs)) * 1000
        return {"socket_shift_mm": float(np.abs(shift).max()), "socket_rise_mm": float(shift[2]),
                "press_force_n": ppr.sustained_press(prim.press_history(obs), prim.press_end(obs)),
                "hand_offset_mm": float(np.linalg.norm((prim.tcp(obs, "left") - prim.press_point(obs))[:2]) * 1000)}

    # -- gym API ------------------------------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        episode_seed = int(seed) if seed is not None else int(self.np_random.choice(self.seed_pool))
        if self.exact_handoff:
            obs, attempts, valid = self._valid_prefix(episode_seed)
        else:
            obs, attempts, valid = self._cached_handoff(episode_seed)
        self._obs = obs
        self._steps, self._first_satisfied = 0, None
        scores = self.scores(obs)
        info = {"prefix_attempts": attempts, "scores": scores,
                "handoff_valid": bool(valid and not self.target.robustly_holds(scores[self.target.atom])),
                "physics": self.physics(obs)}
        self.episodes.append({"seed": episode_seed, "first_satisfied_step": None, "fence_broken_steps": 0,
                              "fence_penalty_steps": 0, "max_socket_shift_mm": 0.0, "steps": 0})
        return observe(obs, self.target), info

    def step(self, action):
        self._obs = skill_io.act(self._env, self._obs, action)
        self._steps += 1
        scores = self.scores(self._obs)
        satisfied = self.target.robustly_holds(scores[self.target.atom])
        if satisfied and self._first_satisfied is None:
            self._first_satisfied = self._steps
        truncated = self._steps >= self.max_steps
        physics = self.physics(self._obs)
        info = {"scores": scores, "postcondition": satisfied, "first_satisfied_step": self._first_satisfied,
                "fences_held": not robustly_unmet(self.fences, scores), "physics": physics}
        record = self.episodes[-1]
        record["steps"] = self._steps
        record["first_satisfied_step"] = self._first_satisfied
        record["fence_broken_steps"] += any(f.complement().robustly_holds(scores[f.atom]) for f in self.fences)
        # the steps where a fence term is not zero, the only steps where the two reward conditions differ
        record["fence_penalty_steps"] += any(f.signed_score(scores[f.atom]) < 0.0 for f in self.fences)
        record["max_socket_shift_mm"] = max(record["max_socket_shift_mm"], physics["socket_shift_mm"])
        return observe(self._obs, self.target), self.reward(scores), False, truncated, info

    def close(self):
        self._env.close()


def load_spec(path) -> dict:
    return json.loads(Path(path).read_text())
