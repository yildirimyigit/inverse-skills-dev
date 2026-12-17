"""SocketPress with a reaching handoff: the training environment for HOLE[pressing(socket,left)].

This is PressHoleEnv (press_hole_env.py, frozen with SocketPress Stages 3-4) with press_reach's bindings:
  * the predicates are press_reach.registry(), so tcp_near(socket,left) is the 20 cm vicinity, in the
    fences, the reward and the handoff check alike;
  * the prefix (grasp, approach) runs in the press executive with press_reach's bindings, so approach ends
    at the waiting pose outside the plate;
  * one environment step is one decision, press_reach.act: the action held for HOLD control steps;
  * an episode is press_reach.HORIZON decisions.

Everything else runs PressHoleEnv's own code, unchanged:
  * the observation (8 numbers: the target's margin over its temperature, the left TCP minus the press
    point, the press force, the socket minus home);
  * the reward, restoration.hole_reward with the spec's target and fences; the fence-free condition
    calls it with no fences;
  * the handoff check, its re-rolls and the handoff cache;
  * the per-episode records.

Two entries are added to each episode's record, for the training script's records and futility rule:
  * `contract_at_first_target`: at the first decision where the target robustly holds, does every fence
    robustly hold too? None if the target is never reached;
  * `return`: the sum of the episode's rewards.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np

from inverse_skills.envs import press_hole_env as phe
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr


@contextlib.contextmanager
def _one_decision():
    """PressHoleEnv.step calls `skill_io.act` (one control step) by name; here it calls press_reach.act
    (one decision) instead. Restored on leaving."""
    saved = phe.skill_io
    phe.skill_io = SimpleNamespace(act=pr.act)
    try:
        yield
    finally:
        phe.skill_io = saved


class PressReachEnv(phe.PressHoleEnv):

    def __init__(self, spec: dict, **kwargs):
        kwargs.setdefault("max_steps", pr.HORIZON)
        super().__init__(spec, **kwargs)
        self.registry = pr.registry()

    def _run_prefix(self, scene_seed: int):
        with pr.bound():
            return super()._run_prefix(scene_seed)

    def reset(self, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        self.episodes[-1].update({"contract_at_first_target": None, "return": 0.0})
        return observation, info

    def step(self, action):
        with _one_decision():
            observation, reward, terminated, truncated, info = super().step(action)
        record = self.episodes[-1]
        record["return"] += reward
        if info["first_satisfied_step"] == self._steps:          # the target has just robustly held, for the first time
            record["contract_at_first_target"] = all(f.robustly_holds(info["scores"][f.atom]) for f in self.fences)
        return observation, reward, terminated, truncated, info


def scripted_stand_in(observation) -> np.ndarray:
    """The scripted reference in the learned skill's interface (the feasibility study's stand-in): toward
    the press point at the hover height, then straight down once within 5 mm of it. It reads the true
    offset from the observation (entries 1-3)."""
    offset = np.asarray(observation[1:4], dtype=np.float64) * phe._POSITION_UNIT
    per_decision = np.asarray(pr.STEP) * pr.HOLD
    action = np.clip(-offset / per_decision, -1.0, 1.0)
    if np.linalg.norm(offset[:2]) < 0.005:
        action[2] = -1.0
    else:
        action[2] = float(np.clip((prim.HOVER - offset[2]) / per_decision[2], -1.0, 1.0))
    return action.astype(np.float32)
