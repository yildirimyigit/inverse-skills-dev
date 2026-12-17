"""SocketPress with a reaching handoff, option B: the training-only waiting-distance curriculum.

As SocketPeg v2's start-state curriculum (socket_hole_env, `start_curriculum`), for this handoff. After the
cached handoff, the left hand slides from the waiting pose toward the hover point above the press point
and stops at

    start = g + u * (h - g)

where g is the hover point (prim.hover_point: HOVER above the press point), h is the hand at the handoff
(the waiting pose) and u is drawn uniformly from [0, p] at each training episode's reset. `set_curriculum`
sets p; the training script raises it linearly from 0 to 1, then keeps it at 1. The motion is the
scripted slide's own (press_reach.scripted_press's first part: prim.move at SLIDE_SCALE), stopped
part-way. The gripper stays closed; the right arm keeps its set-point.

A start must still meet every handoff condition robustly (pressing robustly false, every fence robustly
held). If it does not, the episode starts from the handoff itself and the fallback is recorded.

Validation, testing and execution never use it: it cannot be combined with `exact_handoff`, so they start
from the full, outside-plate handoff. Everything else is PressReachEnv's (and so PressHoleEnv's) own code:
the observation, the reward, the fence-free condition, the horizon and the records. Added to each
episode's record: `curriculum_u`, `curriculum_start_valid` and `progress` (p at the reset).
"""

from __future__ import annotations

import numpy as np

from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs.press_reach_env import PressReachEnv
from inverse_skills.operators.literals import robustly_unmet


class PressReachCurriculumEnv(PressReachEnv):

    def __init__(self, spec: dict, **kwargs):
        if kwargs.get("exact_handoff"):
            raise ValueError("the curriculum is for training only; validation and testing use the handoff")
        super().__init__(spec, **kwargs)
        self.curriculum_progress = 0.0
        self._start = (1.0, True)              # (u, the start met the handoff conditions) of the last reset
        self._fixed_u = None                   # the pre-training check sets u directly

    def set_curriculum(self, progress: float) -> None:
        self.curriculum_progress = min(1.0, max(0.0, float(progress)))

    def start_point(self, obs, u: float) -> np.ndarray:
        """g + u (h - g): g the hover point, h the hand at the handoff."""
        hover, handoff = prim.hover_point(obs), prim.tcp(obs, "left")
        return hover + u * (handoff - hover)

    def _cached_handoff(self, episode_seed: int):
        obs, attempts, valid = super()._cached_handoff(episode_seed)
        if self._fixed_u is not None:
            u = self._fixed_u
        else:
            u = float(self.np_random.uniform(0.0, self.curriculum_progress))
        moved = prim.move(self._env, obs, "left", self.start_point(obs, u), steps=100, tol=0.003, scale=pr.SLIDE_SCALE)
        if robustly_unmet(self.handoff, self.scores(moved)):
            obs, attempts, valid = super()._cached_handoff(episode_seed)      # start from the handoff itself
            self._start = (u, False)
            return obs, attempts, valid
        self._start = (u, True)
        return moved, attempts, valid

    def reset(self, seed=None, options=None):
        observation, info = super().reset(seed=seed, options=options)
        u, start_valid = self._start
        info.update(curriculum_u=u, curriculum_start_valid=start_valid)
        self.episodes[-1].update(curriculum_u=u, curriculum_start_valid=start_valid, progress=self.curriculum_progress)
        return observation, info
