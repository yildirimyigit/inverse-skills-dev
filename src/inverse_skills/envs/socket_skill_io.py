"""What a learned socket skill observes and how it acts.

Shared by training (the hole environment) and execution (the executive), so a deployed policy sees
exactly what it was trained on. Nothing here names the skill: the observation starts with the margin
of whichever predicate the planner asked the skill to achieve.

The interface is the left arm's, the arm whose capability the library lacks (securing the socket).
The right arm holds where it was when the skill took over.

Observation, 10 numbers, all relative to the socket, so none depends on where the socket is:
  the target literal's signed margin over its temperature (positive once it holds);
  the left hand's offset from the socket's grasp point along x, y and z, in units of 5 cm;
  the left gripper's opening, in units of its 8 cm maximum;
  each left finger's pinch force on the socket, in units of 20 N;
  the socket's displacement from home along x, y and z, in units of 2 cm (the fence's half-width).

Action, 4 numbers in [-1, 1]: the left hand's motion along x, y and z, at most 2.5 cm per step
(the target lies a quarter of the controller's unit away), and its gripper command (-1 closes, +1
opens; values between set a partial grip).
"""

from __future__ import annotations

import numpy as np

from inverse_skills.envs import socket_primitives as prim

ARM = "left"
STEP = 0.025               # metres per unit action per step
_POSITION_UNIT = 0.05
_WIDTH_UNIT = 0.08
_FORCE_UNIT = 20.0
_HOME_UNIT = 0.02


def observe(obs, achieve, positive: bool = True) -> np.ndarray:
    result = achieve.evaluate(prim.obs_to_scene(obs))
    sign = 1.0 if positive else -1.0
    offset = (prim.tcp(obs, ARM) - prim.left_grasp_point(obs)) / _POSITION_UNIT
    shift = (prim.socket_pos(obs) - prim.home(obs)) / _HOME_UNIT
    force = prim.pinch(obs, ARM) / _FORCE_UNIT
    return np.array([sign * result.margin / result.temperature, *offset, prim.width(obs, ARM) / _WIDTH_UNIT,
                     *force, *shift], dtype=np.float32)


def act(env, obs, action, hold: dict):
    """One control step: the left hand moves by the action, the other hand servoes to `hold`."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
    env.unwrapped.grip_cmd[ARM] = float(a[3])
    targets = dict(hold)
    targets[ARM] = prim.tcp(obs, ARM) + a[:3] * STEP
    return prim.step_targets(env, obs, targets)


def scripted_secure(observation) -> np.ndarray:
    """The reference controller in this interface: to the grasp point, then close. It reads only
    what a policy reads: the hand's offset from the grasp point is observation[1:4]."""
    offset = np.asarray(observation[1:4], dtype=np.float64) * _POSITION_UNIT
    if np.linalg.norm(offset) > 0.003:
        move = np.clip(-offset / STEP, -1.0, 1.0) * 0.5
        return np.array([*move, 1.0], dtype=np.float32)
    return np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
