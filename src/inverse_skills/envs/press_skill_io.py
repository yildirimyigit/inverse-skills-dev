"""How a learned press skill acts on SocketPress-v1: the Stage 0 draft.

Stage 0 asks whether random actions in this interface reach the reward (scripts/press_stage0_evaluate.py,
part E7). The step size and the observation are fixed later, in Stage 3's protocol: nothing here is
frozen.

Action, 3 numbers in [-1, 1]: the left set-point moves by action * step along world x, y and z, and
is then kept within LEAD of the left TCP. In contact, the lead is the press: the arm pushes in
proportion to it, so LEAD bounds the force. The left gripper stays closed. The right arm keeps its
set-point (the set-point rule, press_primitives).
"""

from __future__ import annotations

import numpy as np

from inverse_skills.envs import press_primitives as prim

LEAD = 0.02               # m: the furthest the left set-point may lie from the left TCP
STEPS = (0.01, 0.025)     # m per unit action: the two step sizes Stage 0 tries (SocketPeg's was 0.025)


def act(env, obs, action, step: float):
    """One control step: the left set-point moves by the action, the right arm holds its set-point."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:3], -1.0, 1.0)
    setpoint = env.unwrapped.setpoint
    hand = prim.tcp(obs, "left")
    lead = setpoint["left"] + a * step - hand
    distance = float(np.linalg.norm(lead))
    if distance > LEAD:
        lead *= LEAD / distance
    setpoint["left"] = hand + lead
    return prim.step(env, obs)
