"""How a learned press skill acts on SocketPress-v1: the draft interface, Stage 0b.

Stage 0b asks whether random actions in this interface reach the reward with a valid preservation
contract (scripts/press_stage0b_calibrate.py, K5; press_stage0b_evaluate.py, E7). The observation
is chosen later, in Stage 3's protocol.

Action, 3 numbers in [-1, 1]: the left set-point moves by action * STEP along world x, y and z, and
is then kept within LEAD of the left TCP. In contact, the lead is the press: the arm pushes in
proportion to it, so LEAD bounds the force. The left gripper stays closed. The right arm keeps its
set-point (the set-point rule, press_primitives).

Stage 0 used one step size for all three axes (0.01 or 0.025 m) and LEAD = 20 mm. Random presses
then landed 25-45 mm off the press point, and the deepest ones dragged the socket (Stage 0 report,
§5.3-5.4). Stage 0b makes the lateral step smaller than the vertical one, and sets LEAD to the
reference press depth, so the interface cannot press harder than the reference press E2 tests.
"""

from __future__ import annotations

import numpy as np

from inverse_skills.envs import press_primitives as prim

LEAD = 0.008                      # m, CALIBRATED (Stage 0b rule 8: D_ref = 8 mm)
STEP = (0.005, 0.005, 0.025)      # m per unit action along x, y, z, CALIBRATED (Stage 0b rule 9: no candidate
                                  # reached the 20% bar; the fallback takes the highest contract rate, 6.7%)
LATERAL_CANDIDATES = (0.025, 0.010, 0.005)   # K5's lateral steps; the vertical step is always 0.025
VERTICAL_STEP = 0.025


def act(env, obs, action, step=None, lead: float | None = None):
    """One control step: the left set-point moves by the action, the right arm holds its set-point.
    `step` (one size, or one per axis) and `lead` default to the interface's STEP and LEAD."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:3], -1.0, 1.0)
    step = np.broadcast_to(np.asarray(STEP if step is None else step, dtype=np.float64), (3,))
    lead = LEAD if lead is None else lead
    setpoint = env.unwrapped.setpoint
    hand = prim.tcp(obs, "left")
    offset = setpoint["left"] + a * step - hand
    distance = float(np.linalg.norm(offset))
    if distance > lead:
        offset *= lead / distance
    setpoint["left"] = hand + offset
    return prim.step(env, obs)
