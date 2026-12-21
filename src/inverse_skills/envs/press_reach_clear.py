"""SocketPress with a reaching handoff: experimental controller variants for the drift diagnostic
(2026-12-21; artifacts/press_home_20261218/DIAGNOSTIC.md). Not used by any trained or frozen result.

The domain's set-point rule (press_primitives): an arm that is not moving keeps its last set-point. After
the press, the left set-point can lead the hand sideways as well as downward. During extract(peg,right)
that sideways lead goes on pushing the socket (artifacts/press_home_20261218/REPORT.md §4).

The variants reset the left set-point's horizontal lead when the press hands over to extract(peg,right),
and keep its vertical target, so the hand goes on pressing down:
  clear      the lead becomes zero (x and y become the left TCP's);
  reference  the lead becomes REFERENCE_LEAD_XY, the lead the scripted reference press itself hands over
             with. Part of the lead is what holds the hand still while it presses (about 4 mm toward the
             left arm); clearing it moves the hand, and the socket with it. This variant removes only the
             lead beyond the reference press's.
They are applied at the start of extract(peg,right), the step after the press in the derived plan, so
they apply the same way after a learned press, a scripted one, or a scripted one with a drag. Nothing else
changes: the press executive, the skills, the predicates and press_reach are unchanged.
"""

from __future__ import annotations

import contextlib

import numpy as np

from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim

EXTRACT = "extract(peg,right)"

# m, world x and y: the median horizontal lead of the scripted reference press (no drag) when it hands
# over to extract, over the 20 calibration scenes 9400-9419 (calibration/shard*.json; x -0.78..0.52 mm,
# y -4.21..-3.51 mm).
REFERENCE_LEAD_XY = (-0.00004, -0.00366)


def reset_horizontal_lead(env, obs, lead_xy=(0.0, 0.0)) -> None:
    """The left set-point's x and y become the left TCP's plus `lead_xy`; its z (the press) is kept.
    No control step runs."""
    setpoint = np.asarray(env.unwrapped.setpoint["left"], dtype=np.float64)
    hand = prim.tcp(obs, "left")
    env.unwrapped.setpoint["left"] = np.array([hand[0] + lead_xy[0], hand[1] + lead_xy[1], setpoint[2]])


@contextlib.contextmanager
def bound(lead_xy=(0.0, 0.0)):
    """While inside, the executive's extract(peg,right) resets the horizontal lead to `lead_xy` first, then
    runs as before. Use inside press_reach.bound() (or press_reach_home.bound()); restored on leaving."""
    extract = pex.PRIMITIVES[EXTRACT]

    def extract_after_reset(env, obs):
        reset_horizontal_lead(env, obs, lead_xy)
        return extract(env, obs)

    pex.PRIMITIVES[EXTRACT] = extract_after_reset
    try:
        yield
    finally:
        pex.PRIMITIVES[EXTRACT] = extract
