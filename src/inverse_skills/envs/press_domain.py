"""The symbolic library for SocketPress-v1, with honest preconditions.

Honest means the model admits what the scripted primitives can and cannot do:

  * `extract(peg,right)` needs `pressing(socket,left)`: pulling the peg out of an unpressed socket
    lifts the socket with it (the clip's friction is more than the socket weighs). The primitive
    moves the right arm only; under the set-point rule (press_primitives) the left set-point stays
    where it was, so a press persists through the extraction.
  * `grasp(peg,right)` regrips the inserted peg; `extract` lifts it straight up, leaving it above
    the socket.
  * the left arm can come near the press point and withdraw; nothing in the library presses. That is
    the missing capability.

The forward skill (insert, open, rise) is demonstrated, not part of this library.

This is the model the frozen planner was checked against in the assessment
(artifacts/press_assessment_20261214/scratch/press_symbolic.py), with its atoms now read from the
registry.
"""

from __future__ import annotations

from inverse_skills.envs import press_predicates as ppr
from inverse_skills.operators.hole_planner import Action, Domain

PEG_IN = "in_socket(peg)"
ABOVE = "above(peg,socket)"
SOCKET_HOME = "in_region(socket,home)"
GRASPED = "grasped(peg,right)"
PRESSING = "pressing(socket,left)"
LEFT_NEAR = "tcp_near(socket,left)"


def _f(*atoms) -> frozenset[str]:
    return frozenset(atoms)


def library() -> list[Action]:
    return [
        # right arm
        Action("grasp(peg,right)", pre=_f(PEG_IN), pre_absent=_f(GRASPED), add=_f(GRASPED)),
        Action("extract(peg,right)", pre=_f(GRASPED, PEG_IN, PRESSING), add=_f(ABOVE), delete=_f(PEG_IN)),
        # left arm
        Action("approach(socket,left)", pre_absent=_f(LEFT_NEAR), add=_f(LEFT_NEAR)),
        Action("withdraw(left)", pre=_f(LEFT_NEAR), delete=_f(LEFT_NEAR, PRESSING)),
    ]


def scripted_press() -> Action:
    """Stage 0's scripted press as an action. Not part of the library."""
    return Action("press(socket,left)", pre=_f(LEFT_NEAR), add=_f(PRESSING))


def domain(extra_actions: list[Action] | None = None) -> Domain:
    registry = ppr.registry()
    return Domain(
        actions=library() + list(extra_actions or []),
        scored=frozenset(registry.keys()),
        robot_relative=frozenset(registry.robot_relative_keys()),
        mutex_groups=[_f(PEG_IN, ABOVE)],
        implications={PRESSING: _f(LEFT_NEAR)},
        disturbances=[],
    )
