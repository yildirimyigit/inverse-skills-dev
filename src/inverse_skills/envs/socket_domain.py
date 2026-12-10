"""The symbolic library for SocketPeg-v1, with honest preconditions.

Honest means the model admits what the scripted primitives can and cannot do:

  * `extract(peg,right)` needs `secured(socket,left)`: pulling the peg out of an unsecured socket
    lifts the socket with it (the spring clip's friction is more than the socket weighs). The
    primitive holds the left hand where it is throughout, so a securing grip persists.
  * `pick(peg,right)` takes the peg from its rack only, not out of the socket.
  * the left arm can reach the socket and let go of it; nothing in the library secures it. That is
    the missing capability.
  * `insert` and `place` end with the right hand open at the peg; `retreat(right)` leaves.

`holding(peg,right)` is bookkeeping, as holding() in Stow: unscored, false at the start, changed only
by the modelled transitions.

This is the model of the feasibility study (artifacts/feasibility_20261209/bimanual/symbolic.py),
with its scored atoms now read from the registry.
"""

from __future__ import annotations

import json
from pathlib import Path

from inverse_skills.envs import socket_predicates as spr
from inverse_skills.operators.hole_planner import Action, Domain

PEG_IN = "in_socket(peg)"
PEG_SRC = "in_region(peg,src)"
SOCKET_HOME = "in_region(socket,home)"
SECURED = "secured(socket,left)"
LEFT_NEAR = "tcp_near(socket,left)"
RIGHT_NEAR = "tcp_near(peg,right)"
OPEN_R, OPEN_L = "gripper_open(right)", "gripper_open(left)"
HOLDING = "holding(peg,right)"


def _f(*atoms) -> frozenset[str]:
    return frozenset(atoms)


def library() -> list[Action]:
    return [
        # right arm
        Action("pick(peg,right)", pre_absent=_f(PEG_IN, HOLDING),
               add=_f(HOLDING, RIGHT_NEAR), delete=_f(OPEN_R, PEG_SRC)),
        Action("extract(peg,right)", pre=_f(PEG_IN, SECURED), pre_absent=_f(HOLDING),
               add=_f(HOLDING, RIGHT_NEAR), delete=_f(PEG_IN, OPEN_R)),
        Action("place(peg,src,right)", pre=_f(HOLDING), add=_f(PEG_SRC, OPEN_R), delete=_f(HOLDING)),
        Action("insert(peg,right)", pre=_f(HOLDING, SOCKET_HOME), add=_f(PEG_IN, OPEN_R), delete=_f(HOLDING)),
        Action("retreat(right)", pre=_f(OPEN_R), pre_absent=_f(HOLDING), delete=_f(RIGHT_NEAR)),
        # left arm
        Action("approach(socket,left)", pre=_f(OPEN_L), pre_absent=_f(SECURED), add=_f(LEFT_NEAR)),
        Action("retreat(left)", pre=_f(OPEN_L), pre_absent=_f(SECURED), delete=_f(LEFT_NEAR)),
        Action("release(socket,left)", pre=_f(SECURED), add=_f(OPEN_L), delete=_f(SECURED, LEFT_NEAR)),
    ]


def scripted_secure() -> Action:
    """Stage 0's scripted securing grasp as an action. Not part of the library; it exists only for
    the ablation that adds it."""
    return Action("grasp(socket,left)", pre=_f(LEFT_NEAR, OPEN_L), add=_f(SECURED))


def domain(extra_actions: list[Action] | None = None) -> Domain:
    registry = spr.registry()
    return Domain(
        actions=library() + list(extra_actions or []),
        scored=frozenset(registry.keys()),
        robot_relative=frozenset(registry.robot_relative_keys()),
        mutex_groups=[_f(PEG_IN, PEG_SRC), _f(SECURED, OPEN_L)],
        implications={},
        disturbances=[],
    )


def goal_from_operator(path: str | Path) -> tuple[set[str], set[str]]:
    """Positive and negative goal literals from an extracted operator's inverse target."""
    terms = json.loads(Path(path).read_text())["operator"]["inverse_target_terms"]
    positive = {t["key"] for t in terms if t["polarity"] == "positive"}
    negative = {t["key"] for t in terms if t["polarity"] == "negative"}
    return positive, negative
