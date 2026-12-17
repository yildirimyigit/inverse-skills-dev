"""SocketPress with a reaching handoff: the left hand waits outside the plate (revision, 2026-12-17).

In SocketPress Stages 0-4 the library's approach(socket,left) left the left hand 5 mm above the press
point. From there the learned press was a few steps straight down, and the waiting hand itself held the
socket partly down: an extraction from the hover, with no press, met the complete goal in 26 of 50 test
scenes (artifacts/press_stage34_20261216/REPORT.md). Here approach(socket,left) stops at a waiting pose
outside the plate, and the missing skill has to move the left hand over the plate, touch it and press.

What changes, all of it in this module (the SocketPress modules stay as they were, frozen):

  * tcp_near(socket,left) means that the left hand is in the socket's working vicinity: within
    NEAR_RADIUS (20 cm) of the press point. In SocketPress it was 6 cm, at the press point and at most
    at the hover. Approved 2026-12-17.
  * approach(socket,left) moves the left hand to the waiting pose, WAIT_OFFSET from the press point.
    Its symbols do not change: it needs not tcp_near and makes tcp_near true.
  * the learned skill's interface (`act`: STEP, LEAD_XY, LEAD_Z, HOLD) and its decision budget
    (HORIZON).

What does not change:
  * the scene (press_env);
  * every other predicate (press_predicates);
  * the symbolic library and its domain (press_domain: the domain reads only the predicates' names,
    which are the same);
  * the scripted motions (press_primitives);
  * the press executive (press_executive). It runs unchanged, with this module's predicates,
    interface, approach and decision budget bound to the names it looks up (`bound`).
"""

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.predicates.base import PredicateRegistry, PredicateResult

# -- the waiting pose --------------------------------------------------------------------------------
# Relative to the press point: straight back toward the left arm, at the hover height. The plate's near
# end lies 100 mm beyond the press point (half-length 220 mm; the press point 120 mm from the peg's
# axis). Seen from above, the left arm reaches at most 45 mm from its TCP toward the plate (link6; the
# hand itself 32 mm, the fingers 11 mm), measured at the 5 mm hover on debugging scene 6000. With 20 mm
# of clearance on top, no part of the arm is over the plate: an extraction that lifts the socket cannot
# touch it (debugging scenes 8000-8004: no contact in any substep, the same lift as with the hand at rest).
WAIT_OFFSET = np.array([0.0, -0.165, prim.HOVER])

# -- tcp_near(socket,left), widened -------------------------------------------------------------------
# 20 cm: the waiting pose (167 mm) is robustly inside (at most 193 mm), the rest pose (at least 362 mm,
# where the forward skill starts and withdraw ends) robustly outside (at least 207 mm). The temperature
# is SocketPress's 10 mm.
NEAR_RADIUS = 0.20


@dataclass(frozen=True)
class VicinityPredicate(ppr.LeftNearPredicate):
    """tcp_near(socket,left): the left hand is in the socket's working vicinity.
    Margin = NEAR_RADIUS - the left TCP's distance from the press point; temperature 10 mm."""

    def evaluate(self, scene) -> PredicateResult:
        point = np.asarray(scene.get_object("socket").metadata["press_point"])
        distance = float(np.linalg.norm(scene.metadata["hands"]["left"]["tcp"] - point))
        return PredicateResult(self.name, self.args, margin=NEAR_RADIUS - distance, temperature=ppr._NEAR_TEMP)


def registry() -> PredicateRegistry:
    """SocketPress's six predicates, with tcp_near widened."""
    return PredicateRegistry([ppr.InSocketPredicate(), ppr.AbovePredicate(), ppr.SocketAtHomePredicate(),
                              ppr.GraspedPredicate(), ppr.PressingPredicate(), VicinityPredicate()])


def scores(obs) -> dict[str, float]:
    return {k: float(r.score) for k, r in registry().evaluate_all(prim.obs_to_scene(obs)).items()}


# -- the library's approach, and the scripted reference for the missing skill ---------------------------

def wait_point(obs) -> np.ndarray:
    return prim.press_point(obs) + WAIT_OFFSET


def approach(env, obs):
    """approach(socket,left): the closed left hand to the waiting pose."""
    return prim.move(env, obs, "left", wait_point(obs), steps=100, tol=0.003)


SLIDE_SCALE = 0.25        # the scripted slide: the set-point leads the hand by at most 25 mm per axis


def scripted_press(env, obs, depth: float):
    """The scripted reference: slide over the plate to HOVER above the press point, then
    press_primitives.press (down until touching, the set-point `depth` below). Returns (obs, touched)."""
    obs = prim.move(env, obs, "left", prim.hover_point(obs), steps=100, tol=0.003, scale=SLIDE_SCALE)
    return prim.press(env, obs, depth)


# -- the learned skill's interface ----------------------------------------------------------------------
# One decision: the action, 3 numbers in [-1, 1], is applied for HOLD control steps. In each, the left
# set-point moves by action * STEP along world x, y and z, and is then kept within LEAD_XY of the left
# TCP horizontally and within LEAD_Z vertically. LEAD_Z is SocketPress's 8 mm: in contact it is the
# press, so it bounds the force as before. The left gripper stays closed; the right arm keeps its
# set-point.
STEP = (0.025, 0.025, 0.010)      # m per unit action per control step, along x, y, z
LEAD_XY = 0.025
LEAD_Z = 0.008
HOLD = 5                          # control steps per decision
HORIZON = 40                      # decisions the executive gives the skill (HORIZON * HOLD control steps)


def next_setpoint(setpoint, hand, action) -> np.ndarray:
    """Where one control step puts the left set-point."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[:3], -1.0, 1.0)
    offset = np.asarray(setpoint, dtype=np.float64) + a * np.asarray(STEP) - np.asarray(hand, dtype=np.float64)
    lateral = float(np.linalg.norm(offset[:2]))
    if lateral > LEAD_XY:
        offset[:2] *= LEAD_XY / lateral
    offset[2] = float(np.clip(offset[2], -LEAD_Z, LEAD_Z))
    return np.asarray(hand, dtype=np.float64) + offset


def act(env, obs, action):
    """One decision: HOLD control steps of the same action."""
    setpoint = env.unwrapped.setpoint
    for _ in range(HOLD):
        setpoint["left"] = next_setpoint(setpoint["left"], prim.tcp(obs, "left"), action)
        obs = prim.step(env, obs)
    return obs


# -- the press executive, with this module's bindings ------------------------------------------------------

PRIMITIVES = {**pex.PRIMITIVES, "approach(socket,left)": approach}


@contextlib.contextmanager
def bound():
    """Inside this context the press executive (press_executive.py, unchanged) runs with this module's
    predicates, interface, approach and decision budget. The executive looks these up by name when it
    runs (`ppr.registry`, `skill_io.act`, `PRIMITIVES`, `run_learned`), so they are bound here and
    restored on leaving. Yields the primitives in use, so that a caller can watch one of them."""
    names = ("ppr", "skill_io", "PRIMITIVES", "run_learned")
    saved = {name: getattr(pex, name) for name in names}
    pex.ppr = SimpleNamespace(registry=registry)
    pex.skill_io = SimpleNamespace(act=act)
    pex.PRIMITIVES = dict(PRIMITIVES)
    pex.run_learned = functools.partial(saved["run_learned"], steps=HORIZON)
    try:
        yield pex.PRIMITIVES
    finally:
        for name, value in saved.items():
            setattr(pex, name, value)


def execute_plan(env, obs, steps, **kwargs):
    """press_executive.execute_plan with this module's bindings."""
    with bound():
        return pex.execute_plan(env, obs, steps, **kwargs)
