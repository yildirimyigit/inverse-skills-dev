"""The predicate vocabulary for SocketPress-v1.

  in_socket(peg)            the peg is engaged in the socket (its tip below the walls' top)
  above(peg,socket)         the peg's tip is over the hole and clear above the walls
  in_region(socket,home)    the socket is where the episode put it
  grasped(peg,right)        the right hand holds the peg (robot-relative)
  pressing(socket,left)     the left hand presses the socket down at the press point (robot-relative)
  tcp_near(socket,left)     the left hand is at the press point, at most at the hover (robot-relative)

Everything is measured relative to the objects (the socket's press point and home, the peg's axis),
so the vocabulary does not change with where the socket is put. in_socket and in_region(socket,home)
are SocketPeg-v1's definitions, copied (this module imports nothing from SocketPeg).

grasped and pressing need physical evidence, as SocketPeg's secured did. Each margin is the smaller
of two terms in units of their own temperatures: where the hand is, and the force it applies.

pressing reads a sustained force. The environment reports the left hand's mean downward force on the
socket over each control step (an impulse lasting a few substeps counts for its share of the step)
and over the last 10 ms of the latest step. pressing takes the smallest of the last PRESS_WINDOW step
means and the latest 10 ms. So a press must have lasted that many steps, and must still be there at
the end of the step: neither a contact spike from an impact nor a hand that has just let go can make
the predicate true.

Values marked CALIBRATED were set by the Stage 0b calibration on scenes 6000-6029 only, by the rules
of artifacts/press_stage0b_20261216/PROTOCOL.md §2 (scripts/press_stage0b_calibrate.py --summarize;
calibration/values.json), and this file was frozen (its sha256 in calibration/frozen.json) before
any evaluation scene was run. Stage 0's values (on the 360 mm plate) are in commit 0a04f3c.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inverse_skills.core.scene import SceneGraph
from inverse_skills.envs.press_env import WALL_TOP
from inverse_skills.predicates.base import Predicate, PredicateRegistry, PredicateResult

# in_socket(peg), as SocketPeg-v1: the tip on the socket's axis and below the walls' top.
_INSERT_LATERAL = 0.005      # m of the tip's offset from the socket's axis that scores 0.5
_INSERT_LATERAL_TEMP = 0.002
_INSERT_DEPTH_TEMP = 0.004   # the depth term is 0 with the tip level with the walls' top
# above(peg,socket): the tip within 1 cm of the socket's axis and at least 1 cm above the walls' top.
_ABOVE_LATERAL = 0.01        # CALIBRATED (rule 7: the tip's offset is at most 4.7 mm, so the 10 mm floor)
_ABOVE_LATERAL_TEMP = 0.003
_ABOVE_CLEARANCE = 0.01
_ABOVE_HEIGHT_TEMP = 0.004
# in_region(socket,home), as SocketPeg-v1: a 2 cm half-width, robust within 13 mm.
_HOME_HALF = 0.02
_HOME_TEMP = 0.01
# grasped(peg,right): the right TCP within 15 mm of the peg's axis (between its ends), and the weaker
# finger pinching with at least 5 N (SocketPeg's secured: 0.5 at 5 N, robust from 6 N). A closed
# hand pinches with about 20 N per finger.
_GRASP_REACH = 0.015
_GRASP_REACH_TEMP = 0.004
_GRASP_PINCH = 5.0
_GRASP_PINCH_TEMP = 1.5
# pressing(socket,left): the left TCP within _PRESS_ZONE (horizontally) of the press point, and the
# sustained force (the smallest of the last PRESS_WINDOW step means) at least _PRESS_FORCE.
# Calibration on the 440 mm plate: at the press point, presses up to 14.8 N let the socket rise
# (> 1 mm), from 13.7 N up most did not; the largest failing press anywhere within 20 mm of the
# press point was 15.6 N (20 mm toward the plate's edge). Robustly true (score 0.8) at 1.25 x 15.6 =
# 19.5 N; robustly false at or below 15.0 N. Impact spikes reach 88 N for one step, 80 N over two
# and 0 N over three. A 30 mm zone was refused: 30 mm inward the left arm touched the right arm.
_PRESS_ZONE = 0.02           # CALIBRATED (rule 5: 20 mm; 30 and 40 mm refused by contact)
_PRESS_ZONE_TEMP = 0.005     # CALIBRATED (rule 5)
_PRESS_FORCE = 17.21         # N, CALIBRATED (rules 1, 3, 4)
_PRESS_FORCE_TEMP = 3.24     # N, CALIBRATED (rule 4)
PRESS_WINDOW = 3             # control steps, CALIBRATED (rule 2)
# tcp_near(socket,left): within 6 cm of the press point (the hover is 3 cm above it).
_LEFT_NEAR = 0.06
_NEAR_TEMP = 0.01


def _hand(scene: SceneGraph, arm: str) -> dict:
    return scene.metadata["hands"][arm]


def sustained_press(history, end: float) -> float:
    """The force pressing reads: the smallest of the last PRESS_WINDOW step means and of the force
    over the last 10 ms of the latest step."""
    return float(min(np.min(np.asarray(history)[-PRESS_WINDOW:]), end))


@dataclass(frozen=True)
class InSocketPredicate(Predicate):
    """Margin = min(lateral, depth), each over its temperature:
    lateral = _INSERT_LATERAL - the tip's horizontal offset from the socket's axis
    depth = how far the tip lies below the top of the socket's walls"""
    weight: float = 1.0

    @property
    def name(self) -> str:
        return "in_socket"

    @property
    def args(self) -> tuple[str, ...]:
        return ("peg",)

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        tip = np.asarray(scene.get_object("peg").metadata["bottom"])
        socket = np.asarray(scene.get_object("socket").pose.position, dtype=np.float64)
        lateral = (_INSERT_LATERAL - float(np.linalg.norm(tip[:2] - socket[:2]))) / _INSERT_LATERAL_TEMP
        depth = float(socket[2] + WALL_TOP - tip[2]) / _INSERT_DEPTH_TEMP
        return PredicateResult(self.name, self.args, margin=min(lateral, depth), temperature=1.0)


@dataclass(frozen=True)
class AbovePredicate(Predicate):
    """above(peg,socket). Margin = min(lateral, height), each over its temperature:
    lateral = _ABOVE_LATERAL - the tip's horizontal offset from the socket's axis
    height = how far the tip lies above the walls' top, less _ABOVE_CLEARANCE
    It cannot hold together with in_socket(peg): one needs the tip below the walls' top, the other
    at least _ABOVE_CLEARANCE above it."""
    weight: float = 1.0

    @property
    def name(self) -> str:
        return "above"

    @property
    def args(self) -> tuple[str, ...]:
        return ("peg", "socket")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        tip = np.asarray(scene.get_object("peg").metadata["bottom"])
        socket = np.asarray(scene.get_object("socket").pose.position, dtype=np.float64)
        lateral = (_ABOVE_LATERAL - float(np.linalg.norm(tip[:2] - socket[:2]))) / _ABOVE_LATERAL_TEMP
        height = (float(tip[2] - socket[2] - WALL_TOP) - _ABOVE_CLEARANCE) / _ABOVE_HEIGHT_TEMP
        return PredicateResult(self.name, self.args, margin=min(lateral, height), temperature=1.0)


@dataclass(frozen=True)
class SocketAtHomePredicate(Predicate):
    """in_region(socket,home). Margin = _HOME_HALF - the largest per-axis displacement from home."""
    weight: float = 1.0

    @property
    def name(self) -> str:
        return "in_region"

    @property
    def args(self) -> tuple[str, ...]:
        return ("socket", "home")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        socket = scene.get_object("socket")
        shift = np.asarray(socket.pose.position, dtype=np.float64) - np.asarray(socket.metadata["home"])
        return PredicateResult(self.name, self.args, margin=_HOME_HALF - float(np.max(np.abs(shift))),
                               temperature=_HOME_TEMP)


@dataclass(frozen=True)
class GraspedPredicate(Predicate):
    """grasped(peg,right). Margin = min(reach, pinch), each over its temperature:
    reach = _GRASP_REACH - the right TCP's distance from the peg's axis (the segment between its ends)
    pinch = the weaker right finger's pinch force on the peg - _GRASP_PINCH"""
    weight: float = 1.0
    robot_relative = True

    @property
    def name(self) -> str:
        return "grasped"

    @property
    def args(self) -> tuple[str, ...]:
        return ("peg", "right")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        hand = _hand(scene, "right")
        peg = scene.get_object("peg").metadata
        bottom, top = np.asarray(peg["bottom"]), np.asarray(peg["top"])
        axis = top - bottom
        t = float(np.clip(np.dot(hand["tcp"] - bottom, axis) / np.dot(axis, axis), 0.0, 1.0))
        distance = float(np.linalg.norm(hand["tcp"] - (bottom + t * axis)))
        reach = (_GRASP_REACH - distance) / _GRASP_REACH_TEMP
        pinch = (float(np.min(hand["pinch"])) - _GRASP_PINCH) / _GRASP_PINCH_TEMP
        return PredicateResult(self.name, self.args, margin=min(reach, pinch), temperature=1.0)


@dataclass(frozen=True)
class PressingPredicate(Predicate):
    """pressing(socket,left). Margin = min(zone, force), each over its temperature:
    zone = _PRESS_ZONE - the left TCP's horizontal distance from the press point
    force = the sustained downward force on the socket (`sustained_press`) - _PRESS_FORCE"""
    weight: float = 1.0
    robot_relative = True

    @property
    def name(self) -> str:
        return "pressing"

    @property
    def args(self) -> tuple[str, ...]:
        return ("socket", "left")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        hand = _hand(scene, "left")
        point = np.asarray(scene.get_object("socket").metadata["press_point"])
        zone = (_PRESS_ZONE - float(np.linalg.norm(hand["tcp"][:2] - point[:2]))) / _PRESS_ZONE_TEMP
        force = (sustained_press(hand["press_history"], hand["press_end"]) - _PRESS_FORCE) / _PRESS_FORCE_TEMP
        return PredicateResult(self.name, self.args, margin=min(zone, force), temperature=1.0)


@dataclass(frozen=True)
class LeftNearPredicate(Predicate):
    """tcp_near(socket,left). Margin = _LEFT_NEAR - the left TCP's distance from the press point."""
    weight: float = 1.0
    robot_relative = True

    @property
    def name(self) -> str:
        return "tcp_near"

    @property
    def args(self) -> tuple[str, ...]:
        return ("socket", "left")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        point = np.asarray(scene.get_object("socket").metadata["press_point"])
        distance = float(np.linalg.norm(_hand(scene, "left")["tcp"] - point))
        return PredicateResult(self.name, self.args, margin=_LEFT_NEAR - distance, temperature=_NEAR_TEMP)


def registry() -> PredicateRegistry:
    """Every predicate the press domain can talk about."""
    return PredicateRegistry([
        InSocketPredicate(),
        AbovePredicate(),
        SocketAtHomePredicate(),
        GraspedPredicate(),
        PressingPredicate(),
        LeftNearPredicate(),
    ])
