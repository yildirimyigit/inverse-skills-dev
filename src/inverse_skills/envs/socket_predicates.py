"""The predicate vocabulary for SocketPeg-v1.

  in_socket(peg)            the peg is engaged in the socket (its tip below the walls' top)
  in_region(peg,src)        the peg stands in its rack
  in_region(socket,home)    the socket is where the episode put it
  secured(socket,left)      the left hand holds the socket firmly (robot-relative)
  tcp_near(socket,left)     the left hand is at the socket, at most at the pre-grasp (robot-relative)
  tcp_near(peg,right)       the right hand is at the peg (robot-relative)
  gripper_open(left), gripper_open(right)

Everything is measured relative to the objects (the socket's grasp point and home, the peg's
axis, the rack), so the vocabulary does not change with where the socket is put.

secured(socket,left) needs physical evidence, like the drawer's handle_grasped. Its margin is the
smaller of two terms, each in units of its own temperature: how close the left hand is to the
grasp point, and the weaker of the two fingers' pinch forces on the socket. Proximity, or a touch
on one side, can never make it true. Its thresholds are set by what predicts a successful
extraction, measured in Stage 0 (scripts/socket_stage0_gate.py), not by what detects contact.

Thresholds marked PROVISIONAL are frozen only after the Stage 0 measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inverse_skills.core.scene import SceneGraph
from inverse_skills.envs.socket_env import WALL_TOP
from inverse_skills.predicates.base import Predicate, PredicateRegistry, PredicateResult

# in_socket(peg): the peg is engaged in the hole: its tip is on the socket's axis and below the
# walls' top. Not in the socket therefore means out of it, not merely unseated: a peg pulled up a
# centimetre is still in the socket (an earlier draft measured from the floor, and read it as out).
_INSERT_LATERAL = 0.005      # m of the tip's offset from the socket's axis that scores 0.5
_INSERT_LATERAL_TEMP = 0.002
_INSERT_DEPTH_TEMP = 0.004   # the depth term is 0 with the tip level with the walls' top
# in_region(peg,src): the tip stands in the rack (2 mm clearance) and down on the table.
_RACK_LATERAL = 0.006
_RACK_LATERAL_TEMP = 0.002
_RACK_HEIGHT = 0.015
_RACK_HEIGHT_TEMP = 0.005
# in_region(socket,home): as Stow's slots, a 2 cm half-width, robust within 13 mm.
_HOME_HALF = 0.02
_HOME_TEMP = 0.01
# secured(socket,left), calibrated on the Stage 0 extraction sweep (2026-12-10, 162 extractions):
# with at least 7.5 N on each finger every extraction succeeded (108/108, at every offset tried, up to
# 18 mm from the grasp point); at 2.5 N, 17/27; at a bare touch, 0/27. So a pinch scores 0.5 at 5 N and
# is robustly true from 6.0 N and robustly false at or below 4.0 N: the 2.5 N borderline is always
# false. The reach term is robustly true within 21.5 mm. (Draft values, 15 mm and 10 N, scored every
# successful grip below 7.5 N or beyond 10 mm as uncertain.)
_SECURE_REACH = 0.025        # m from the grasp point that scores 0.5
_SECURE_REACH_TEMP = 0.005
_SECURE_PINCH = 5.0          # N on the weaker finger that scores 0.5
_SECURE_PINCH_TEMP = 1.5
# tcp_near: the left hand at most at the pre-grasp (6 cm back); the right hand at the peg's grasp point.
_LEFT_NEAR = 0.08
_RIGHT_NEAR = 0.05
_NEAR_TEMP = 0.01
# gripper_open: wider than the 60 mm socket and the 20 mm peg; fully open is 80 mm.
_OPEN_WIDTH = 0.07
_OPEN_TEMP = 0.004


def _hand(scene: SceneGraph, arm: str) -> dict:
    return scene.metadata["hands"][arm]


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
class PegInRackPredicate(Predicate):
    """in_region(peg,src). Margin = min(lateral, height), each over its temperature:
    lateral = _RACK_LATERAL - the tip's horizontal offset from the rack's centre
    height = _RACK_HEIGHT - the tip's height above the table"""
    weight: float = 1.0

    @property
    def name(self) -> str:
        return "in_region"

    @property
    def args(self) -> tuple[str, ...]:
        return ("peg", "src")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        tip = np.asarray(scene.get_object("peg").metadata["bottom"])
        rack = np.asarray(scene.get_object("rack").pose.position, dtype=np.float64)
        lateral = (_RACK_LATERAL - float(np.linalg.norm(tip[:2] - rack[:2]))) / _RACK_LATERAL_TEMP
        height = (_RACK_HEIGHT - float(tip[2])) / _RACK_HEIGHT_TEMP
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
class SecuredPredicate(Predicate):
    """secured(socket,left). Margin = min(reach, pinch), each over its temperature:
    reach = _SECURE_REACH - the left hand's distance from the socket's grasp point
    pinch = the weaker left finger's pinch force on the socket - _SECURE_PINCH"""
    weight: float = 1.0
    robot_relative = True

    @property
    def name(self) -> str:
        return "secured"

    @property
    def args(self) -> tuple[str, ...]:
        return ("socket", "left")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        hand = _hand(scene, "left")
        point = np.asarray(scene.get_object("socket").metadata["grasp_point"])
        reach = (_SECURE_REACH - float(np.linalg.norm(hand["tcp"] - point))) / _SECURE_REACH_TEMP
        pinch = (float(np.min(hand["pinch"])) - _SECURE_PINCH) / _SECURE_PINCH_TEMP
        return PredicateResult(self.name, self.args, margin=min(reach, pinch), temperature=1.0)


@dataclass(frozen=True)
class HandNearPredicate(Predicate):
    """tcp_near(obj,arm). Margin = threshold - the hand's distance from the object's grasp point."""
    obj: str
    arm: str
    threshold: float
    weight: float = 1.0
    robot_relative = True

    @property
    def name(self) -> str:
        return "tcp_near"

    @property
    def args(self) -> tuple[str, ...]:
        return (self.obj, self.arm)

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        point = np.asarray(scene.get_object(self.obj).metadata["grasp_point"])
        distance = float(np.linalg.norm(_hand(scene, self.arm)["tcp"] - point))
        return PredicateResult(self.name, self.args, margin=self.threshold - distance, temperature=_NEAR_TEMP)


@dataclass(frozen=True)
class HandOpenPredicate(Predicate):
    """gripper_open(arm). Margin = the opening - _OPEN_WIDTH."""
    arm: str
    weight: float = 1.0
    robot_relative = True

    @property
    def name(self) -> str:
        return "gripper_open"

    @property
    def args(self) -> tuple[str, ...]:
        return (self.arm,)

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        return PredicateResult(self.name, self.args, margin=_hand(scene, self.arm)["width"] - _OPEN_WIDTH,
                               temperature=_OPEN_TEMP)


def registry() -> PredicateRegistry:
    """Every predicate the socket domain can talk about."""
    return PredicateRegistry([
        InSocketPredicate(),
        PegInRackPredicate(),
        SocketAtHomePredicate(),
        SecuredPredicate(),
        HandNearPredicate("socket", "left", _LEFT_NEAR),
        HandNearPredicate("peg", "right", _RIGHT_NEAR),
        HandOpenPredicate("left"),
        HandOpenPredicate("right"),
    ])
