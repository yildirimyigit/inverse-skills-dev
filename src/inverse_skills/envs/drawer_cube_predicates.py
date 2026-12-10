"""The vocabulary for SlidingDrawerCube-v1: the Drawer registry, unchanged, plus two cube predicates.

  in_region(cube,src)   the cube rests on the table within 2 cm of its source
  in_drawer(cube)       the cube is inside the drawer box, measured in the drawer's own frame, so it
                        stays true while the drawer slides with the cube in it

Both are relative to objects (the source, the drawer), as every predicate in this project.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from inverse_skills.core.scene import SceneGraph
from inverse_skills.envs import drawer_env as geo
from inverse_skills.envs import drawer_predicates as dp
from inverse_skills.envs.drawer_cube_env import CUBE_HALF
from inverse_skills.predicates.base import Predicate, PredicateRegistry, PredicateResult

# in_region(cube,src): as Stow's slots, a 2 cm half-width, robust within 13 mm; and resting on the
# table (the cube's centre at most 1.5 cm above its resting height).
_SRC_HALF = 0.02
_SRC_TEMP = 0.01
_ON_TABLE_Z = CUBE_HALF + 0.015
# in_drawer(cube): the cube's centre inside the drawer box's interior (in the drawer's frame): between
# the front panel and the back, between the sides, and at most 2 cm above resting on the floor (a lifted
# cube is out). A cube resting against a wall has its centre half a cube inside, so it is robustly in.
# (A first version kept the cube's half-size clear of the walls; the scene's smoke test showed the cube
# sliding against the front panel while the drawer is pushed, which that version scored 0.5.)
_FLOOR_TOP = geo.WALL + geo.CLEARANCE + geo.BOX_WALL
_BOX_X = (geo.FRONT_THICKNESS, geo.CABINET_DEPTH - geo.CLEARANCE - geo.BOX_WALL)
_BOX_Y = geo.CABINET_HALF_WIDTH - geo.CLEARANCE - geo.BOX_WALL
_BOX_TOP_Z = _FLOOR_TOP + 2 * CUBE_HALF
_DRAWER_TEMP = 0.01


@dataclass(frozen=True)
class CubeAtSourcePredicate(Predicate):
    """Margin = min(_SRC_HALF - the largest horizontal offset from the source, _ON_TABLE_Z - height),
    over _SRC_TEMP."""
    weight: float = 1.0

    @property
    def name(self) -> str:
        return "in_region"

    @property
    def args(self) -> tuple[str, ...]:
        return ("cube", "src")

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        cube = np.asarray(scene.get_object("cube").pose.position, dtype=np.float64)
        src = np.asarray(scene.get_object("src").pose.position, dtype=np.float64)
        margin = min(_SRC_HALF - float(np.max(np.abs(cube[:2] - src[:2]))), _ON_TABLE_Z - float(cube[2]))
        return PredicateResult(self.name, self.args, margin=margin, temperature=_SRC_TEMP)


@dataclass(frozen=True)
class CubeInDrawerPredicate(Predicate):
    """Margin = the smallest clearance of the cube's centre inside the drawer box's interior (front panel,
    back, sides, floor, and the height limit), in the drawer's frame, over _DRAWER_TEMP."""
    weight: float = 1.0

    @property
    def name(self) -> str:
        return "in_drawer"

    @property
    def args(self) -> tuple[str, ...]:
        return ("cube",)

    def evaluate(self, scene: SceneGraph) -> PredicateResult:
        cube = np.asarray(scene.get_object("cube").pose.position, dtype=np.float64)
        drawer = np.asarray(scene.get_object("drawer").pose.position, dtype=np.float64)
        x, y, z = cube - drawer
        margin = min(x - _BOX_X[0], _BOX_X[1] - x, _BOX_Y - abs(y), _BOX_TOP_Z - z, z - _FLOOR_TOP)
        return PredicateResult(self.name, self.args, margin=float(margin), temperature=_DRAWER_TEMP)


def registry() -> PredicateRegistry:
    """The Drawer's predicates, unchanged, and the cube's two."""
    drawer = dp.registry()
    return PredicateRegistry([*(drawer.get(k) for k in drawer.keys()), CubeAtSourcePredicate(), CubeInDrawerPredicate()])
