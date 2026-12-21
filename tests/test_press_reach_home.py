"""The tightened in_region(socket,home) (press_reach_home): only that predicate's two constants change.

  * the constants are the calibration's (artifacts/press_home_20261218/calibration/values.json);
  * the other five predicates are press_reach's;
  * robustly true up to 5.55 mm, robustly false from 11.45 mm, by the largest per-axis displacement;
  * bound() swaps press_reach.registry and the executive's bindings in, and restores them, even on an error.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from inverse_skills.core import ObjectState, Pose, RobotState, SceneGraph
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs import press_reach_home as prh
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE

ROOT = Path(__file__).resolve().parents[1]
HOME = "in_region(socket,home)"


def scene_with_socket_shift(shift) -> SceneGraph:
    home = np.array([0.0, -0.1, 0.02])
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    socket = ObjectState(name="socket", pose=Pose(position=home + np.asarray(shift, dtype=np.float64), quat_xyzw=identity),
                         metadata={"home": home})
    return SceneGraph(timestep=0, robot=RobotState(q=np.zeros(7), gripper_width=0.0), objects={"socket": socket})


def test_constants_are_the_calibrations():
    values = json.loads((ROOT / "artifacts" / "press_home_20261218" / "calibration" / "values.json").read_text())
    assert values["verdict"] == "correction"
    assert prh.HOME_HALF == pytest.approx(values["half_width_mm"] / 1000)
    assert prh.HOME_TEMP == pytest.approx(values["temperature_mm"] / 1000)


def test_only_in_region_differs_from_press_reach():
    old, new = pr.registry(), prh.registry()
    assert old.keys() == new.keys() and old.robot_relative_keys() == new.robot_relative_keys()
    for key in old.keys():
        if key != HOME:
            assert type(old.get(key)) is type(new.get(key))
    assert isinstance(new.get(HOME), type(old.get(HOME)))
    ten = scene_with_socket_shift([0.0, 0.010, 0.0])                # 10 mm: robustly home before, not now
    assert old.get(HOME).evaluate(ten).score >= ROBUST_TRUE and new.get(HOME).evaluate(ten).score < ROBUST_TRUE


@pytest.mark.parametrize("shift_mm, robust", [(0.0, "true"), (5.5, "true"), (8.5, "neither"), (11.5, "false")])
def test_robust_bounds(shift_mm, robust):
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = shift_mm / 1000
        score = prh.registry().get(HOME).evaluate(scene_with_socket_shift(shift)).score
        if robust == "true":
            assert score >= ROBUST_TRUE
        elif robust == "false":
            assert score <= ROBUST_FALSE
        else:
            assert ROBUST_FALSE < score < ROBUST_TRUE


def test_the_largest_axis_counts():
    near = prh.registry().get(HOME).evaluate(scene_with_socket_shift([0.004, 0.004, 0.004])).score
    far = prh.registry().get(HOME).evaluate(scene_with_socket_shift([0.004, 0.012, 0.0])).score
    assert near >= ROBUST_TRUE and far <= ROBUST_FALSE


def test_bound_swaps_the_registry_and_restores_it():
    before_registry = pr.registry
    before = {name: getattr(pex, name) for name in ("ppr", "skill_io", "PRIMITIVES", "run_learned")}
    with pytest.raises(RuntimeError):
        with prh.bound() as primitives:
            assert pr.registry is prh.registry and pex.ppr.registry is prh.registry
            assert pex.skill_io.act is pr.act and primitives["approach(socket,left)"] is pr.approach
            assert isinstance(pex.ppr.registry().get(HOME), prh.TightHomePredicate)
            raise RuntimeError("leave the context by an error")
    assert pr.registry is before_registry
    assert all(getattr(pex, name) is value for name, value in before.items())
