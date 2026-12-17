"""SocketPress with a reaching handoff (press_reach): the revision changes only what it says it changes.

  * tcp_near is widened to 20 cm; the other five predicates are SocketPress's;
  * the interface's set-point rule (lateral and vertical leads);
  * the executive's bindings are swapped in and restored, and the executive's own file is unchanged,
    as is every file SocketPress Stages 3-4 froze;
  * on debugging scene 8000 (used by no stage): approach ends at the waiting pose, with tcp_near robustly
    true, pressing robustly false and the whole left arm outside the plate's footprint.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from inverse_skills.core import ObjectState, Pose, RobotState, SceneGraph
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_reach as pr
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE

ROOT = Path(__file__).resolve().parents[1]
NEAR = "tcp_near(socket,left)"


def scene_with_left_tcp(offset) -> SceneGraph:
    point = np.array([0.0, -0.1, 0.02])
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    return SceneGraph(timestep=0, robot=RobotState(q=np.zeros(7), gripper_width=0.0),
                      objects={"socket": ObjectState(name="socket", pose=Pose(position=np.zeros(3), quat_xyzw=identity),
                                                     metadata={"press_point": point})},
                      metadata={"hands": {"left": {"tcp": point + np.asarray(offset, dtype=np.float64)}}})


@pytest.mark.parametrize("distance, robust", [(0.167, "true"), (0.193, "true"), (0.207, "false"), (0.362, "false")])
def test_tcp_near_is_widened_to_20_cm(distance, robust):
    score = pr.registry().get(NEAR).evaluate(scene_with_left_tcp([0.0, -distance, 0.0])).score
    assert (score >= ROBUST_TRUE) if robust == "true" else (score <= ROBUST_FALSE)


def test_only_tcp_near_differs_from_socketpress():
    old, new = ppr.registry(), pr.registry()
    assert old.keys() == new.keys() and old.robot_relative_keys() == new.robot_relative_keys()
    for key in old.keys():
        if key != NEAR:
            assert type(old.get(key)) is type(new.get(key))
    far = scene_with_left_tcp([0.0, -0.1, 0.0])               # 10 cm: out of SocketPress's 6 cm, in the 20 cm
    assert old.get(NEAR).evaluate(far).score <= ROBUST_FALSE and new.get(NEAR).evaluate(far).score >= ROBUST_TRUE


def test_set_point_leads():
    hand = np.zeros(3)
    sideways = pr.next_setpoint(hand, hand, [1.0, 1.0, 0.0])          # 25 mm along x and y: clamped to 25 mm
    assert np.isclose(np.linalg.norm(sideways[:2]), pr.LEAD_XY) and sideways[2] == 0.0
    down = pr.next_setpoint(hand, hand, [0.0, 0.0, -1.0])             # 10 mm down: clamped to 8 mm
    assert np.allclose(down, [0.0, 0.0, -pr.LEAD_Z])
    small = pr.next_setpoint(hand, hand, [0.2, 0.0, -0.5])            # inside both leads: unchanged
    assert np.allclose(small, [0.2 * pr.STEP[0], 0.0, -0.5 * pr.STEP[2]])


def test_bound_swaps_the_executive_bindings_and_restores_them():
    before = {name: getattr(pex, name) for name in ("ppr", "skill_io", "PRIMITIVES", "run_learned")}
    with pytest.raises(RuntimeError):
        with pr.bound() as primitives:
            assert pex.ppr.registry is pr.registry and pex.skill_io.act is pr.act
            assert primitives["approach(socket,left)"] is pr.approach
            assert {k: v for k, v in primitives.items() if k != "approach(socket,left)"} == \
                {k: v for k, v in before["PRIMITIVES"].items() if k != "approach(socket,left)"}
            assert pex.run_learned.func is before["run_learned"] and pex.run_learned.keywords == {"steps": pr.HORIZON}
            raise RuntimeError("leave the context by an error")
    assert all(getattr(pex, name) is value for name, value in before.items())


def test_socketpress_files_are_unchanged():
    frozen = json.loads((ROOT / "artifacts" / "press_stage34_20261216" / "frozen.json").read_text())["files"]
    changed = [name for name, digest in frozen.items() if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    assert not changed


def test_approach_ends_at_the_waiting_pose():
    from mani_skill.utils.geometry.trimesh_utils import get_component_mesh

    from inverse_skills.envs import press_hole_env as phe
    from inverse_skills.envs import press_primitives as prim

    env = phe.make_scene()
    try:
        obs = pr.approach(env, prim.grasp(env, prim.forward(env, prim.reset(env, 8000))))
        s = pr.scores(obs)
        assert s[NEAR] >= ROBUST_TRUE and s["pressing(socket,left)"] <= ROBUST_FALSE
        assert np.linalg.norm(prim.tcp(obs, "left") - pr.wait_point(obs)) < 0.004
        u = env.unwrapped
        plate_lo, plate_hi = get_component_mesh(u.socket_body._objs[0], to_world_frame=True).bounds
        for link in u.left_agent.robot.links:
            mesh = get_component_mesh(link._objs[0], to_world_frame=True)
            if mesh is None:
                continue
            lo, hi = mesh.bounds
            gap = max(plate_lo[0] - hi[0], lo[0] - plate_hi[0], plate_lo[1] - hi[1], lo[1] - plate_hi[1])
            assert gap > 0.010, f"{link.name} is within 10 mm of the plate's footprint"
    finally:
        env.close()
