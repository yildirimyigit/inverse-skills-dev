"""Scripted motions for SlidingDrawerCube-v1 (P3, S2), and its observation -> SceneGraph adapter.

The Drawer's own primitives (approach_handle, pull_open, push_close, test_grasp, go_home) are used
unchanged, from drawer_primitives. Added here: picking the cube up wherever it is, and placing it at
its source or in the drawer. The fingers close along y, as for the handle; the drawer's side walls are
6 cm high, so a top-down pick of the 4 cm cube keeps the hand above them.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from inverse_skills.core import ObjectState, Pose
from inverse_skills.envs import drawer_cube_env as geo
from inverse_skills.envs import drawer_primitives as dprim
from inverse_skills.envs import motion
from inverse_skills.envs.motion import step_in_place, step_toward

TRAVEL_Z = dprim.TRAVEL_Z
_IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def make_env(max_episode_steps: int = 3000, render_mode: str | None = None):
    return gym.make("SlidingDrawerCube-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                    render_mode=render_mode, max_episode_steps=max_episode_steps)


def cube_pos(obs) -> np.ndarray:
    return obs["extra"]["cube_pose"].squeeze()[:3].cpu().numpy().astype(np.float64)


def src_xy(obs) -> np.ndarray:
    return obs["extra"]["src_xy"].squeeze().cpu().numpy().astype(np.float64)


def drawer_origin(obs) -> np.ndarray:
    """The drawer's frame: the middle of its front face, at table height (as drawer_primitives)."""
    return dprim.grasp_point(obs) - np.array(dprim.geo.GRASP_POINT)


def obs_to_scene(obs, timestep: int = 0):
    """The Drawer's scene, plus the cube and its source."""
    scene = dprim.obs_to_scene(obs, timestep)
    source = np.array([*src_xy(obs), 0.0], dtype=np.float32)
    scene.objects["cube"] = ObjectState(name="cube", semantic_class="cube",
                                        pose=Pose(position=cube_pos(obs).astype(np.float32), quat_xyzw=_IDENTITY_QUAT))
    scene.objects["src"] = ObjectState(name="src", semantic_class="region",
                                       pose=Pose(position=source, quat_xyzw=_IDENTITY_QUAT))
    return scene


# ── motions ─────────────────────────────────────────────────────────────────


def pick_cube(env, obs):
    """Take the cube from wherever it rests (its source, or the open drawer) and lift it to travel
    height. The open hand comes down vertically over the cube and closes at its centre."""
    obs = motion.retreat(env, obs, gripper_cmd=1.0, safe_z=TRAVEL_Z)
    c = cube_pos(obs)
    obs = step_toward(env, obs, [c[0], c[1], TRAVEL_Z], 60, 0.01, 1.0, 1.0)
    obs = step_toward(env, obs, c, 60, 0.004, 1.0, 0.4)
    obs = step_in_place(env, obs, 12, gripper_cmd=-1.0)
    up = dprim.tcp_pos(obs)
    return step_toward(env, obs, [up[0], up[1], TRAVEL_Z], 40, 0.01, -1.0, 0.5)


def _put_down(env, obs, target):
    """Carry the held cube at travel height over `target` (its centre), lower it until it is 5 mm above
    resting there, open, and rise."""
    target = np.asarray(target, dtype=np.float64)
    obs = step_toward(env, obs, [target[0], target[1], TRAVEL_Z], 80, 0.008, -1.0, 0.6)
    offset = dprim.tcp_pos(obs) - cube_pos(obs)              # where the hand holds the cube
    goal = target + offset + np.array([0.0, 0.0, 0.005])
    obs = step_toward(env, obs, goal, 60, 0.004, -1.0, 0.4)
    obs = step_in_place(env, obs, 12, gripper_cmd=1.0)
    return motion.retreat(env, obs, gripper_cmd=1.0, safe_z=TRAVEL_Z)


def place_at_src(env, obs):
    return _put_down(env, obs, [*src_xy(obs), geo.CUBE_HALF])


def place_in_drawer(env, obs):
    """The forward only: the cube onto the drawer's floor, 5 cm behind its front panel."""
    return _put_down(env, obs, drawer_origin(obs) + np.array(geo.DRAWER_SLOT))


def forward_stash(env, obs):
    """The demonstrated forward task: pick the cube from its source, put it in the open drawer, and push
    the drawer shut with the Drawer's own push_close (which ends at home)."""
    obs = pick_cube(env, obs)
    obs = place_in_drawer(env, obs)
    return dprim.push_close(env, obs)
