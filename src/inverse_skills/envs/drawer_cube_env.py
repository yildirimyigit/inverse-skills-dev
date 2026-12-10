"""SlidingDrawerCube-v1: SlidingDrawer-v1 with a cube to put away (P3, S2).

The Drawer scene, unchanged, plus a 4 cm cube and its source: a spot on the table beside the
cabinet. The forward task puts the cube into the open drawer and pushes the drawer shut; the inverse
must open the drawer, take the cube out and put it back.

Nothing in SlidingDrawer-v1 changes: the cabinet, the drawer, the handle and their randomisation come
from the parent class, and the cube is drawn after them. The source is 32 cm from the drawer's
centre line, clear of the drawer, of the push (which runs beside the handle at +7 cm) and of the
path home.
"""

from __future__ import annotations

import sapien
import torch

from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs import Pose

from inverse_skills.envs.drawer_env import SlidingDrawerEnv

CUBE_HALF = 0.02
SRC_XY = (-0.12, -0.20)        # the source's nominal centre on the table
SRC_NOISE = 0.01               # +-1 cm per episode, on each axis
# Where the forward places the cube, in the drawer's frame (x into the cabinet from the drawer's front
# face, y across, z up from the table): 5 cm behind the front panel's inner face, on the floor.
DRAWER_SLOT = (0.015 + 0.05, 0.0, 0.021 + CUBE_HALF)


@register_env("SlidingDrawerCube-v1", max_episode_steps=200)
class SlidingDrawerCubeEnv(SlidingDrawerEnv):

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        self.cube = actors.build_cube(self.scene, half_size=CUBE_HALF, color=[0.2, 0.6, 0.9, 1], name="cube",
                                      initial_pose=sapien.Pose(p=[SRC_XY[0], SRC_XY[1], CUBE_HALF]))
        self.src_xy = torch.zeros((1, 2))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            xy = torch.tensor(SRC_XY) + (torch.rand(2) * 2 - 1) * SRC_NOISE
            self.src_xy = xy.reshape(1, 2)
            self.cube.set_pose(Pose.create_from_pq(p=torch.tensor([[float(xy[0]), float(xy[1]), CUBE_HALF]])))

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(cube_pose=self.cube.pose.raw_pose, src_xy=self.src_xy)
        return obs
