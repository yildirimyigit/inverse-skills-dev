"""Physics spike for the bimanual socket experiment (2026-12-09). Not part of the pipeline.

A spring-clip socket, a square peg and two Pandas facing each other across a table, as in
ManiSkill's two-robot tasks. The socket is a free-floating articulation: a body (base plate, four
walls) and two pads on prismatic joints inside the hole. Each pad is
spring-driven against the peg: a joint drive of stiffness k whose target lies `preload` inside the
peg's face, so each pad presses with N = k * preload. A real spring retainer (a clip, a ball
detent, a banana plug's spring) works the same way.

The asymmetry the experiment needs then follows from a force balance, not from contact tuning:
  - inserting pushes the socket into the table, which carries the load;
  - pulling the peg out is resisted by friction 2 * mu * N, and only the socket's weight m g holds
    the socket down, so an unsecured socket lifts with the peg when 2 mu k preload > m g;
  - a hand holding the socket carries the difference.
spike.py checks that the simulator agrees with this prediction across a grid of mu, m and k.

Geometry: peg 20 x 20 x 120 mm with a rounded tip (a flat end rests on the pads instead of
spreading them), standing in a fixed rack at its source; socket 60 x 60 mm, hole 44 (x) by 24 (y)
mm, 35 mm deep above a 10 mm floor; pads are capsules of radius 4 mm along y, centred 30 mm above
the table, touching the peg at rest. Both hands close along world x. The left hand points at the
socket 45 degrees down and grips its two x walls (a top-down grip next to the peg collides with
the right hand).

Numerics: 500 Hz, 50 solver iterations. At ManiSkill's 100 Hz and 15 iterations the light pads
press with about 1 N of the 10 N their springs set (probe.py), a solver artifact.
"""

from __future__ import annotations

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SceneConfig, SimConfig

PEG_HALF = (0.01, 0.01, 0.06)
FLOOR_TOP = 0.01
HOLE_HALF_X, HOLE_HALF_Y = 0.022, 0.012
OUTER_HALF_X, OUTER_HALF_Y = 0.03, 0.03   # 60 mm across x: the left hand grips the two x walls
WALL_TOP = 0.045
PAD_RADIUS, PAD_HALF_LENGTH, PAD_Z = 0.004, 0.008, 0.03
PAD_X = PEG_HALF[0] + PAD_RADIUS          # pad centre when touching the peg
ROBOT_Y = 0.75                            # robots at y = -ROBOT_Y (left) and +ROBOT_Y (right), as in ManiSkill
# The left hand points at the socket 45 degrees down (found by debug4.py: a level hand is out of the
# wrist's range from y = -0.75). Tilting about the closing axis keeps the finger pads parallel to the
# socket's x walls. Its start keeps it 9 cm back from the socket.
LEFT_QPOS = (0.0, 0.6, 0.0, -2.3, 0.0, 3.7, np.pi / 4, 0.04, 0.04)
LEFT_APPROACH = np.array([0.0, np.sqrt(0.5), -np.sqrt(0.5)])

DEFAULTS = dict(
    mu=0.5,              # pad-peg friction (both materials, so PhysX's average is mu)
    socket_mass=0.4,     # kg, the socket body
    pad_k=5000.0,        # N/m, each pad's spring
    preload=0.002,       # m, how far inside the peg face each pad's spring target lies
    table_mu=0.5,        # socket base on the table
    sim_freq=500,        # converged: at 100 Hz and 15 iterations the pads press with ~1 N of the 10 N set (probe.py)
    solver_iters=50,
)


def _socket_volume() -> float:
    plate = (2 * OUTER_HALF_X) * (2 * OUTER_HALF_Y) * FLOOR_TOP
    walls_x = 2 * (OUTER_HALF_X - HOLE_HALF_X) * (2 * OUTER_HALF_Y) * (WALL_TOP - FLOOR_TOP)
    walls_y = 2 * (2 * HOLE_HALF_X) * (OUTER_HALF_Y - HOLE_HALF_Y) * (WALL_TOP - FLOOR_TOP)
    return plate + walls_x + walls_y


@register_env("SocketSpike-v1", max_episode_steps=100000)
class SocketSpikeEnv(BaseEnv):
    SUPPORTED_ROBOTS = [("panda", "panda")]

    def __init__(self, *args, robot_uids=("panda", "panda"), params=None, **kwargs):
        self.params = {**DEFAULTS, **(params or {})}
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(sim_freq=int(self.params["sim_freq"]), control_freq=20,
                         scene_config=SceneConfig(solver_position_iterations=int(self.params["solver_iters"])))

    def _load_agent(self, options: dict):
        super()._load_agent(options, [sapien.Pose(p=[0, -1, 0]), sapien.Pose(p=[0, 1, 0])])

    def _load_scene(self, options: dict):
        p = self.params
        self.table_scene = TableSceneBuilder(env=self, robot_init_qpos_noise=0.0)
        self.table_scene.build()
        clip_mat = sapien.physx.PhysxMaterial(p["mu"], p["mu"], 0.0)
        base_mat = sapien.physx.PhysxMaterial(p["table_mu"], p["table_mu"], 0.0)

        # the peg
        # the peg: a square bar with a rounded tip (a flat end sits on the pads instead of spreading them)
        b = self.scene.create_actor_builder()
        r = PEG_HALF[0]
        shaft = sapien.Pose(p=[0, 0, r / 2])
        shaft_half = (PEG_HALF[0], PEG_HALF[1], PEG_HALF[2] - r / 2)
        tip = sapien.Pose(p=[0, 0, -PEG_HALF[2] + r])
        orange = sapien.render.RenderMaterial(base_color=[0.9, 0.5, 0.1, 1])
        b.add_box_collision(pose=shaft, half_size=shaft_half, material=clip_mat, density=1000)
        b.add_sphere_collision(pose=tip, radius=r, material=clip_mat, density=1000)
        b.add_box_visual(pose=shaft, half_size=shaft_half, material=orange)
        b.add_sphere_visual(pose=tip, radius=r, material=orange)
        b.initial_pose = sapien.Pose(p=[0, 0.15, PEG_HALF[2]])
        self.peg = b.build(name="peg")

        # the peg's source: a fixed rack (four 40 mm walls, 2 mm clearance) that keeps it upright
        b = self.scene.create_actor_builder()
        inner, t, h = PEG_HALF[0] + 0.002, 0.005, 0.02
        for s in (-1, 1):
            for pose, half in ((sapien.Pose(p=[s * (inner + t), 0, h]), (t, inner + 2 * t, h)),
                               (sapien.Pose(p=[0, s * (inner + t), h]), (inner, t, h))):
                b.add_box_collision(pose=pose, half_size=half)
                b.add_box_visual(pose=pose, half_size=half, material=sapien.render.RenderMaterial(base_color=[0.3, 0.3, 0.3, 1]))
        b.initial_pose = sapien.Pose(p=[0, 0.15, 0])
        self.rack = b.build_kinematic(name="rack")

        # the socket: body + two spring pads
        density = p["socket_mass"] / _socket_volume()
        ab = self.scene.create_articulation_builder()
        ab.disable_self_collisions = True
        body = ab.create_link_builder()
        body.set_name("socket_body")
        grey = sapien.render.RenderMaterial(base_color=[0.4, 0.4, 0.45, 1])
        boxes = [
            ((0, 0, FLOOR_TOP / 2), (OUTER_HALF_X, OUTER_HALF_Y, FLOOR_TOP / 2)),
        ]
        wall_hz = (WALL_TOP - FLOOR_TOP) / 2
        wall_z = FLOOR_TOP + wall_hz
        wx = (OUTER_HALF_X - HOLE_HALF_X) / 2
        for s in (-1, 1):
            boxes.append(((s * (HOLE_HALF_X + wx), 0, wall_z), (wx, OUTER_HALF_Y, wall_hz)))
            wy = (OUTER_HALF_Y - HOLE_HALF_Y) / 2
            boxes.append(((0, s * (HOLE_HALF_Y + wy), wall_z), (HOLE_HALF_X, wy, wall_hz)))
        for i, (c, h) in enumerate(boxes):
            body.add_box_collision(pose=sapien.Pose(p=c), half_size=h,
                                   material=base_mat if i == 0 else clip_mat, density=density)
            body.add_box_visual(pose=sapien.Pose(p=c), half_size=h, material=grey)
        capsule = sapien.Pose(q=euler2quat(0, 0, np.pi / 2))       # capsule axis x -> y
        for name, sign in (("pad_l", -1), ("pad_r", 1)):
            pad = ab.create_link_builder(body)
            pad.set_name(name)
            pad.set_joint_name(f"j_{name}")
            travel = (-0.004, 0.003) if sign < 0 else (-0.003, 0.004)
            pad.set_joint_properties("prismatic", limits=[travel],
                                     pose_in_parent=sapien.Pose(p=[sign * PAD_X, 0, PAD_Z]),
                                     pose_in_child=sapien.Pose(), friction=0.0, damping=0.0)
            pad.add_capsule_collision(pose=capsule, radius=PAD_RADIUS, half_length=PAD_HALF_LENGTH,
                                      material=clip_mat, density=500)
            pad.add_capsule_visual(pose=capsule, radius=PAD_RADIUS, half_length=PAD_HALF_LENGTH,
                                   material=sapien.render.RenderMaterial(base_color=[0.2, 0.6, 0.9, 1]))
        ab.initial_pose = sapien.Pose(p=[0, 0, 0])
        self.socket = ab.build(name="socket", fix_root_link=False)
        for joint in self.socket.active_joints:
            joint.set_drive_properties(stiffness=p["pad_k"], damping=20.0, force_limit=1000.0)

    # pad targets: each lies `preload` inside the peg's face (+x for the left pad, -x for the right)
    def _pad_targets(self):
        d = self.params["preload"]
        return torch.tensor([[d, -d]], dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        options = options or {}
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            self.left_agent.reset(torch.tensor([LEFT_QPOS], dtype=torch.float32))
            self.left_agent.robot.set_pose(sapien.Pose([0, -ROBOT_Y, 0], q=euler2quat(0, 0, np.pi / 2)))
            self.right_agent.robot.set_pose(sapien.Pose([0, ROBOT_Y, 0], q=euler2quat(0, 0, -np.pi / 2)))
            sx, sy = options.get("socket_xy", (0.0, 0.0))
            self.socket.set_pose(Pose.create_from_pq(p=torch.tensor([[sx, sy, 0.0]])))
            self.socket.set_qpos(torch.zeros((1, 2)))
            self.socket.set_qvel(torch.zeros((1, 2)))
            self.socket.set_joint_drive_targets(self._pad_targets(), joints=self.socket.active_joints)
            px, py = options.get("peg_xy", (sx, sy + 0.15))
            self.rack.set_pose(Pose.create_from_pq(p=torch.tensor([[px, py, 0.0]])))
            if options.get("peg_inserted", False):
                peg = [sx, sy, FLOOR_TOP + PEG_HALF[2] + 0.001]
            else:
                peg = [px, py, PEG_HALF[2] + 0.001]
            self.peg.set_pose(Pose.create_from_pq(p=torch.tensor([peg])))

    @property
    def left_agent(self):
        return self.agent.agents[0]

    @property
    def right_agent(self):
        return self.agent.agents[1]

    def evaluate(self):
        return {}

    def _get_obs_extra(self, info: dict):
        return {}

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(1)

    def compute_normalized_dense_reward(self, obs, action, info):
        return torch.zeros(1)
