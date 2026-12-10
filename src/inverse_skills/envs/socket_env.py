"""SocketPeg-v1: two arms, a peg and a spring-clip socket that is free to move.

The bimanual task of Round 3 (artifacts/feasibility_20261209/REPORT.md §2). The right arm takes the
peg out of its rack and inserts it into the socket; the inverse takes it out and puts it back. The
socket is not fixed down: pulling the peg out of an unsecured socket lifts the socket with it.

The socket is a free articulation: a body (base plate and four walls around a hole) and two pads
on prismatic joints inside the hole. Each pad is spring-driven against the peg: a joint drive of
stiffness PAD_K whose target lies PRELOAD inside the peg's face, so each pad presses with about
PAD_K * PRELOAD. A real spring retainer (a clip, a ball detent, a banana plug's spring) works the
same way. The asymmetry the task needs follows from a force balance:

  - inserting presses the socket into the table, which carries the load;
  - pulling the peg out is resisted by friction 2 * mu * N, and only the socket's weight holds it
    down, so an unsecured socket lifts when 2 * MU * PAD_K * PRELOAD > SOCKET_MASS * g;
  - a hand holding the socket carries the difference.

The feasibility spike checked the simulator against this balance over a 3 x 3 x 3 grid of friction,
mass and stiffness (23 of 27 agree; the 4 others lie within 25% of the boundary).

Simulation frequency matters. At ManiSkill's default (100 Hz, 15 solver iterations) the light pads
press with about 1 N of the 10 N their springs set, and the unsecured socket never lifts. At
SIM_FREQ = 500 Hz and SOLVER_ITERATIONS = 50 the pad force matches the spring (9.5 N) and results
are unchanged at 1000 Hz / 100. Never run this task at the default.

Geometry: peg 20 x 20 x 120 mm with a rounded tip (a flat end rests on the pads instead of spreading
them), standing in a fixed rack at its source; socket 60 x 60 mm, hole 44 (x) by 24 (y) mm, 35 mm deep
above a 10 mm floor; pads are capsules of radius 4 mm along y, 30 mm above the table. Both hands
close along world x. The left hand points at the socket 45 degrees down and grips its two x walls,
level with the peg's axis; a top-down grip beside the peg collides with the right hand.

Layout: LAYOUT selects the robots' bases. "facing" (the default, as in ManiSkill's two-robot tasks)
puts them across the table from each other at y = -0.75 (left) and +0.75 (right). The real FR3
arrangement is to be confirmed before the layout is frozen.

The physical parameters below are the frozen values. `params` overrides them, for the Stage 0
sensitivity checks only.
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

# -- physical parameters (frozen) --------------------------------------------------------------
MU = 0.5                  # pad-peg friction, both materials (PhysX averages the two)
SOCKET_MASS = 0.4         # kg
PAD_K = 5000.0            # N/m, each pad's spring
PRELOAD = 0.002           # m: each pad's spring target lies this far inside the peg's face
TABLE_MU = 0.5            # socket base on the table
SIM_FREQ = 500
SOLVER_ITERATIONS = 50
DEFAULTS = dict(mu=MU, socket_mass=SOCKET_MASS, pad_k=PAD_K, preload=PRELOAD, table_mu=TABLE_MU,
                sim_freq=SIM_FREQ, solver_iters=SOLVER_ITERATIONS)

# -- geometry ------------------------------------------------------------------------------------
PEG_HALF = (0.01, 0.01, 0.06)
FLOOR_TOP = 0.01
HOLE_HALF_X, HOLE_HALF_Y = 0.022, 0.012
OUTER_HALF_X, OUTER_HALF_Y = 0.03, 0.03
WALL_TOP = 0.045
PAD_RADIUS, PAD_HALF_LENGTH, PAD_Z = 0.004, 0.008, 0.03
PAD_X = PEG_HALF[0] + PAD_RADIUS          # pad centre when touching the peg
RACK_INNER = PEG_HALF[0] + 0.002          # the rack's half-opening: 2 mm clearance
RACK_WALL, RACK_HALF_HEIGHT = 0.005, 0.02

# -- placement -----------------------------------------------------------------------------------
LAYOUTS = {
    "facing": {"left": ((0.0, -0.75, 0.0), np.pi / 2), "right": ((0.0, 0.75, 0.0), -np.pi / 2)},
}
LAYOUT = "facing"
# Inside both arms' reliable reach in the facing layout (the spike's farthest position, 0.80 m from
# the right base, was not).
SOCKET_X_RANGE = (-0.08, 0.08)
SOCKET_Y_RANGE = (0.0, 0.05)
RACK_OFFSET = (0.0, 0.15)                 # the rack sits this far from the socket, toward the right arm
RACK_NOISE = 0.01
# The left arm's start: its hand points at the socket 45 degrees down, 9 cm back from it. A level hand
# is out of the wrist's range from y = -0.75. Tilting about the closing axis keeps the finger pads
# parallel to the socket's x walls.
LEFT_QPOS = (0.0, 0.6, 0.0, -2.3, 0.0, 3.7, np.pi / 4, 0.04, 0.04)
LEFT_APPROACH = np.array([0.0, np.sqrt(0.5), -np.sqrt(0.5)])
# Where the left hand grips the socket: 12 mm behind the peg's axis, half way up the walls.
LEFT_GRASP_OFFSET = np.array([0.0, -0.012, (FLOOR_TOP + WALL_TOP) / 2])
LEFT_PREGRASP_BACK = 0.06                 # the pre-grasp point lies this far back along the approach


def _socket_volume() -> float:
    plate = (2 * OUTER_HALF_X) * (2 * OUTER_HALF_Y) * FLOOR_TOP
    walls_x = 2 * (OUTER_HALF_X - HOLE_HALF_X) * (2 * OUTER_HALF_Y) * (WALL_TOP - FLOOR_TOP)
    walls_y = 2 * (2 * HOLE_HALF_X) * (OUTER_HALF_Y - HOLE_HALF_Y) * (WALL_TOP - FLOOR_TOP)
    return plate + walls_x + walls_y


@register_env("SocketPeg-v1", max_episode_steps=100000)
class SocketPegEnv(BaseEnv):
    SUPPORTED_ROBOTS = [("panda", "panda")]

    def __init__(self, *args, robot_uids=("panda", "panda"), params=None, layout: str = LAYOUT, **kwargs):
        self.params = {**DEFAULTS, **(params or {})}
        self.layout = LAYOUTS[layout]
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

        # the peg: a square bar with a rounded tip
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

        # the rack: four short fixed walls that keep the peg upright at its source
        b = self.scene.create_actor_builder()
        dark = sapien.render.RenderMaterial(base_color=[0.3, 0.3, 0.3, 1])
        for s in (-1, 1):
            for pose, half in ((sapien.Pose(p=[s * (RACK_INNER + RACK_WALL), 0, RACK_HALF_HEIGHT]),
                                (RACK_WALL, RACK_INNER + 2 * RACK_WALL, RACK_HALF_HEIGHT)),
                               (sapien.Pose(p=[0, s * (RACK_INNER + RACK_WALL), RACK_HALF_HEIGHT]),
                                (RACK_INNER, RACK_WALL, RACK_HALF_HEIGHT))):
                b.add_box_collision(pose=pose, half_size=half)
                b.add_box_visual(pose=pose, half_size=half, material=dark)
        b.initial_pose = sapien.Pose(p=[0, 0.15, 0])
        self.rack = b.build_kinematic(name="rack")

        # the socket: body + two spring pads
        density = p["socket_mass"] / _socket_volume()
        ab = self.scene.create_articulation_builder()
        ab.disable_self_collisions = True
        body = ab.create_link_builder()
        body.set_name("socket_body")
        grey = sapien.render.RenderMaterial(base_color=[0.4, 0.4, 0.45, 1])
        wall_hz = (WALL_TOP - FLOOR_TOP) / 2
        wall_z = FLOOR_TOP + wall_hz
        wx = (OUTER_HALF_X - HOLE_HALF_X) / 2
        wy = (OUTER_HALF_Y - HOLE_HALF_Y) / 2
        boxes = [((0, 0, FLOOR_TOP / 2), (OUTER_HALF_X, OUTER_HALF_Y, FLOOR_TOP / 2))]
        for s in (-1, 1):
            boxes.append(((s * (HOLE_HALF_X + wx), 0, wall_z), (wx, OUTER_HALF_Y, wall_hz)))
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
        self.socket_body = self.socket.links_map["socket_body"]
        for joint in self.socket.active_joints:
            joint.set_drive_properties(stiffness=p["pad_k"], damping=20.0, force_limit=1000.0)
        self.home = torch.zeros((1, 3))
        self.rack_xy = torch.zeros((1, 2))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        """Options: `socket_xy` and `rack_xy` fix the placement (otherwise sampled), and
        `peg_inserted` starts with the peg in the socket instead of in its rack."""
        options = options or {}
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            self.left_agent.reset(torch.tensor([LEFT_QPOS], dtype=torch.float32))
            for arm, agent in (("left", self.left_agent), ("right", self.right_agent)):
                xyz, yaw = self.layout[arm]
                agent.robot.set_pose(sapien.Pose(list(xyz), q=euler2quat(0, 0, yaw)))
            rng = self._episode_rng
            if "socket_xy" in options:
                sx, sy = options["socket_xy"]
            else:
                sx, sy = rng.uniform(*SOCKET_X_RANGE), rng.uniform(*SOCKET_Y_RANGE)
            if "rack_xy" in options:
                rx, ry = options["rack_xy"]
            else:
                rx, ry = (np.array([sx, sy]) + np.array(RACK_OFFSET) + rng.uniform(-RACK_NOISE, RACK_NOISE, 2))
            self.socket.set_pose(Pose.create_from_pq(p=torch.tensor([[sx, sy, 0.0]], dtype=torch.float32)))
            self.socket.set_qpos(torch.zeros((1, 2)))
            self.socket.set_qvel(torch.zeros((1, 2)))
            d = self.params["preload"]
            self.socket.set_joint_drive_targets(torch.tensor([[d, -d]], dtype=torch.float32),
                                                joints=self.socket.active_joints)
            self.rack.set_pose(Pose.create_from_pq(p=torch.tensor([[rx, ry, 0.0]], dtype=torch.float32)))
            if options.get("peg_inserted", False):
                peg = [sx, sy, FLOOR_TOP + PEG_HALF[2] + 0.001]
            else:
                peg = [rx, ry, PEG_HALF[2] + 0.001]
            self.peg.set_pose(Pose.create_from_pq(p=torch.tensor([peg], dtype=torch.float32)))
            self.home = torch.tensor([[sx, sy, 0.0]], dtype=torch.float32)
            self.rack_xy = torch.tensor([[rx, ry]], dtype=torch.float32)
            # The commanded gripper state of each hand (+1 open, -1 closed), kept by the motions in
            # socket_primitives: a width alone cannot tell a half-open hand from a closed one.
            self.grip_cmd = {"left": 1.0, "right": 1.0}

    @property
    def left_agent(self):
        return self.agent.agents[0]

    @property
    def right_agent(self):
        return self.agent.agents[1]

    def pinch_forces(self, agent, target) -> torch.Tensor:
        """Each finger's contact force on `target` along that finger's closing direction (the
        convention of Panda.is_grasping). Shape (num_envs, 2)."""
        left = self.scene.get_pairwise_contact_forces(agent.finger1_link, target)
        right = self.scene.get_pairwise_contact_forces(agent.finger2_link, target)
        left_dir = agent.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        right_dir = -agent.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        return torch.stack([(left * left_dir).sum(-1), (right * right_dir).sum(-1)], dim=-1)

    def evaluate(self):
        return {}

    def _get_obs_extra(self, info: dict):
        return dict(
            left_tcp=self.left_agent.tcp.pose.p,
            right_tcp=self.right_agent.tcp.pose.p,
            socket_pose=self.socket.pose.raw_pose,
            peg_pose=self.peg.pose.raw_pose,
            home=self.home,
            rack_xy=self.rack_xy,
            pads=self.socket.get_qpos(),
            left_pinch_socket=self.pinch_forces(self.left_agent, self.socket_body),
            right_pinch_peg=self.pinch_forces(self.right_agent, self.peg),
        )

    # The scene carries no task reward of its own: the inverse-skill wrappers
    # build their rewards from predicate scores.
    def compute_dense_reward(self, obs, action, info: dict):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info: dict):
        return self.compute_dense_reward(obs, action, info)
