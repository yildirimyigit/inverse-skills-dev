"""SocketPress-v1: two arms, a peg held in the right hand, and a spring-clip socket that is free to move.

The simplified bimanual task (artifacts/press_assessment_20261214/ASSESSMENT.md). The forward skill
starts with the peg already in the right hand above the socket: insert, open, rise. Its inverse
takes the peg back out, and the missing capability is the left hand pressing the socket down so
that the extraction does not lift it. The left hand never grasps the socket: its gripper is closed
from the start and stays closed.

This environment is separate from SocketPeg-v1 (socket_env.py) and imports nothing from it. The
socket's physics are the same values (a spring-pad clip whose friction exceeds the socket's
weight, so an unstabilized extraction lifts the socket), copied here. Two things differ:

  * there is no rack: the reset puts the peg straight into the right hand (joint angles from the
    arm's inverse kinematics, the peg between the fingers, the gripper closed);
  * the socket stands on a wider base plate, 120 x 440 mm, 10 mm thick (`base_half`); the walls
    and the hole are SocketPeg-v1's, and the whole socket still weighs 0.4 kg. The left hand
    presses on the plate, top-down, 120 mm from the peg's axis toward the left arm (PRESS_OFFSET).
    On SocketPeg-v1's 60 x 60 mm socket a top-down press does not fit: the hand's body reaches
    past the peg's axis and hits the peg and the right hand, and tilted hands touch the peg or
    drag the socket sideways (Stage 0 report, §1). The wider plate is proposed in Stage 0, for
    approval; `params={"base_half": (0.03, 0.03)}` builds SocketPeg-v1's socket.

The press force. After every physics substep the environment adds up the contact impulse from the
left hand (its hand and finger links) on the socket body, vertical component, positive pushing
down. At the end of the control step the sum over its substeps, divided by the step's duration, is
the step's mean press force: an impulse that lasts a few substeps counts only for its share of the
step. The last PRESS_HISTORY step means are kept, newest last, in the observation
(`extra.press_force_history`), with the mean over the last END_SUBSTEPS substeps of the latest step
(`extra.press_force_end`): what the hand pushes with now, after the step's transient. The predicate
decides how to read them.

The physical parameters are frozen at SocketPeg-v1's values. `params` overrides them and the
geometry, for Stage 0 only.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SceneConfig, SimConfig
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat

# -- physical parameters (SocketPeg-v1's frozen values) --------------------------------------------
MU = 0.5                  # pad-peg friction
SOCKET_MASS = 0.4         # kg, the whole socket body (plate and walls)
PAD_K = 5000.0            # N/m, each pad's spring
PRELOAD = 0.002           # m: each pad's spring target lies this far inside the peg's face
TABLE_MU = 0.5            # the socket's plate on the table, and the left hand on the plate
SIM_FREQ = 500            # the clip needs the converged setting (SocketPeg feasibility report §2.2)
SOLVER_ITERATIONS = 50
CONTROL_FREQ = 20

# -- geometry -----------------------------------------------------------------------------------------
PEG_HALF = (0.01, 0.01, 0.06)
FLOOR_TOP = 0.01                          # the base plate's top, and the hole's floor
HOLE_HALF_X, HOLE_HALF_Y = 0.022, 0.012
WALLS_HALF = 0.03                         # the walls' outer half-width (60 x 60 mm)
WALL_TOP = 0.045
PAD_RADIUS, PAD_HALF_LENGTH, PAD_Z = 0.004, 0.008, 0.03
PAD_X = PEG_HALF[0] + PAD_RADIUS
# The base plate's half-extents. The press point is 120 mm from the peg's axis. With both hands
# pointing down, each wrist sits about 0.2 m above its hand, and the left wrist's housing (link6)
# reaches toward the right arm: at 90 mm it grazed the right wrist (link7) in every calibration
# scene (0-0.6 mm apart, up to 35 N of contact); at 120 mm the gap is 27-30 mm (Stage 0, PROTOCOL
# §5c). The extraction can tip the socket about the plate's edge beyond the press point; the
# press that prevents it is about (clip - weight) x L / (L - 0.12) for half-length L: 17 N for the
# clip's 9.5 N on Stage 0's 360 mm plate, 12 N on this 440 mm one (Stage 0b, PROTOCOL §0). The
# mass stays 0.4 kg, so the weight (3.9 N) is still below the clip's grip and an unpressed
# extraction still lifts the socket.
BASE_HALF = (0.06, 0.22)
# Where the left hand's TCP is when its closed fingertips (10 mm beyond the TCP) touch the plate:
# relative to the socket's origin (the plate's bottom centre).
PRESS_OFFSET = np.array([0.0, -0.12, FLOOR_TOP + 0.01])

DEFAULTS = dict(mu=MU, socket_mass=SOCKET_MASS, pad_k=PAD_K, preload=PRELOAD, table_mu=TABLE_MU,
                sim_freq=SIM_FREQ, solver_iters=SOLVER_ITERATIONS, base_half=BASE_HALF)

# -- placement ----------------------------------------------------------------------------------------
LAYOUT = {"left": ((0.0, -0.75, 0.0), np.pi / 2), "right": ((0.0, 0.75, 0.0), -np.pi / 2)}   # facing
SOCKET_X_RANGE = (-0.08, 0.08)            # as SocketPeg-v1: inside both arms' reliable reach
SOCKET_Y_RANGE = (0.0, 0.05)
# The right hand's start: top-down, closing along world x, holding the peg CARRY_BELOW_TOP below its
# top, with the peg's tip START_TIP_CLEARANCE above the walls' top, over the hole (within the noise).
CARRY_BELOW_TOP = 0.03                    # the palm begins 37 mm above the TCP: deeper, the peg's top is inside it
START_TIP_CLEARANCE = 0.03
START_NOISE_XY = 0.003
START_NOISE_Z = 0.01
# The left hand's rest: top-down, closing along world x, closed, well back toward the left arm.
LEFT_REST = (0.0, -0.40, 0.25)
# TCP orientations as rotation matrices (columns = the TCP's x, y, z axes in the world). Both hands
# point straight down; the right closes along world -x (as in SocketPeg-v1), the left along +x.
RIGHT_TCP_ROT = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
LEFT_TCP_ROT = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
RIGHT_IK_SEED = (0.0, np.pi / 8, 0.0, -5 * np.pi / 8, 0.0, 3 * np.pi / 4, np.pi / 4)
LEFT_IK_SEED = (0.0, 0.6, 0.0, -2.0, 0.0, 2.6, np.pi / 4)
GRIPPER_CLOSED_ON_PEG = PEG_HALF[0]       # each finger's joint position touching the peg's faces

PRESS_HISTORY = 8                         # step means of the press force kept in the observation
END_SUBSTEPS = 5                          # the press force 'now': the last 10 ms of the step


def _socket_volume(base_half) -> float:
    plate = (2 * base_half[0]) * (2 * base_half[1]) * FLOOR_TOP
    walls_x = 2 * (WALLS_HALF - HOLE_HALF_X) * (2 * WALLS_HALF) * (WALL_TOP - FLOOR_TOP)
    walls_y = 2 * (2 * HOLE_HALF_X) * (WALLS_HALF - HOLE_HALF_Y) * (WALL_TOP - FLOOR_TOP)
    return plate + walls_x + walls_y


@register_env("SocketPress-v1", max_episode_steps=100000)
class SocketPressEnv(BaseEnv):
    SUPPORTED_ROBOTS = [("panda", "panda")]

    def __init__(self, *args, robot_uids=("panda", "panda"), params=None, **kwargs):
        self.params = {**DEFAULTS, **(params or {})}
        base = self.params["base_half"]
        if base[0] < WALLS_HALF or base[1] < WALLS_HALF:
            raise ValueError("the base plate cannot be smaller than the walls")
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(sim_freq=int(self.params["sim_freq"]), control_freq=CONTROL_FREQ,
                         scene_config=SceneConfig(solver_position_iterations=int(self.params["solver_iters"])))

    def _load_agent(self, options: dict):
        super()._load_agent(options, [sapien.Pose(p=[0, -1, 0]), sapien.Pose(p=[0, 1, 0])])

    def _load_scene(self, options: dict):
        p = self.params
        self.table_scene = TableSceneBuilder(env=self, robot_init_qpos_noise=0.0)
        self.table_scene.build()
        clip_mat = sapien.physx.PhysxMaterial(p["mu"], p["mu"], 0.0)
        base_mat = sapien.physx.PhysxMaterial(p["table_mu"], p["table_mu"], 0.0)

        # the peg: a square bar with a rounded tip (a flat end would rest on the pads)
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
        b.initial_pose = sapien.Pose(p=[0, 0, 0.3])
        self.peg = b.build(name="peg")

        # the socket: one body (base plate + four walls around the hole) and two spring pads
        base_half = p["base_half"]
        density = p["socket_mass"] / _socket_volume(base_half)
        ab = self.scene.create_articulation_builder()
        ab.disable_self_collisions = True
        body = ab.create_link_builder()
        body.set_name("socket_body")
        grey = sapien.render.RenderMaterial(base_color=[0.4, 0.4, 0.45, 1])
        wall_hz = (WALL_TOP - FLOOR_TOP) / 2
        wall_z = FLOOR_TOP + wall_hz
        wx = (WALLS_HALF - HOLE_HALF_X) / 2
        wy = (WALLS_HALF - HOLE_HALF_Y) / 2
        boxes = [((0, 0, FLOOR_TOP / 2), (base_half[0], base_half[1], FLOOR_TOP / 2))]
        for s in (-1, 1):
            boxes.append(((s * (HOLE_HALF_X + wx), 0, wall_z), (wx, WALLS_HALF, wall_hz)))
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
        self.press_history = deque([0.0] * PRESS_HISTORY, maxlen=PRESS_HISTORY)
        self.press_substeps: list[float] = []    # the last control step's per-substep forces (diagnostics)
        self._press_impulse = 0.0
        self.press_end = 0.0

    # -- reset ---------------------------------------------------------------------------------------

    def _arm_qpos(self, agent, rotation, point, seed) -> np.ndarray:
        """Joint angles that put the arm's TCP at `point` with `rotation` (both in the world)."""
        robot = agent.robot
        model = robot._objs[0].create_pinocchio_model()
        links = [link.name.endswith("panda_hand_tcp") for link in robot._objs[0].get_links()]
        target = robot.pose.sp.inv() * sapien.Pose(list(point), mat2quat(rotation))
        mask = np.array([True] * 7 + [False, False])
        q, ok, _ = model.compute_inverse_kinematics(links.index(True), target,
                                                    initial_qpos=np.r_[seed, 0.0, 0.0], active_qmask=mask,
                                                    max_iterations=1000)
        if not ok:
            raise RuntimeError(f"no joint angles reach {np.round(point, 3)}")
        return np.asarray(q[:7], dtype=np.float64)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        """Options: `socket_xy` fixes the socket's placement (otherwise sampled)."""
        options = options or {}
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            for arm, agent in (("left", self.left_agent), ("right", self.right_agent)):
                xyz, yaw = LAYOUT[arm]
                agent.robot.set_pose(sapien.Pose(list(xyz), q=euler2quat(0, 0, yaw)))
            rng = self._episode_rng
            if "socket_xy" in options:
                sx, sy = options["socket_xy"]
            else:
                sx, sy = rng.uniform(*SOCKET_X_RANGE), rng.uniform(*SOCKET_Y_RANGE)
            self.socket.set_pose(Pose.create_from_pq(p=torch.tensor([[sx, sy, 0.0]], dtype=torch.float32)))
            self.socket.set_qpos(torch.zeros((1, 2)))
            self.socket.set_qvel(torch.zeros((1, 2)))
            d = self.params["preload"]
            self.socket.set_joint_drive_targets(torch.tensor([[d, -d]], dtype=torch.float32),
                                                joints=self.socket.active_joints)
            self.home = torch.tensor([[sx, sy, 0.0]], dtype=torch.float32)

            # the right hand holds the peg above the hole
            noise = np.r_[rng.uniform(-START_NOISE_XY, START_NOISE_XY, 2), rng.uniform(-START_NOISE_Z, START_NOISE_Z)]
            tip_z = WALL_TOP + START_TIP_CLEARANCE
            top_z = tip_z + 2 * PEG_HALF[2]
            tcp = np.array([sx, sy, top_z - CARRY_BELOW_TOP]) + noise
            q_right = self._arm_qpos(self.right_agent, RIGHT_TCP_ROT, tcp, RIGHT_IK_SEED)
            self.right_agent.reset(torch.tensor([[*q_right, GRIPPER_CLOSED_ON_PEG, GRIPPER_CLOSED_ON_PEG]],
                                                dtype=torch.float32))
            peg_centre = tcp + np.array([0.0, 0.0, CARRY_BELOW_TOP - PEG_HALF[2]])
            self.peg.set_pose(Pose.create_from_pq(p=torch.tensor([peg_centre], dtype=torch.float32)))
            self.peg.set_linear_velocity(torch.zeros((1, 3)))
            self.peg.set_angular_velocity(torch.zeros((1, 3)))

            # the left hand rests, closed
            q_left = self._arm_qpos(self.left_agent, LEFT_TCP_ROT, LEFT_REST, LEFT_IK_SEED)
            self.left_agent.reset(torch.tensor([[*q_left, 0.0, 0.0]], dtype=torch.float32))

            # The commanded gripper state of each hand (+1 open, -1 closed), and each arm's position
            # set-point (world xyz), both kept by the motions in press_primitives. The set-points are
            # filled in by press_primitives.reset once the TCPs are known.
            self.grip_cmd = {"left": -1.0, "right": -1.0}
            self.setpoint = {}
            self.press_history = deque([0.0] * PRESS_HISTORY, maxlen=PRESS_HISTORY)
            self.press_substeps = []
            self._press_impulse = 0.0
            self.press_end = 0.0

    @property
    def left_agent(self):
        return self.agent.agents[0]

    @property
    def right_agent(self):
        return self.agent.agents[1]

    # -- the press force -------------------------------------------------------------------------------

    def _left_links(self):
        agent = self.left_agent
        return [agent.robot.links_map[name] for name in
                ("panda_hand", "panda_leftfinger", "panda_rightfinger", "panda_leftfinger_pad", "panda_rightfinger_pad")
                if name in agent.robot.links_map]

    def _substep_press_impulse(self) -> float:
        """The vertical impulse the left hand put on the socket body in the last physics substep
        (positive = pushing down)."""
        contacts = self.scene.px.get_contacts()
        socket = self.socket_body._bodies[0].entity
        total = 0.0
        for link in self._left_links():
            pairs = sapien_utils.get_pairwise_contacts(contacts, link._bodies[0].entity, socket)
            total += float(sapien_utils.compute_total_impulse(pairs)[2])   # the impulse on the hand: up
        return total

    def _before_control_step(self):
        self._press_impulse = 0.0
        self.press_substeps = []

    def _after_simulation_step(self):
        impulse = self._substep_press_impulse()
        self._press_impulse += impulse
        self.press_substeps.append(impulse / self.scene.px.timestep)

    def _after_control_step(self):
        steps = max(len(self.press_substeps), 1)
        self.press_history.append(self._press_impulse / (steps * self.scene.px.timestep))
        self.press_end = float(np.mean(self.press_substeps[-END_SUBSTEPS:])) if self.press_substeps else 0.0

    # -- observations ----------------------------------------------------------------------------------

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
            right_pinch_peg=self.pinch_forces(self.right_agent, self.peg),
            press_force_history=torch.tensor([list(self.press_history)], dtype=torch.float32),
            press_force_end=torch.tensor([[self.press_end]], dtype=torch.float32),
        )

    # The scene carries no task reward of its own: the inverse-skill wrappers build their rewards
    # from predicate scores.
    def compute_dense_reward(self, obs, action, info: dict):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(self, obs, action, info: dict):
        return self.compute_dense_reward(obs, action, info)
