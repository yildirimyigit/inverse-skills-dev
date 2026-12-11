"""Scripted motions on SocketPeg-v1, and the observation -> SceneGraph adapter.

Both hands are driven by world-frame position targets through pd_ee_delta_pos. A motion moves one
hand; the other servoes to where it was when the motion began, every step, so a hand that grips the
socket keeps holding it while the other works. (A zero command would not hold: pd_ee_delta_pos
re-anchors its target to the current pose, so a hand under load drifts.) Gripper commands persist
between motions (`env.unwrapped.grip_cmd`).

Every motion takes and returns the ManiSkill observation dict.
"""

from __future__ import annotations

import numpy as np
from transforms3d.quaternions import quat2mat

from inverse_skills.core import ObjectState, Pose, RobotState, SceneGraph
from inverse_skills.envs import socket_env as geo

ARMS = ("left", "right")
UID = {"left": "panda-0", "right": "panda-1"}
_IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
TRAVEL_Z = 0.25           # the right hand's travel height
HALF_OPEN = 0.2           # gripper command for a 40 mm opening: clear of the peg and of the left hand
PEG_GRASP_BELOW_TOP = 0.02     # extraction: the right hand grips the peg this far below its top
CARRY_GRASP_BELOW_TOP = 0.05   # pick from the rack: lower, a short lever while inserting
_STEP_UNIT = 0.1          # a unit pd_ee_delta_pos command moves the target this far


# -- observation accessors ------------------------------------------------------------------------

def _np(x) -> np.ndarray:
    return x.squeeze(0).cpu().numpy().astype(np.float64)


def tcp(obs, arm: str) -> np.ndarray:
    return _np(obs["extra"][f"{arm}_tcp"])


def width(obs, arm: str) -> float:
    q = obs["agent"][UID[arm]]["qpos"].squeeze(0).cpu().numpy()
    return float(q[-1] + q[-2])


def socket_pos(obs) -> np.ndarray:
    return _np(obs["extra"]["socket_pose"])[:3]


def peg_pose(obs) -> tuple[np.ndarray, np.ndarray]:
    p = _np(obs["extra"]["peg_pose"])
    return p[:3], p[3:]                      # position, quaternion (w, x, y, z)


def peg_axis(obs) -> np.ndarray:
    return quat2mat(peg_pose(obs)[1])[:, 2]


def peg_bottom(obs) -> np.ndarray:
    """The lowest point of the peg's axis."""
    p = peg_pose(obs)[0]
    return p - geo.PEG_HALF[2] * peg_axis(obs)


def peg_top(obs) -> np.ndarray:
    return peg_pose(obs)[0] + geo.PEG_HALF[2] * peg_axis(obs)


def home(obs) -> np.ndarray:
    return _np(obs["extra"]["home"])


def rack_xy(obs) -> np.ndarray:
    return _np(obs["extra"]["rack_xy"])


def left_grasp_point(obs) -> np.ndarray:
    """Where the left hand grips the socket, wherever the socket now is."""
    return socket_pos(obs) + geo.LEFT_GRASP_OFFSET


def left_pregrasp_point(obs) -> np.ndarray:
    return left_grasp_point(obs) - geo.LEFT_PREGRASP_BACK * geo.LEFT_APPROACH


def peg_grasp_point(obs) -> np.ndarray:
    """Where the right hand grips the peg to pull it: on the axis, below the top."""
    return peg_top(obs) - PEG_GRASP_BELOW_TOP * peg_axis(obs)


def pinch(obs, arm: str) -> np.ndarray:
    key = "left_pinch_socket" if arm == "left" else "right_pinch_peg"
    return _np(obs["extra"][key])


def obs_to_scene(obs, timestep: int = 0) -> SceneGraph:
    """The scene the predicates read. The right arm, which does the forward skill, is the scene's
    robot; both hands are in metadata["hands"]."""
    hands = {arm: {"tcp": tcp(obs, arm), "width": width(obs, arm), "pinch": pinch(obs, arm)} for arm in ARMS}
    q = obs["agent"][UID["right"]]["qpos"].squeeze(0).cpu().numpy()
    peg_p, peg_q = peg_pose(obs)
    return SceneGraph(
        timestep=timestep,
        robot=RobotState(q=q[:7].astype(np.float32), gripper_width=hands["right"]["width"],
                         ee_pose=Pose(position=hands["right"]["tcp"].astype(np.float32), quat_xyzw=_IDENTITY_QUAT)),
        objects={
            "peg": ObjectState(name="peg", semantic_class="peg",
                               pose=Pose(position=peg_p.astype(np.float32),
                                         quat_xyzw=np.array([*peg_q[1:], peg_q[0]], dtype=np.float32)),
                               metadata={"bottom": peg_bottom(obs), "grasp_point": peg_grasp_point(obs)}),
            "socket": ObjectState(name="socket", semantic_class="socket",
                                  pose=Pose(position=socket_pos(obs).astype(np.float32), quat_xyzw=_IDENTITY_QUAT),
                                  metadata={"home": home(obs), "grasp_point": left_grasp_point(obs)}),
            "rack": ObjectState(name="rack", semantic_class="rack",
                                pose=Pose(position=np.array([*rack_xy(obs), 0.0], dtype=np.float32),
                                          quat_xyzw=_IDENTITY_QUAT)),
        },
        metadata={"hands": hands},
    )


# -- two-hand stepping -------------------------------------------------------------------------------

def _command(env, obs, arm: str, target, scale: float) -> np.ndarray:
    agent = env.unwrapped.left_agent if arm == "left" else env.unwrapped.right_agent
    d = np.clip((np.asarray(target) - tcp(obs, arm)) / _STEP_UNIT, -1.0, 1.0) * scale
    rot = quat2mat(agent.robot.pose.q[0].cpu().numpy())
    return np.concatenate([rot.T @ d, [env.unwrapped.grip_cmd[arm]]]).astype(np.float32)


def step_targets(env, obs, targets: dict, scale: float = 1.0):
    """One control step with both hands servoing to `targets` (arm -> world xyz)."""
    action = {UID[arm]: _command(env, obs, arm, targets[arm], scale) for arm in ARMS}
    obs, *_ = env.step(action)
    return obs


def move(env, obs, arm: str, xyz, steps: int = 80, tol: float = 0.004, scale: float = 1.0):
    """Move one hand to `xyz`; the other holds where it is."""
    targets = {a: tcp(obs, a) for a in ARMS}
    targets[arm] = np.asarray(xyz, dtype=np.float64)
    for _ in range(steps):
        obs = step_targets(env, obs, targets, scale)
        if np.linalg.norm(targets[arm] - tcp(obs, arm)) < tol:
            break
    return obs


def hold(env, obs, steps: int):
    targets = {a: tcp(obs, a) for a in ARMS}
    for _ in range(steps):
        obs = step_targets(env, obs, targets)
    return obs


def set_gripper(env, obs, arm: str, command: float, steps: int = 15):
    env.unwrapped.grip_cmd[arm] = float(command)
    return hold(env, obs, steps)


def reset(env, seed: int, options: dict | None = None):
    # A plain reset keeps the contact solver's caches, so the same seed played out differently
    # depending on the episode before it (BIMANUAL_DRAFT §3.9). Rebuilding the scene makes every
    # episode a function of its seed alone, as motion.reset does for Drawer.
    obs, _ = env.reset(seed=seed, options={"reconfigure": True, **(options or {})})
    return hold(env, obs, 10)                   # let the peg settle in its rack or socket


# -- library primitives --------------------------------------------------------------------------------

def pick(env, obs):
    """pick(peg,right): grip the peg in its rack, low on the shaft, and lift it to travel height."""
    top = peg_top(obs)
    obs = set_gripper(env, obs, "right", 1.0, steps=5)
    obs = move(env, obs, "right", [top[0], top[1], TRAVEL_Z])
    obs = move(env, obs, "right", [top[0], top[1], top[2] - CARRY_GRASP_BELOW_TOP], scale=0.5, tol=0.003)
    obs = set_gripper(env, obs, "right", -1.0)
    return move(env, obs, "right", [top[0], top[1], TRAVEL_Z], scale=0.5)


def _over(env, obs, xy):
    """Carry the held peg so that its tip, not the hand, is over `xy` (four corrections). The tip,
    not the centre: a peg held a degree or two off vertical carries its tip 2 mm aside, the whole
    clearance of the hole and the rack."""
    above = tcp(obs, "right").copy()
    above[:2] += np.asarray(xy) - peg_bottom(obs)[:2]
    obs = move(env, obs, "right", above, steps=100, scale=0.5, tol=0.003)
    for _ in range(4):
        above[:2] += np.asarray(xy) - peg_bottom(obs)[:2]
        obs = move(env, obs, "right", above, steps=30, scale=0.3, tol=0.001)
    return obs


def _press_down(env, obs, floor_z: float, max_steps: int = 120):
    """Push the held peg straight down, aiming 30 mm below where its tip should end, so the arm
    presses with tens of newtons; stop on the tip's measured height."""
    goal = tcp(obs, "right").copy()
    goal[2] -= (peg_bottom(obs)[2] - floor_z) + 0.03
    targets = {a: tcp(obs, a) for a in ARMS}
    targets["right"] = goal
    for _ in range(max_steps):
        obs = step_targets(env, obs, targets, scale=0.5)
        if peg_bottom(obs)[2] < floor_z + 0.003:
            break
    return hold(env, obs, 5)


def insert(env, obs):
    """insert(peg,right): the held peg into the socket, then open. The hand stays at the peg;
    retreat(right) is what leaves (as in the symbolic model)."""
    obs = _over(env, obs, socket_pos(obs)[:2])
    obs = _press_down(env, obs, socket_pos(obs)[2] + geo.FLOOR_TOP)
    return set_gripper(env, obs, "right", 1.0)


def extract(env, obs):
    """extract(peg,right): grip the inserted peg near its top and lift the hand 15 cm. The left
    hand holds wherever it is throughout."""
    grasp = peg_grasp_point(obs)
    obs = set_gripper(env, obs, "right", HALF_OPEN, steps=5)
    obs = move(env, obs, "right", [grasp[0], grasp[1], TRAVEL_Z])
    obs = move(env, obs, "right", grasp, scale=0.5, tol=0.003)
    obs = set_gripper(env, obs, "right", -1.0)
    obs = move(env, obs, "right", grasp + np.array([0.0, 0.0, 0.15]), scale=0.5)
    return hold(env, obs, 10)


def place(env, obs):
    """place(peg,src,right): the held peg back into its rack, then open. The hand stays at the peg."""
    obs = move(env, obs, "right", [*tcp(obs, "right")[:2], TRAVEL_Z], scale=0.5)
    obs = _over(env, obs, rack_xy(obs))
    obs = _press_down(env, obs, 0.0)
    return set_gripper(env, obs, "right", 1.0)


def retreat_right(env, obs):
    """retreat(right): rise to travel height, keeping the gripper as it is."""
    up = tcp(obs, "right")
    return move(env, obs, "right", [up[0], up[1], TRAVEL_Z], steps=60)


def approach_left(env, obs):
    """approach(socket,left): the open left hand to the pre-grasp point, 6 cm back from the grasp."""
    obs = set_gripper(env, obs, "left", 1.0, steps=5)
    return move(env, obs, "left", left_pregrasp_point(obs), steps=100, tol=0.003)


def grasp_left(env, obs):
    """The scripted securing grasp, from the pre-grasp: forward to the grasp point and close. It is
    not in the library (securing is the missing capability); it is the Stage 0 test grasp and the
    reference for the learned skill."""
    obs = move(env, obs, "left", left_grasp_point(obs), scale=0.3, tol=0.002)
    return set_gripper(env, obs, "left", -1.0)


def release_left(env, obs):
    """release(socket,left): open, back off along the approach, and return to rest."""
    obs = set_gripper(env, obs, "left", 1.0)
    back = tcp(obs, "left") - 0.06 * geo.LEFT_APPROACH
    obs = move(env, obs, "left", back, steps=60, tol=0.004)
    return move(env, obs, "left", back - 0.06 * geo.LEFT_APPROACH + np.array([0.0, 0.0, 0.03]), steps=60)


def retreat_left(env, obs):
    """retreat(left): back off along the approach, gripper as it is."""
    back = tcp(obs, "left") - 0.09 * geo.LEFT_APPROACH + np.array([0.0, 0.0, 0.03])
    return move(env, obs, "left", back, steps=80, tol=0.004)


def forward_insert(env, obs):
    """The demonstrated forward skill: take the peg from its rack, insert it, open and rise."""
    obs = pick(env, obs)
    obs = insert(env, obs)
    return retreat_right(env, obs)
