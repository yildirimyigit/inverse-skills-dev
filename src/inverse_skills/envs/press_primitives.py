"""Scripted motions on SocketPress-v1, the arms' set-point rule, and the observation -> SceneGraph adapter.

The set-point rule (a domain rule, approved 2026-12-16). Each arm has a position set-point, a world
point kept in `env.unwrapped.setpoint`, as its gripper command is kept in `grip_cmd`. Every control
step, every arm servoes to its set-point through pd_ee_delta_pos. A motion moves the set-point of the
arm it moves and leaves it at the motion's goal; the other arm keeps its set-point. So a left hand
whose set-point lies below the surface it touches keeps pressing while the right arm works, for as
long as nothing moves the left set-point. (SocketPeg-v1's rule re-anchored the idle arm to its
measured position at the start of each motion: that keeps a grip, but loses a press.)

A press is a spring, not a force controller: in contact, the arm pushes in proportion to how far
its set-point lies beyond the surface.

The arms run under pd_ee_target_delta_pos (CONTROL_MODE): the arm controller keeps its own target
pose between steps, and each command moves that target to where the set-point rule wants it (at
most 10 cm ahead of the hand per axis, the speed limit of SocketPeg-v1's motions). The target's
orientation is never commanded, so it stays as the reset left it, pointing straight down, and the
controller's full-pose inverse kinematics holds the hand there. Under pd_ee_delta_pos the target
starts from the hand's current pose every step, orientation included: a press rotated the left hand
48 degrees in 100 steps and dragged the socket 12 mm sideways (Stage 0, before evaluation:
artifacts/press_stage0_20261216/superseded_delta_pos_controller).

Every motion takes and returns the ManiSkill observation dict.
"""

from __future__ import annotations

import numpy as np
from transforms3d.quaternions import quat2mat

from inverse_skills.core import ObjectState, Pose, RobotState, SceneGraph
from inverse_skills.envs import press_env as geo

CONTROL_MODE = "pd_ee_target_delta_pos"
ARMS = ("left", "right")
UID = {"left": "panda-0", "right": "panda-1"}
_IDENTITY_QUAT = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
_STEP_UNIT = 0.1          # a unit pd_ee_delta_pos command moves the controller's target this far
TRAVEL_Z = 0.25           # the right hand's travel height
HALF_OPEN = 0.2           # gripper command for a 40 mm opening, clear of the peg
PEG_GRASP_BELOW_TOP = 0.02    # the regrasp: the right hand grips the inserted peg this far below its top
LIFT = 0.15               # extract: the right hand rises this far, straight up
HOVER = 0.005             # approach: the left TCP this far above the press point. 5 mm since Stage 0c
                          # (artifacts/press_stage0c_20261216/PROTOCOL.md §0): from Stage 0b's 30 mm,
                          # random exploration rarely pressed (2%); Stage 0b's runs used 30 mm (04ca356)
WITHDRAW_UP = 0.06        # withdraw: the left hand first rises this far, then returns to rest
INSERT_SCALE = 0.15       # the forward's push-down: the set-point leads the hand by at most 15 mm
                          # (at 50 mm the arm lagged sideways, the tip landed 6 mm off the hole's
                          # axis and in one scene caught on its edge: Stage 0, PROTOCOL §5c)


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


def socket_tilt_deg(obs) -> float:
    """The angle between the socket's vertical axis and the world's."""
    w, x, y, z = _np(obs["extra"]["socket_pose"])[3:7]
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1.0, 1.0))))


def peg_pose(obs) -> tuple[np.ndarray, np.ndarray]:
    p = _np(obs["extra"]["peg_pose"])
    return p[:3], p[3:]                      # position, quaternion (w, x, y, z)


def peg_axis(obs) -> np.ndarray:
    return quat2mat(peg_pose(obs)[1])[:, 2]


def peg_bottom(obs) -> np.ndarray:
    """The lowest point of the peg's axis."""
    return peg_pose(obs)[0] - geo.PEG_HALF[2] * peg_axis(obs)


def peg_top(obs) -> np.ndarray:
    return peg_pose(obs)[0] + geo.PEG_HALF[2] * peg_axis(obs)


def peg_grasp_point(obs) -> np.ndarray:
    """Where the right hand regrips the inserted peg: on the axis, below the top."""
    return peg_top(obs) - PEG_GRASP_BELOW_TOP * peg_axis(obs)


def home(obs) -> np.ndarray:
    return _np(obs["extra"]["home"])


def press_point(obs) -> np.ndarray:
    """Where the left TCP is when the closed fingertips touch the plate, wherever the socket now is."""
    return socket_pos(obs) + geo.PRESS_OFFSET


def hover_point(obs) -> np.ndarray:
    return press_point(obs) + np.array([0.0, 0.0, HOVER])


def pinch(obs) -> np.ndarray:
    """Each right finger's pinch force on the peg (N)."""
    return _np(obs["extra"]["right_pinch_peg"])


def press_history(obs) -> np.ndarray:
    """The left hand's mean downward force on the socket in each of the last control steps, newest last."""
    return _np(obs["extra"]["press_force_history"])


def press_end(obs) -> float:
    """The left hand's mean downward force on the socket over the last 10 ms of the latest step."""
    return float(_np(obs["extra"]["press_force_end"]).reshape(-1)[0])


def obs_to_scene(obs, timestep: int = 0) -> SceneGraph:
    """The scene the predicates read. The right arm, which does the forward skill, is the scene's
    robot; both hands are in metadata["hands"]."""
    hands = {"left": {"tcp": tcp(obs, "left"), "width": width(obs, "left"), "press_history": press_history(obs),
                      "press_end": press_end(obs)},
             "right": {"tcp": tcp(obs, "right"), "width": width(obs, "right"), "pinch": pinch(obs)}}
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
                               metadata={"bottom": peg_bottom(obs), "top": peg_top(obs)}),
            "socket": ObjectState(name="socket", semantic_class="socket",
                                  pose=Pose(position=socket_pos(obs).astype(np.float32), quat_xyzw=_IDENTITY_QUAT),
                                  metadata={"home": home(obs), "press_point": press_point(obs)}),
        },
        metadata={"hands": hands},
    )


# -- stepping under the set-point rule ---------------------------------------------------------------

def _agent(env, arm: str):
    return env.unwrapped.left_agent if arm == "left" else env.unwrapped.right_agent


def controller_target(env, arm: str) -> np.ndarray:
    """Where the arm controller's target TCP position is now (world)."""
    agent = _agent(env, arm)
    rot = quat2mat(agent.robot.pose.q[0].cpu().numpy())
    base = agent.robot.pose.p[0].cpu().numpy().astype(np.float64)
    return base + rot @ agent.controller.controllers["arm"]._target_pose.p[0].cpu().numpy().astype(np.float64)


def _command(env, obs, arm: str, target, scale: float) -> np.ndarray:
    """The action that moves the controller's target to `target`, but at most 0.1 * scale ahead of the
    hand along each axis."""
    hand = tcp(obs, arm)
    lead = _STEP_UNIT * scale
    wanted = hand + np.clip(np.asarray(target, dtype=np.float64) - hand, -lead, lead)
    rot = quat2mat(_agent(env, arm).robot.pose.q[0].cpu().numpy())
    d = np.clip(rot.T @ (wanted - controller_target(env, arm)) / _STEP_UNIT, -1.0, 1.0)
    return np.concatenate([d, [env.unwrapped.grip_cmd[arm]]]).astype(np.float32)


def step(env, obs, moving: dict | None = None):
    """One control step. An arm in `moving` (arm -> (target, scale)) servoes toward its target at that
    scale; every other arm servoes to its set-point at full scale."""
    moving = moving or {}
    setpoint = env.unwrapped.setpoint
    action = {}
    for arm in ARMS:
        target, scale = moving.get(arm, (setpoint[arm], 1.0))
        action[UID[arm]] = _command(env, obs, arm, target, scale)
    obs, *_ = env.step(action)
    return obs


def move(env, obs, arm: str, xyz, steps: int = 80, tol: float = 0.004, scale: float = 1.0):
    """Move one hand toward `xyz` until within `tol` or out of steps; its set-point becomes `xyz`."""
    goal = np.asarray(xyz, dtype=np.float64)
    for _ in range(steps):
        obs = step(env, obs, {arm: (goal, scale)})
        if np.linalg.norm(goal - tcp(obs, arm)) < tol:
            break
    env.unwrapped.setpoint[arm] = goal
    return obs


def hold(env, obs, steps: int):
    for _ in range(steps):
        obs = step(env, obs)
    return obs


def set_gripper(env, obs, arm: str, command: float, steps: int = 15):
    env.unwrapped.grip_cmd[arm] = float(command)
    return hold(env, obs, steps)


def reset(env, seed: int, options: dict | None = None):
    """A fresh scene: rebuilt, so that an episode depends on its seed alone (as SocketPeg-v1); each
    arm's set-point starts where its TCP is."""
    if any(agent.control_mode != CONTROL_MODE for agent in env.unwrapped.agent.agents):
        raise ValueError(f"the press primitives need control_mode={CONTROL_MODE!r}")
    obs, _ = env.reset(seed=seed, options={"reconfigure": True, **(options or {})})
    env.unwrapped.setpoint = {arm: tcp(obs, arm) for arm in ARMS}
    return hold(env, obs, 10)


# -- the forward skill ---------------------------------------------------------------------------------

def _over(env, obs, xy):
    """Carry the held peg so that its tip, not the hand, is over `xy` (four corrections)."""
    above = tcp(obs, "right").copy()
    above[:2] += np.asarray(xy) - peg_bottom(obs)[:2]
    obs = move(env, obs, "right", above, steps=100, scale=0.5, tol=0.003)
    for _ in range(4):
        above[:2] += np.asarray(xy) - peg_bottom(obs)[:2]
        obs = move(env, obs, "right", above, steps=30, scale=0.3, tol=0.001)
    return obs


def _press_down(env, obs, floor_z: float, max_steps: int = 120):
    """Push the held peg straight down, aiming 30 mm below where its tip should end, and stop on the
    tip's measured height. The right set-point then returns to where the hand is: the push ends."""
    goal = tcp(obs, "right").copy()
    goal[2] -= (peg_bottom(obs)[2] - floor_z) + 0.03
    for _ in range(max_steps):
        obs = step(env, obs, {"right": (goal, INSERT_SCALE)})
        if peg_bottom(obs)[2] < floor_z + 0.003:
            break
    env.unwrapped.setpoint["right"] = tcp(obs, "right")
    return hold(env, obs, 5)


def forward(env, obs):
    """The demonstrated forward skill: insert the held peg, open, and rise clear of it. The left arm
    does not move."""
    obs = _over(env, obs, socket_pos(obs)[:2])
    obs = _press_down(env, obs, socket_pos(obs)[2] + geo.FLOOR_TOP)
    obs = set_gripper(env, obs, "right", 1.0)
    up = tcp(obs, "right")
    return move(env, obs, "right", [up[0], up[1], TRAVEL_Z], steps=60)


# -- the library ----------------------------------------------------------------------------------------

def grasp(env, obs):
    """grasp(peg,right): regrip the inserted peg near its top, from above."""
    point = peg_grasp_point(obs)
    obs = set_gripper(env, obs, "right", HALF_OPEN, steps=5)
    obs = move(env, obs, "right", [point[0], point[1], TRAVEL_Z])
    obs = move(env, obs, "right", point, scale=0.5, tol=0.003)
    return set_gripper(env, obs, "right", -1.0)


def extract(env, obs):
    """extract(peg,right): lift the held peg LIFT straight up. Moves the right arm only."""
    goal = tcp(obs, "right") + np.array([0.0, 0.0, LIFT])
    obs = move(env, obs, "right", goal, scale=0.5)
    return hold(env, obs, 10)


def approach(env, obs):
    """approach(socket,left): the closed left hand to HOVER above the press point."""
    return move(env, obs, "left", hover_point(obs), steps=100, tol=0.003)


def withdraw(env, obs):
    """withdraw(left): rise WITHDRAW_UP, then return to rest. Whatever the set-point was, a press ends."""
    up = tcp(obs, "left") + np.array([0.0, 0.0, WITHDRAW_UP])
    obs = move(env, obs, "left", up, steps=40)
    return move(env, obs, "left", geo.LEFT_REST, steps=100)


# -- the scripted press (Stage 0's reference; not in the library) ---------------------------------------

def press(env, obs, depth: float, settle: int = 20, touch_force: float = 0.5, max_descent: int = 80):
    """From above the press point, lower the left set-point 1 mm per step until the hand's step-mean
    force on the socket exceeds `touch_force`, then put the set-point `depth` below the TCP where it
    touched and hold `settle` steps. Returns (obs, touched)."""
    target = env.unwrapped.setpoint["left"].copy()
    touched = False
    for _ in range(max_descent):
        target[2] -= 0.001
        env.unwrapped.setpoint["left"] = target.copy()
        obs = step(env, obs)
        if press_history(obs)[-1] > touch_force:
            touched = True
            break
    target = tcp(obs, "left").copy()
    target[2] -= depth
    env.unwrapped.setpoint["left"] = target
    return hold(env, obs, settle), touched
