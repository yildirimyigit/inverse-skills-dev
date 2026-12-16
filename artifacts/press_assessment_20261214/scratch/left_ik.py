"""Scratch: left-arm joint angles for a hand tilted theta from vertical (leaning back toward the left
arm, i.e. toward -y), closing along world x, with the TCP at a given world point."""
import numpy as np, gymnasium as gym, torch, sapien
from transforms3d.euler import euler2quat
from transforms3d.quaternions import mat2quat
import inverse_skills.envs  # noqa
from inverse_skills.envs import socket_primitives as prim

def tcp_rotation(theta):
    """Columns = TCP x, y, z in world. z (approach) = (0, sin, -cos); y (closing) = world x."""
    z = np.array([0.0, np.sin(theta), -np.cos(theta)])
    y = np.array([1.0, 0.0, 0.0])
    x = np.cross(y, z)
    return np.c_[x, y, z]

def solve(env, theta, point, q0):
    agent = env.unwrapped.left_agent
    robot = agent.robot
    pin = robot._objs[0].create_pinocchio_model()
    base = robot.pose.sp
    world = sapien.Pose(point, mat2quat(tcp_rotation(theta)))
    target = base.inv() * world
    idx = [l.name.endswith("panda_hand_tcp") for l in robot._objs[0].get_links()].index(True)
    mask = np.array([1] * 7 + [0, 0], dtype=bool)
    q, ok, err = pin.compute_inverse_kinematics(idx, target, initial_qpos=np.asarray(q0, dtype=np.float64),
                                                active_qmask=mask, max_iterations=500)
    return q, ok, err

if __name__ == "__main__":
    torch.set_num_threads(1)
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    for seed in range(3):
        obs = prim.reset(env, seed, {"peg_inserted": True})
        s = prim.socket_pos(obs)
        q0 = env.unwrapped.left_agent.robot.get_qpos()[0].cpu().numpy()
        for deg in (0, 30, 45):
            for off_y in (-0.026, -0.03):
                point = s + np.array([0, off_y, 0.045 + 0.03 + 0.01])   # hover 3 cm above the wall top (TCP 1 cm above fingertips)
                q, ok, err = solve(env, np.radians(deg), point, q0)
                print(seed, deg, off_y, "ok", ok, "q", np.round(q[:7], 2))
    env.close()
