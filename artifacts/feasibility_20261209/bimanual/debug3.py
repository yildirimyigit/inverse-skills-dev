"""Debug: a horizontal left hand (pointing at the socket). Prints only."""
import sys
sys.path.insert(0, ".")
import gymnasium as gym
import numpy as np
import torch
from transforms3d.quaternions import quat2mat
import spike as sp

env = gym.make("SocketSpike-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
env.reset(seed=0, options={"socket_xy": (0.0, 0.0), "peg_inserted": True})
u = env.unwrapped
left = u.left_agent
for q5 in (np.pi * 3 / 4, np.pi / 2, np.pi / 4, 0.0):
    qpos = torch.tensor([[0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, q5, np.pi / 4, 0.04, 0.04]])
    left.reset(qpos)
    R = quat2mat(left.tcp.pose.q[0].numpy())
    print(f"q5={q5:.2f}: tcp {left.tcp.pose.p[0].numpy().round(3)}  approach(z) {R[:, 2].round(2)}  closing(y) {R[:, 1].round(2)}")
