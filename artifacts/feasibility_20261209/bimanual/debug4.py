"""Debug: search the left arm's pitch joints for a hand pointing at the socket (+y), low. Prints only."""
import sys
sys.path.insert(0, ".")
import itertools
import gymnasium as gym
import numpy as np
import torch
from transforms3d.quaternions import quat2mat
import spike_env  # noqa: F401  (registers SocketSpike-v1)

env = gym.make("SocketSpike-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
env.reset(seed=0, options={"socket_xy": (0.0, 0.0), "peg_inserted": True})
left = env.unwrapped.left_agent
best = []
for q1, q3, q5 in itertools.product(np.linspace(-0.2, 1.6, 19), np.linspace(-3.0, -0.3, 28), np.linspace(1.5, 3.7, 23)):
    left.reset(torch.tensor([[0.0, q1, 0, q3, 0, q5, np.pi / 4, 0.04, 0.04]]))
    p = left.tcp.pose.p[0].numpy(); R = quat2mat(left.tcp.pose.q[0].numpy())
    a = R[:, 2]
    tilt = np.degrees(np.arccos(np.clip(a[1], -1, 1)))     # angle between approach and +y
    err = np.linalg.norm(p - np.array([0.0, -0.06, 0.03]))
    best.append((err + tilt / 200, err, tilt, (round(q1, 2), round(q3, 2), round(q5, 2)), p.round(3)))
best.sort(key=lambda t: t[0])
for b in best[:6]:
    print(f"pos err {b[1]*1000:.0f}mm tilt {b[2]:.0f}deg q(1,3,5)={b[3]} tcp {b[4]}")
