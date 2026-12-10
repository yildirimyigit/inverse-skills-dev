"""Debug: peg tilt and socket slide during the scripted insertion. Prints only."""
import sys
sys.path.insert(0, ".")
import gymnasium as gym
import numpy as np
from transforms3d.quaternions import quat2mat
import spike as sp
import spike_env as se

env = gym.make("SocketSpike-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
env.reset(seed=0, options={"socket_xy": (0.0, 0.0), "peg_inserted": False})
u = env.unwrapped
arms = sp.Arms(env); arms.run(10)
sock0 = arms.socket_pos(); peg = arms.peg_pos(); top = peg[2] + se.PEG_HALF[2]


def tilt():
    R = quat2mat(u.peg.pose.q[0].numpy())
    return np.degrees(np.arccos(abs(R[2, 2]))).round(1), R[:, 2].round(3)

arms.move("right", [peg[0], peg[1], 0.25], 80)
arms.move("right", [peg[0], peg[1], top - 0.02], 80, scale=0.5, tol=0.003)
arms.gripper("right", -1.0)
arms.move("right", [peg[0], peg[1], 0.25], 80, scale=0.5)
off = arms.tcp("right") - arms.peg_pos(); print("lifted: offset", off.round(4), "tilt", tilt())
above = np.array([sock0[0] + off[0], sock0[1] + off[1], 0.25])
arms.move("right", above, 100, scale=0.5, tol=0.003)
for _ in range(4):
    above[:2] += arms.socket_pos()[:2] - arms.peg_pos()[:2]
    arms.move("right", above, 30, scale=0.3, tol=0.001)
print("aligned: peg", arms.peg_pos().round(4), "tilt", tilt())
bottom = se.FLOOR_TOP + 0.002 + se.PEG_HALF[2] + off[2]
for i in range(16):
    arms.move("right", [above[0], above[1], bottom], 10, scale=0.2, tol=0.002)
    pb = arms.peg_pos()[2] - se.PEG_HALF[2]
    print(f"  peg bottom z {pb*1000:6.1f}mm  peg xy {(arms.peg_pos()[:2]*1000).round(1)}  tilt {tilt()[0]}deg  "
          f"socket {((arms.socket_pos()-sock0)*1000).round(1)}  pads {(u.socket.get_qpos()[0].numpy()*1000).round(1)}")
