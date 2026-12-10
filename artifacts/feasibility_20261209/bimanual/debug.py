"""Debug traces for spike.py trials. Prints only."""
import sys
sys.path.insert(0, ".")
import gymnasium as gym
import numpy as np
import spike as sp
import spike_env as se


def width(arms, arm):
    q = arms.agents[arm].robot.get_qpos()[0].numpy()
    return round(float(q[-1] + q[-2]) * 1000, 1)


env = gym.make("SocketSpike-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
# secured: left grasp of the tab
env.reset(seed=0, options={"socket_xy": (0.0, 0.0), "peg_inserted": True})
arms = sp.Arms(env); arms.run(10)
sock0 = arms.socket_pos(); tab = sock0 + np.array(se.TAB_CENTER)
print("tab", tab.round(3), "left tcp0", arms.tcp("left").round(3))
arms.move("left", [tab[0], tab[1], 0.20], 80); print("above tab: tcp", arms.tcp("left").round(3))
arms.move("left", [tab[0], tab[1], tab[2]], 80, scale=0.5, tol=0.003); print("at tab: tcp", arms.tcp("left").round(3), "width", width(arms, "left"))
arms.gripper("left", -1.0); print("closed: tcp", arms.tcp("left").round(3), "width", width(arms, "left"), "socket", (arms.socket_pos() - sock0).round(4))
# insertion: track
env.reset(seed=0, options={"socket_xy": (0.0, 0.0), "peg_inserted": False})
arms = sp.Arms(env); arms.run(10)
sock0 = arms.socket_pos(); peg = arms.peg_pos(); top = peg[2] + se.PEG_HALF[2]
print("\npeg", peg.round(3), "right tcp0", arms.tcp("right").round(3))
arms.move("right", [peg[0], peg[1], 0.25], 80)
arms.move("right", [peg[0], peg[1], top - 0.02], 80, scale=0.5, tol=0.003); print("at peg: tcp", arms.tcp("right").round(3), "width", width(arms, "right"))
arms.gripper("right", -1.0); print("closed width", width(arms, "right"))
arms.move("right", [peg[0], peg[1], 0.25], 80, scale=0.5)
off = arms.tcp("right") - arms.peg_pos(); print("lifted: tcp", arms.tcp("right").round(3), "peg", arms.peg_pos().round(3), "offset", off.round(4))
above = np.array([sock0[0] + off[0], sock0[1] + off[1], 0.25])
arms.move("right", above, 100, scale=0.5, tol=0.003); print("above hole: peg", arms.peg_pos().round(4), "socket", sock0.round(4))
bottom = se.FLOOR_TOP + 0.002 + se.PEG_HALF[2] + off[2]
for i in range(12):
    arms.move("right", [above[0], above[1], bottom], 10, scale=0.25, tol=0.002)
    print(f"  descend: tcp z {arms.tcp('right')[2]:.4f} peg {arms.peg_pos().round(4)} socket {(arms.socket_pos()-sock0).round(4)} pads {env.unwrapped.socket.get_qpos()[0].numpy().round(4)}")
