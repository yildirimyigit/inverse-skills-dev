"""Scratch trace (not a result): the socket's horizontal shift from home after each phase, with a
12 mm set-point press on the -y wall top. Where does the 6-11 mm final shift come from?"""
import json, sys
import gymnasium as gym, numpy as np, torch
import inverse_skills.envs  # noqa: F401
from inverse_skills.envs import socket_primitives as prim
sys.path.insert(0, "/tmp/claude-1000/s/784209897472/scratchpad")
from press_probe import PRESS_OFFSET, press_force, step   # noqa: E402
torch.set_num_threads(1)
shift = lambda obs: [round(float(v) * 1000, 1) for v in (prim.socket_pos(obs) - prim.home(obs))[:2]]
env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
rows = []
for seed in range(5):
    r = {"seed": seed}
    obs = prim.reset(env, seed); r["reset"] = shift(obs)
    obs = prim.forward_insert(env, obs); r["after_forward"] = shift(obs)
    grasp = prim.peg_grasp_point(obs)
    obs = prim.set_gripper(env, obs, "right", prim.HALF_OPEN, steps=5)
    obs = prim.move(env, obs, "right", [grasp[0], grasp[1], prim.TRAVEL_Z])
    obs = prim.move(env, obs, "right", grasp, scale=0.5, tol=0.003)
    obs = prim.set_gripper(env, obs, "right", -1.0); r["after_regrasp"] = shift(obs)
    obs = prim.set_gripper(env, obs, "left", -1.0)
    obs = prim.move(env, obs, "left", prim.socket_pos(obs) + PRESS_OFFSET + [0, 0, 0.03], steps=120, tol=0.003)
    r["after_approach"] = shift(obs)
    hold_right, target = prim.tcp(obs, "right"), prim.tcp(obs, "left").copy()
    for _ in range(60):
        target[2] -= 0.001
        obs = step(env, obs, target, hold_right)
        if press_force(env) > 0.5:
            break
    target = prim.tcp(obs, "left").copy(); target[2] -= 0.012
    for _ in range(30):
        obs = step(env, obs, target, hold_right)
    r["after_press"] = shift(obs)
    goal = prim.tcp(obs, "right") + np.array([0.0, 0.0, 0.15])
    for i in range(90):
        obs = step(env, obs, target, goal, right_scale=0.5 if i < 80 else 1.0)
    r["after_lift"] = shift(obs)
    rows.append(r); print(json.dumps(r), flush=True)
env.close()
json.dump(rows, open(sys.argv[1], "w"), indent=1)
