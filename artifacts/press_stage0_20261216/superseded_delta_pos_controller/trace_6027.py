import numpy as np, gymnasium as gym, torch
import inverse_skills.envs  # noqa
from inverse_skills.envs import press_primitives as pp
torch.set_num_threads(1)
env = gym.make("SocketPress-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
def peg_tilt(obs):
    return float(np.degrees(np.arccos(np.clip(pp.peg_axis(obs)[2], -1, 1))))
def show(tag, obs):
    s = pp.socket_pos(obs) - pp.home(obs)
    print(f"{tag:22s} socket shift {np.round(s*1000,1)} peg tilt {peg_tilt(obs):5.1f} tip {np.round((pp.peg_bottom(obs)-pp.socket_pos(obs))*1000,1)} "
          f"right tcp-to-axis {np.round((pp.tcp(obs,'right')-pp.peg_grasp_point(obs))*1000,1)} pinch {np.round(pp.pinch(obs),1)}")
for seed in (6027, 6000):
    print("seed", seed)
    obs = pp.reset(env, seed); show("reset", obs)
    obs = pp._over(env, obs, pp.socket_pos(obs)[:2]); show("over", obs)
    obs = pp._press_down(env, obs, pp.socket_pos(obs)[2] + 0.01); show("pressed down", obs)
    obs = pp.set_gripper(env, obs, "right", 1.0); show("opened", obs)
    up = pp.tcp(obs, "right"); obs = pp.move(env, obs, "right", [up[0], up[1], pp.TRAVEL_Z], steps=60); show("risen", obs)
    obs = pp.grasp(env, obs); show("regrasped", obs)
    obs = pp.approach(env, obs); obs, _ = pp.press(env, obs, 0.012); show("pressed", obs)
    goal = pp.tcp(obs, "right") + np.array([0, 0, pp.LIFT])
    for i in range(80):
        obs = pp.step(env, obs, {"right": (goal, 0.5)})
        if i % 10 == 0: show(f"  lift step {i}", obs)
env.close()
