"""Scratch probe (not a result): left-hand orientation for the press on the current 60 mm socket.
Scene SocketPeg-v1 with the peg already inserted (no rack motion). The right hand regrasps the peg;
the closed left hand, tilted `deg` from vertical (leaning back toward the left arm, closing along
world x), is placed by IK 3 cm above the -y wall top, descends 1 mm per step until it touches, holds a
set-point 12 mm below the touch point, and the right hand lifts 15 cm. Recorded: left-hand contact
with the peg and with the right hand (whole episode after the left hand moves), the socket's drag
from the press, the tilt, and the outcome."""
import json, sys
import gymnasium as gym, numpy as np, torch
import inverse_skills.envs  # noqa
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs import socket_primitives as prim
sys.path.insert(0, "/tmp/claude-1000/s/784209897472/scratchpad")
from press_probe import press_force, hand_clash, step        # noqa: E402
from press_tilt_probe import tilt_deg                         # noqa: E402
from left_ik import solve                                      # noqa: E402
torch.set_num_threads(1)
WALL_TOP = 0.045


def shift_xy(obs):
    return (prim.socket_pos(obs) - prim.home(obs))[:2] * 1000


def episode(env, seed, deg, off_y, depth=0.012):
    u = env.unwrapped
    obs = prim.reset(env, seed, {"peg_inserted": True})
    grasp = prim.peg_grasp_point(obs)
    obs = prim.set_gripper(env, obs, "right", prim.HALF_OPEN, steps=5)
    obs = prim.move(env, obs, "right", [grasp[0], grasp[1], prim.TRAVEL_Z])
    obs = prim.move(env, obs, "right", grasp, scale=0.5, tol=0.003)
    obs = prim.set_gripper(env, obs, "right", -1.0)
    s = prim.socket_pos(obs)
    hover = s + np.array([0, off_y, WALL_TOP + 0.03 + 0.01])
    # the left hand starts 10 cm above the hover point (clear of everything), then moves down to it
    q0 = u.left_agent.robot.get_qpos()[0].cpu().numpy()
    q, ok, _ = solve(env, np.radians(deg), hover + [0, 0, 0.10], q0)
    q = np.r_[q[:7], 0.0, 0.0]
    u.left_agent.robot.set_qpos(torch.tensor([q], dtype=torch.float32))
    u.left_agent.robot.set_qvel(torch.zeros((1, 9)))
    u.grip_cmd["left"] = -1.0
    clash = (0.0, 0.0)
    hold_right = prim.tcp(obs, "right")
    target = prim.tcp(obs, "left").copy()
    for _ in range(20):
        obs = step(env, obs, target, hold_right)
        clash = tuple(map(max, clash, hand_clash(env)))
    for _ in range(60):
        obs = step(env, obs, hover, hold_right)
        clash = tuple(map(max, clash, hand_clash(env)))
        if np.linalg.norm(hover - prim.tcp(obs, "left")) < 0.003:
            break
    shift_hover = shift_xy(obs)
    target = prim.tcp(obs, "left").copy()
    touched = False
    for _ in range(60):
        target[2] -= 0.001
        obs = step(env, obs, target, hold_right)
        clash = tuple(map(max, clash, hand_clash(env)))
        if press_force(env) > 0.5:
            touched = True
            break
    target = prim.tcp(obs, "left").copy()
    target[2] -= depth
    forces = []
    for _ in range(30):
        obs = step(env, obs, target, hold_right)
        clash = tuple(map(max, clash, hand_clash(env)))
        forces.append(press_force(env))
    shift_press = shift_xy(obs)
    goal = prim.tcp(obs, "right") + np.array([0.0, 0.0, 0.15])
    tilts, rise = [], []
    for i in range(90):
        obs = step(env, obs, target, goal, right_scale=0.5 if i < 80 else 1.0)
        clash = tuple(map(max, clash, hand_clash(env)))
        tilts.append(tilt_deg(obs)); rise.append((prim.socket_pos(obs)[2] - prim.home(obs)[2]) * 1000)
    sc = {k: float(r.score) for k, r in spr.registry().evaluate_all(prim.obs_to_scene(obs)).items()}
    return {"seed": seed, "deg": deg, "off_y_mm": off_y * 1000, "ik_ok": bool(ok), "touched_wall": touched,
            "settled_force_n": round(float(np.median(forces[-10:])), 1),
            "shift_after_hover_mm": np.round(shift_hover, 1).tolist(), "shift_after_press_mm": np.round(shift_press, 1).tolist(),
            "final_shift_mm": np.round(shift_xy(obs), 1).tolist(), "max_tilt_deg": round(max(tilts), 1),
            "max_rise_mm": round(max(rise), 1), "peg_out": sc["in_socket(peg)"] <= 0.2,
            "home_robust": sc["in_region(socket,home)"] >= 0.8, "right_holds": float(np.min(prim.pinch(obs, "right"))) > 2.0,
            "max_left_on_peg_n": round(clash[0], 1), "max_left_on_right_hand_n": round(clash[1], 1)}


if __name__ == "__main__":
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    rows = []
    for seed in range(int(sys.argv[1])):
        for deg, off in ((0, -0.026), (30, -0.026), (30, -0.022), (45, -0.026)):
            r = episode(env, seed, deg, off)
            rows.append(r); print(json.dumps(r), flush=True)
    env.close()
    json.dump(rows, open(sys.argv[2], "w"), indent=1)
