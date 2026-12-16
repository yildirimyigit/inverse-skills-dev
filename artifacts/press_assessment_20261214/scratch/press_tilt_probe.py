"""Scratch diagnostic (not a repository file, not a result). The first press probe failed at the
-y wall top (26 mm off the peg's axis). Hypothesis: a one-sided press tips the socket. Statics: with
the press P at distance d from the axis, a pull F at the axis, weight W and a base half-width B, the
socket stays flat only if P >= B (F - W) / (B - d); with B = 30, d = 26, F ~ 10 N, W = 3.9 N this
is ~46 N. Here the left set-point is held a fixed depth below the touch point (2, 5, 8, 12 mm), and
the socket's tilt is logged during the lift."""

import json
import sys

import gymnasium as gym
import numpy as np
import torch

import inverse_skills.envs  # noqa: F401
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs import socket_primitives as prim

sys.path.insert(0, "/tmp/claude-1000/s/784209897472/scratchpad")
from press_probe import PRESS_OFFSET, hand_clash, press_force, step   # noqa: E402

torch.set_num_threads(1)


def tilt_deg(obs) -> float:
    w, x, y, z = prim._np(obs["extra"]["socket_pose"])[3:7]
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


def episode(env, seed, depth_mm, hold="set-point"):
    obs = prim.reset(env, seed)
    obs = prim.forward_insert(env, obs)
    grasp = prim.peg_grasp_point(obs)
    obs = prim.set_gripper(env, obs, "right", prim.HALF_OPEN, steps=5)
    obs = prim.move(env, obs, "right", [grasp[0], grasp[1], prim.TRAVEL_Z])
    obs = prim.move(env, obs, "right", grasp, scale=0.5, tol=0.003)
    obs = prim.set_gripper(env, obs, "right", -1.0)
    press_point = prim.socket_pos(obs) + PRESS_OFFSET
    obs = prim.set_gripper(env, obs, "left", -1.0)
    obs = prim.move(env, obs, "left", press_point + [0, 0, 0.03], steps=120, tol=0.003)
    hold_right = prim.tcp(obs, "right")
    target = prim.tcp(obs, "left").copy()
    for _ in range(60):                                   # descend 1 mm per step until touching
        target[2] -= 0.001
        obs = step(env, obs, target, hold_right)
        if press_force(env) > 0.5:
            break
    target = prim.tcp(obs, "left").copy()
    target[2] -= depth_mm / 1000                          # the set-point, held below the surface
    settle = []
    for _ in range(30):
        obs = step(env, obs, target, hold_right)
        settle.append(press_force(env))
    if hold == "position":                                # the library's rule: re-anchor to the measured pose
        target = prim.tcp(obs, "left").copy()
    tilt_before = tilt_deg(obs)
    clash = hand_clash(env)
    goal = prim.tcp(obs, "right") + np.array([0.0, 0.0, 0.15])
    log = []
    for i in range(90):
        obs = step(env, obs, target, goal if i < 80 else goal, right_scale=0.5 if i < 80 else 1.0)
        log.append((prim.socket_pos(obs)[2] - prim.home(obs)[2], press_force(env), tilt_deg(obs)))
        clash = tuple(map(max, clash, hand_clash(env)))
    rise = np.array([r for r, _, _ in log]) * 1000
    forces = np.array([f for _, f, _ in log])
    tilts = np.array([t for _, _, t in log])
    scores = {k: float(r.score) for k, r in spr.registry().evaluate_all(prim.obs_to_scene(obs)).items()}
    shift = np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000
    return {"seed": seed, "depth_mm": depth_mm, "hold": hold,
            "settled_force_n": round(float(np.median(settle[-10:])), 1),
            "tilt_before_deg": round(tilt_before, 1),
            "force_during_lift_n": [round(float(forces.min()), 1), round(float(np.median(forces)), 1),
                                    round(float(forces.max()), 1)],
            "max_tilt_deg": round(float(tilts.max()), 1), "max_socket_rise_mm": round(float(rise.max()), 1),
            "final_socket_shift_mm": round(float(shift), 1),
            "peg_out": scores["in_socket(peg)"] <= 0.2, "home_robust": scores["in_region(socket,home)"] >= 0.8,
            "right_still_holds": float(np.min(prim.pinch(obs, "right"))) > 2.0,
            "max_left_on_peg_n": round(clash[0], 1), "max_left_on_right_hand_n": round(clash[1], 1)}


def main():
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    rows = []
    for seed in range(int(sys.argv[1])):
        for depth, hold in ((2, "set-point"), (5, "set-point"), (8, "set-point"), (12, "set-point"),
                            (16, "set-point"), (12, "position")):
            row = episode(env, seed, depth, hold)
            rows.append(row)
            print(json.dumps(row), flush=True)
    env.close()
    json.dump(rows, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
