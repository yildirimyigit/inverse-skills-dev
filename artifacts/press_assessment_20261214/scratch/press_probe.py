"""Scratch physics probe (not a repository file, not a result): does a left hand on top of the socket
stop the lift when the peg is pulled, and does pressure matter? On the existing SocketPeg-v1 scene,
after the real forward insertion, the right hand regrasps the peg; the left hand (closed) is placed
by condition; then the right hand lifts 15 cm. Measured each step: socket rise, the left hand's
vertical contact force on the socket, any left-right hand or left-peg contact."""

import json
import sys

import gymnasium as gym
import numpy as np
import torch

import inverse_skills.envs  # noqa: F401
from inverse_skills.envs import socket_env as geo
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs import socket_primitives as prim

torch.set_num_threads(1)
PRESS_OFFSET = np.array([0.0, -0.026, geo.WALL_TOP])   # top of the -y wall (12-30 mm), 26 mm behind the peg's axis


def press_force(env) -> float:
    """Vertical force the left hand's links exert on the socket body (positive = pushing down)."""
    u, agent = env.unwrapped, env.unwrapped.left_agent
    links = [agent.finger1_link, agent.finger2_link, agent.robot.links_map["panda_hand"]]
    total = 0.0
    for link in links:
        f = u.scene.get_pairwise_contact_forces(link, u.socket_body)   # force on `link`
        total += float(f[0, 2])
    return total                                                         # up on the hand = down on the socket


def hand_clash(env) -> tuple[float, float]:
    """(left hand on the peg, left hand on the right hand), contact force magnitudes."""
    u, la, ra = env.unwrapped, env.unwrapped.left_agent, env.unwrapped.right_agent
    left = [la.finger1_link, la.finger2_link, la.robot.links_map["panda_hand"]]
    right = [ra.finger1_link, ra.finger2_link, ra.robot.links_map["panda_hand"]]
    on = lambda a, b: float(torch.linalg.norm(u.scene.get_pairwise_contact_forces(a, b)[0]))
    return max(on(a, u.peg) for a in left), max(on(a, b) for a in left for b in right)


def step(env, obs, left_target, right_target, right_scale=1.0):
    """One control step: the left hand servoes to its target at full scale, the right at `right_scale`."""
    action = {prim.UID["left"]: prim._command(env, obs, "left", left_target, 1.0),
              prim.UID["right"]: prim._command(env, obs, "right", right_target, right_scale)}
    obs, *_ = env.step(action)
    return obs


def lift(env, obs, left_target, log):
    """The right hand rises 15 cm (extract's lift), the left hand servoes to `left_target`."""
    goal = prim.tcp(obs, "right") + np.array([0.0, 0.0, 0.15])
    for _ in range(80):
        obs = step(env, obs, left_target, goal, right_scale=0.5)
        log.append((prim.socket_pos(obs)[2] - prim.home(obs)[2], press_force(env), hand_clash(env)))
        if np.linalg.norm(goal - prim.tcp(obs, "right")) < 0.004:
            break
    for _ in range(10):
        obs = step(env, obs, left_target, goal)
        log.append((prim.socket_pos(obs)[2] - prim.home(obs)[2], press_force(env), hand_clash(env)))
    return obs


def episode(env, seed, condition):
    obs = prim.reset(env, seed)
    obs = prim.forward_insert(env, obs)
    # the right hand regrasps the inserted peg (the first half of the library's extract)
    grasp = prim.peg_grasp_point(obs)
    obs = prim.set_gripper(env, obs, "right", prim.HALF_OPEN, steps=5)
    obs = prim.move(env, obs, "right", [grasp[0], grasp[1], prim.TRAVEL_Z])
    obs = prim.move(env, obs, "right", grasp, scale=0.5, tol=0.003)
    obs = prim.set_gripper(env, obs, "right", -1.0)
    rest = prim.tcp(obs, "left")
    press_point = prim.socket_pos(obs) + PRESS_OFFSET
    log, clash_setup = [], (0.0, 0.0)
    if condition == "no hand":
        left_target = rest
    else:
        obs = prim.set_gripper(env, obs, "left", -1.0)
        obs = prim.move(env, obs, "left", press_point + [0, 0, 0.03], steps=120, tol=0.003)
        if True:
            # descend 2 mm per step until touching (> 0.5 N); then, for the press conditions, command
            # the set-point further down until the hand pushes with at least 15 N
            target = prim.tcp(obs, "left").copy()
            hold_right = prim.tcp(obs, "right")
            for _ in range(40):
                target[2] -= 0.002
                obs = step(env, obs, target, hold_right)
                clash_setup = tuple(map(max, clash_setup, hand_clash(env)))
                if press_force(env) > 0.5:
                    break
            if condition == "touch":
                left_target = prim.tcp(obs, "left")
            else:
                wanted = 5.0 if "5 N" in condition else 15.0
                for _ in range(80):
                    if press_force(env) >= wanted:
                        break
                    target[2] -= 0.0005
                    obs = step(env, obs, target, hold_right)
                    clash_setup = tuple(map(max, clash_setup, hand_clash(env)))
                obs = step(env, obs, target, hold_right)
                # "position hold": the library's rule, re-anchored to where the hand is;
                # "set-point hold": keep the commanded set-point, below the surface
                left_target = prim.tcp(obs, "left") if "position hold" in condition else target
    force_before = press_force(env)
    obs = lift(env, obs, left_target, log)
    rise = np.array([r for r, _, _ in log]) * 1000
    forces = np.array([f for _, f, _ in log])
    scores = {k: float(r.score) for k, r in spr.registry().evaluate_all(prim.obs_to_scene(obs)).items()}
    shift = np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000
    return {"seed": seed, "condition": condition, "force_before_lift_n": round(force_before, 1),
            "force_during_lift_n": [round(float(forces.min()), 1), round(float(np.median(forces)), 1),
                                    round(float(forces.max()), 1)],
            "max_socket_rise_mm": round(float(rise.max()), 1), "final_socket_shift_mm": round(float(shift), 1),
            "peg_out": scores["in_socket(peg)"] <= 0.2, "home_robust": scores["in_region(socket,home)"] >= 0.8,
            "right_still_holds": float(np.min(prim.pinch(obs, "right"))) > 2.0,
            "max_left_on_peg_n": round(max(clash_setup[0], max(c[0] for _, _, c in log)), 1),
            "max_left_on_right_hand_n": round(max(clash_setup[1], max(c[1] for _, _, c in log)), 1)}


def main():
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    rows = []
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 5):
        for condition in ("no hand", "touch", "press 15 N, position hold", "press 5 N, set-point hold",
                          "press 15 N, set-point hold"):
            row = episode(env, seed, condition)
            rows.append(row)
            print(json.dumps(row), flush=True)
    env.close()
    json.dump(rows, open(sys.argv[2] if len(sys.argv) > 2 else "press_probe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
