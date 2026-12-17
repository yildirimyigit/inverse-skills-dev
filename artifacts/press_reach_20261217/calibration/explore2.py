"""Scratch: uniform random exploration from the waiting pose, in candidate interfaces. Calibration scenes.
Fences as the planner would give them with tcp_near widened to R (scratch evaluation). Not a result."""
import sys, json, copy, time
import numpy as np
import press_stage0_common as c0
import press_stage0b_common as c
from inverse_skills.envs import press_primitives as prim
from inverse_skills.operators.literals import ROBUST_TRUE, ROBUST_FALSE

DELTA, R, R_TEMP = 0.165, 0.20, 0.01
CANDIDATES = {
    "K0": ((0.005, 0.005, 0.025), None, 0.008, 40),       # today's interface (3-D lead 8 mm)
    "K1": ((0.025, 0.025, 0.010), 0.025, 0.008, 100),
    "K2": ((0.025, 0.025, 0.010), 0.025, 0.008, 200),
    "K3": ((0.040, 0.040, 0.010), 0.040, 0.008, 100),
    "K4": ((0.040, 0.040, 0.010), 0.040, 0.008, 200),
    # each random action held for HOLD control steps (horizon still in control steps)
    "K5": ((0.025, 0.025, 0.010), 0.025, 0.008, 200, 5),
    "K6": ((0.025, 0.025, 0.010), 0.025, 0.008, 200, 10),
    "K7": ((0.040, 0.040, 0.010), 0.040, 0.008, 200, 5),
    "K8": ((0.025, 0.025, 0.010), 0.025, 0.008, 100, 5),
    # held 5, with a limit on where the set-point may go (relative to the press point)
    "K9": ((0.025, 0.025, 0.010), 0.025, 0.008, 200, 5, "sphere"),     # inside the 20 cm vicinity (190 mm)
    "K10": ((0.025, 0.025, 0.010), 0.025, 0.008, 200, 5, "zcap"),     # at most 30 mm above the press height
    "K11": ((0.025, 0.025, 0.010), 0.025, 0.008, 200, 5, "both"),
}
FENCE_ATOMS = ("grasped(peg,right)", "in_socket(peg)", "in_region(socket,home)")


def near_score(obs):
    d = float(np.linalg.norm(prim.tcp(obs, "left") - prim.press_point(obs)))
    return 0.5 * (1 + np.tanh((R - d) / R_TEMP))


def limited(setpoint, point):
    off = setpoint - point
    if limit in ("sphere", "both"):
        n = np.linalg.norm(off)
        if n > 0.19:
            off *= 0.19 / n
    if limit in ("zcap", "both"):
        off[2] = min(off[2], 0.030)
    return point + off


def act(env, obs, a, step, lead_xy, lead_z):
    a = np.clip(np.asarray(a, float), -1, 1)
    u = env.unwrapped
    hand = prim.tcp(obs, "left")
    off = u.setpoint["left"] + a * np.asarray(step) - hand
    if lead_xy is None:                        # today's 3-D lead
        n = np.linalg.norm(off)
        if n > lead_z:
            off *= lead_z / n
    else:
        nxy = np.linalg.norm(off[:2])
        if nxy > lead_xy:
            off[:2] *= lead_xy / nxy
        off[2] = np.clip(off[2], -lead_z, lead_z)
    u.setpoint["left"] = hand + off
    if limit:
        u.setpoint["left"] = limited(u.setpoint["left"], prim.press_point(obs))
    return prim.step(env, obs)


def save(env):
    u = env.unwrapped
    return (copy.deepcopy(u.get_state_dict()), u.home.clone(), dict(u.grip_cmd), {k: v.copy() for k, v in u.setpoint.items()},
            list(u.press_history), u.press_end, list(u.press_substeps), u._press_impulse)


def restore(env, saved):
    u = env.unwrapped
    state, home, grip, setpoint, hist, end, subs, imp = saved
    state = copy.deepcopy(state)
    u.set_state_dict(state)
    u.agent.set_controller_state(state["controller"])
    u.home, u.grip_cmd = home.clone(), dict(grip)
    u.setpoint = {k: v.copy() for k, v in setpoint.items()}
    u.press_history.clear(); u.press_history.extend(hist)
    u.press_end, u.press_substeps, u._press_impulse = end, list(subs), imp
    return u.get_obs()


name, first, last, per_seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
step, lead_xy, lead_z, horizon, *rest = CANDIDATES[name]
hold = rest[0] if rest else 1
limit = rest[1] if len(rest) > 1 else None
env = c0.make()
out = open(f"/tmp/claude-1000/s/784209897472/scratchpad/staged/explore2_{name}_{first}-{last}.jsonl", "w")
t0 = time.time()
for seed in range(first, last + 1):
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
    obs = prim.move(env, obs, "left", prim.press_point(obs) + np.array([0.0, -DELTA, prim.HOVER]), steps=100, tol=0.003)
    saved = save(env)
    for ep in range(per_seed):
        obs = restore(env, saved)
        rng = np.random.default_rng([seed, ep, 7])
        s = c.scores(obs); near = near_score(obs)
        row = {"seed": seed, "ep": ep, "handoff_near": round(near, 3), "handoff_pressing": round(s["pressing(socket,left)"], 3),
               "stop": None, "reached_zone": False, "contact": False, "contact_in_zone": False, "max_pressing": 0.0,
               "broken_steps": {a: 0 for a in FENCE_ATOMS + ("tcp_near",)}, "max_shift_mm": 0.0,
               "max_left_on_peg": 0.0, "max_left_on_right": 0.0, "min_dist_mm": 1e9}
        for t in range(horizon):
            if s["pressing(socket,left)"] >= ROBUST_TRUE:
                row["stop"] = t
                break
            if t % hold == 0:
                action = rng.uniform(-1, 1, 3)
            obs = act(env, obs, action, step, lead_xy, lead_z)
            s = c.scores(obs); near = near_score(obs)
            off = prim.tcp(obs, "left") - prim.press_point(obs)
            dxy = float(np.linalg.norm(off[:2]))
            row["min_dist_mm"] = min(row["min_dist_mm"], dxy * 1000)
            f = float(prim.press_history(obs)[-1])
            row["reached_zone"] |= dxy <= 0.02
            row["contact"] |= f > 0.5
            row["contact_in_zone"] |= (f > 0.5 and dxy <= 0.02)
            row["max_pressing"] = max(row["max_pressing"], round(s["pressing(socket,left)"], 4))
            for a in FENCE_ATOMS:
                row["broken_steps"][a] += s[a] <= ROBUST_FALSE
            row["broken_steps"]["tcp_near"] += bool(near <= ROBUST_FALSE)
            row["max_shift_mm"] = max(row["max_shift_mm"], max(abs(v) for v in c.shift_mm(obs)))
            on_peg, on_right = c0.left_contacts(env)
            row["max_left_on_peg"] = max(row["max_left_on_peg"], round(on_peg, 2))
            row["max_left_on_right"] = max(row["max_left_on_right"], round(on_right, 2))
        else:
            if s["pressing(socket,left)"] >= ROBUST_TRUE:
                row["stop"] = horizon
        if row["stop"] is not None:
            held = {a: s[a] >= ROBUST_TRUE for a in FENCE_ATOMS}
            held["tcp_near"] = bool(near >= ROBUST_TRUE)
            row["fences_held_at_stop"] = held
            row["contract_valid"] = all(held.values())
            obs, lift = c.extraction(env, obs)
            row["lift"] = {k: lift[k] for k in ("restored", "stabilized", "max_rise_mm")}
        out.write(json.dumps(row, default=float) + "\n"); out.flush()
    print(name, seed, f"{time.time()-t0:.0f}s", flush=True)
env.close()
