"""Scripted physics spike for the bimanual socket experiment (2026-12-09). No learning.

Three scripted trials, each from a fresh reset:
  insert     the right hand picks the peg from its source and inserts it; the left hand stays away.
             Q1a: the socket stays where it was.
  unsecured  the peg starts inserted; the right hand grasps it and lifts 15 cm. Q1b: the socket
             is lifted or moved.
  secured    the left hand first grasps the socket's tab and then holds its position (a servo to
             the grasp point, every step); the right hand extracts as above; then the left hand
             opens and retreats. Q2: the socket stays put, through extraction and release.

Modes:
  --mode nominal   the default parameters, all three trials at several socket positions
  --mode grid      mu x socket mass x spring stiffness: does the unsecured outcome follow the force
                   balance 2 mu k preload > m g, and does securing hold everywhere?
  --mode numerics  the nominal trials at a finer simulation setting, to show convergence

Run: PYTHONNOUSERSITE=1 python -I spike.py --mode nominal   (from this folder)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from transforms3d.quaternions import quat2mat

sys.path.insert(0, str(Path(__file__).parent))
import spike_env as se  # noqa: E402

HERE = Path(__file__).parent
G = 9.81
MOVED_MM = 10.0     # disturbed: the socket rose or slid at least 10 mm
STILL_MM = 3.0      # undisturbed: it never rose, and ended within, 3 mm


class Arms:
    """Both hands, driven by world-frame position targets through pd_ee_delta_pos. Every hand
    always has a target, so a hand that is not moving servoes to where it is told to stay."""

    def __init__(self, env):
        self.env = env
        self.u = env.unwrapped
        self.agents = {"left": self.u.left_agent, "right": self.u.right_agent}
        self.uid = dict(zip(("left", "right"), env.action_space.keys()))
        self.target = {arm: self.tcp(arm) for arm in self.agents}
        self.grip = {"left": 1.0, "right": 1.0}
        self.trace = []

    def tcp(self, arm):
        return self.agents[arm].tcp.pose.p[0].numpy().astype(np.float64)

    def socket_pos(self):
        return self.u.socket.pose.p[0].numpy().astype(np.float64)

    def peg_pos(self):
        return self.u.peg.pose.p[0].numpy().astype(np.float64)

    def _command(self, arm, scale):
        d = np.clip((self.target[arm] - self.tcp(arm)) / 0.1, -1, 1) * scale
        rot = quat2mat(self.agents[arm].robot.pose.q[0].numpy())
        return np.concatenate([rot.T @ d, [self.grip[arm]]]).astype(np.float32)

    def run(self, steps, scale=1.0, tol=None, moving=("left", "right")):
        for _ in range(steps):
            action = {self.uid[a]: self._command(a, scale) for a in self.agents}
            self.env.step(action)
            self.trace.append((self.socket_pos(), self.peg_pos()))
            if tol is not None and all(np.linalg.norm(self.target[a] - self.tcp(a)) < tol for a in moving):
                break

    def move(self, arm, xyz, steps=60, scale=1.0, tol=0.004):
        self.target[arm] = np.asarray(xyz, dtype=np.float64)
        self.run(steps, scale, tol, moving=(arm,))

    def gripper(self, arm, value, steps=15):
        self.grip[arm] = value
        self.run(steps)


def displacement(start, trace_from, arms):
    """Largest rise and final planar slide of the socket since `start`, in mm."""
    rise = max((s[2] - start[2]) for s, _ in arms.trace[trace_from:]) * 1000 if len(arms.trace) > trace_from else 0.0
    end = arms.socket_pos()
    return {"max_rise_mm": round(rise, 2), "final_rise_mm": round((end[2] - start[2]) * 1000, 2),
            "final_slide_mm": round(float(np.linalg.norm(end[:2] - start[:2])) * 1000, 2)}


def disturbed(d):
    return d["max_rise_mm"] >= MOVED_MM or d["final_slide_mm"] >= MOVED_MM or d["final_rise_mm"] >= MOVED_MM


def still(d):
    return d["max_rise_mm"] < STILL_MM and d["final_slide_mm"] < STILL_MM and abs(d["final_rise_mm"]) < STILL_MM


HALF_OPEN = 0.2     # gripper command for a 40 mm opening: wide enough for the 20 mm peg, clear of the left hand


def extract_right(arms, sock):
    """Grasp the peg 20 mm below its top and lift the hand 15 cm."""
    peg = arms.peg_pos()
    grasp_z = peg[2] + se.PEG_HALF[2] - 0.02
    arms.grip["right"] = HALF_OPEN
    arms.move("right", [peg[0], peg[1], 0.25], 80)
    arms.move("right", [peg[0], peg[1], grasp_z], 80, scale=0.5, tol=0.003)
    arms.gripper("right", -1.0)
    arms.move("right", [peg[0], peg[1], grasp_z + 0.15], 80, scale=0.5, tol=0.004)
    arms.run(10)
    peg_bottom = arms.peg_pos()[2] - se.PEG_HALF[2]
    return {"peg_out": bool(peg_bottom > arms.socket_pos()[2] + se.WALL_TOP + 0.005),
            "peg_bottom_above_socket_top_mm": round((peg_bottom - arms.socket_pos()[2] - se.WALL_TOP) * 1000, 1)}


def trial(env, kind, seed, socket_xy):
    env.reset(seed=seed, options={"socket_xy": socket_xy, "peg_inserted": kind != "insert"})
    arms = Arms(env)
    arms.run(10)                                   # settle
    sock0 = arms.socket_pos()
    out = {"kind": kind, "seed": seed, "socket_xy": list(socket_xy)}
    if kind == "insert":
        peg = arms.peg_pos()
        top = peg[2] + se.PEG_HALF[2]
        arms.move("right", [peg[0], peg[1], 0.25], 80)
        # grasp 50 mm below the top: a short lever, so the peg cannot pivot in the fingers when it meets the pads
        arms.move("right", [peg[0], peg[1], top - 0.05], 80, scale=0.5, tol=0.003)
        arms.gripper("right", -1.0)
        arms.move("right", [peg[0], peg[1], 0.25], 80, scale=0.5)
        hold_offset = arms.tcp("right") - arms.peg_pos()        # where the hand holds the peg
        mark = len(arms.trace)
        above = np.array([sock0[0], sock0[1], 0.25]) + np.array([hold_offset[0], hold_offset[1], 0.0])
        arms.move("right", above, 100, scale=0.5, tol=0.003)
        for _ in range(4):          # put the peg's axis, not the hand, over the hole (as a camera would)
            error = arms.socket_pos()[:2] - arms.peg_pos()[:2]
            above[:2] += error
            arms.move("right", above, 30, scale=0.3, tol=0.001)
        out["peg_axis_error_mm"] = round(float(np.linalg.norm(arms.socket_pos()[:2] - arms.peg_pos()[:2])) * 1000, 2)
        # press down: aim 30 mm below the floor, so the arm pushes the tip through the pads (tens of
        # newtons, as a robot inserting into a spring clip does), and stop on the peg's measured depth
        bottom_target = se.FLOOR_TOP + se.PEG_HALF[2] + hold_offset[2]
        arms.target["right"] = np.array([above[0], above[1], bottom_target - 0.03])
        for _ in range(120):
            arms.run(1, scale=0.5)
            if arms.peg_pos()[2] - se.PEG_HALF[2] < arms.socket_pos()[2] + se.FLOOR_TOP + 0.003:
                break
        arms.target["right"] = arms.tcp("right")
        arms.run(5)
        arms.gripper("right", 1.0)
        arms.move("right", [above[0], above[1], 0.25], 60)
        peg = arms.peg_pos()
        out["inserted"] = bool(np.linalg.norm(peg[:2] - arms.socket_pos()[:2]) < 0.004
                               and peg[2] - se.PEG_HALF[2] < arms.socket_pos()[2] + se.FLOOR_TOP + 0.006)
        out["socket"] = displacement(sock0, mark, arms)
        out["ok"] = out["inserted"] and still(out["socket"])
    elif kind == "unsecured":
        mark = len(arms.trace)
        out.update(extract_right(arms, sock0))
        out["socket"] = displacement(sock0, mark, arms)
        out["ok"] = disturbed(out["socket"])          # Q1b: the socket is expected to move
    else:
        # grip the socket's two x walls, 12 mm behind the peg's axis, half way up the walls
        grasp = sock0 + np.array([0.0, -0.012, (se.FLOOR_TOP + se.WALL_TOP) / 2])
        pre = grasp - 0.06 * se.LEFT_APPROACH
        arms.move("left", pre, 100, tol=0.003)
        arms.move("left", grasp, 80, scale=0.3, tol=0.002)
        out["left_grasp_error_mm"] = round(float(np.linalg.norm(arms.tcp("left") - grasp)) * 1000, 1)
        arms.gripper("left", -1.0)
        out["socket_after_grasp"] = displacement(sock0, 0, arms)
        mark = len(arms.trace)
        out.update(extract_right(arms, sock0))          # the left target stays fixed: it holds
        out["socket"] = displacement(sock0, mark, arms)
        arms.gripper("left", 1.0)
        arms.move("left", pre, 60)
        out["socket_after_release"] = displacement(sock0, 0, arms)
        out["ok"] = bool(out["peg_out"] and still(out["socket"]) and still(out["socket_after_release"]))
        # Added after the first smoke runs, reported beside the strict test, not instead of it: the
        # socket did not follow the peg (rose less than the 10 mm 'disturbed' line) and ended within
        # 5 mm of home. The strict 3 mm test sits at the simulated arm's own compliance (~6 N net
        # pull on a ~1500 N/m Cartesian stiffness gives ~4 mm).
        after = out["socket_after_release"]
        out["ok_functional"] = bool(out["peg_out"] and out["socket"]["max_rise_mm"] < MOVED_MM
                                    and after["final_slide_mm"] < 5.0 and abs(after["final_rise_mm"]) < 5.0)
    return out


POSITIONS = [(0.0, 0.0), (0.08, 0.0), (-0.08, 0.0), (0.0, 0.05), (0.0, -0.05)]


def run_set(params, kinds, seeds, positions, label):
    env = gym.make("SocketSpike-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                   sim_backend="cpu", params=params)
    rows = []
    for kind in kinds:
        for (pos, seed) in itertools.product(positions, seeds):
            rng = np.random.default_rng(seed)
            xy = (pos[0] + rng.uniform(-0.01, 0.01), pos[1] + rng.uniform(-0.01, 0.01))
            t0 = time.time()
            row = trial(env, kind, seed, xy)
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f"  [{label}] {kind:9s} pos {pos} seed {seed}: ok={row['ok']} socket {row['socket']}"
                  + (f" peg_out={row.get('peg_out')}" if "peg_out" in row else "")
                  + (f" inserted={row.get('inserted')}" if "inserted" in row else "")
                  + f" ({row['seconds']}s)", flush=True)
    env.close()
    summary = {k: f"{sum(r['ok'] for r in rows if r['kind'] == k)}/{sum(r['kind'] == k for r in rows)}" for k in kinds}
    if "secured" in kinds:
        sec = [r for r in rows if r["kind"] == "secured"]
        summary["secured_functional"] = f"{sum(r['ok_functional'] for r in sec)}/{len(sec)}"
        summary["secured_max_rise_mm"] = max(r["socket"]["max_rise_mm"] for r in sec)
        summary["secured_final_slide_mm_max"] = max(r["socket_after_release"]["final_slide_mm"] for r in sec)
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("nominal", "grid", "numerics", "smoke"), required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = HERE / f"spike_{args.mode}{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; saved results are never overwritten (use --tag)")
    kinds = ("insert", "unsecured", "secured")
    record = {"mode": args.mode, "defaults": se.DEFAULTS, "criteria": {"disturbed_mm": MOVED_MM, "still_mm": STILL_MM}}
    if args.mode == "smoke":
        rows, summary = run_set({}, kinds, [0], [(0.0, 0.0)], "smoke")
        record.update(rows=rows, summary=summary)
    elif args.mode == "nominal":
        rows, summary = run_set({}, kinds, [0, 1, 2, 3], POSITIONS, "nominal")
        record.update(rows=rows, summary=summary)
    elif args.mode == "numerics":
        record["sets"] = {}
        for label, params in (("1000Hz_100it", {"sim_freq": 1000, "solver_iters": 100}),
                              ("100Hz_15it_maniskill_default", {"sim_freq": 100, "solver_iters": 15})):
            rows, summary = run_set(params, kinds, [0, 1], POSITIONS[:3], label)
            record["sets"][label] = {"params": params, "summary": summary, "rows": rows}
    else:
        record["configs"] = []
        for mu, mass, k in itertools.product((0.3, 0.5, 0.8), (0.2, 0.5, 1.0), (2500.0, 5000.0, 10000.0)):
            params = {"mu": mu, "socket_mass": mass, "pad_k": k}
            retention = 2 * mu * k * se.DEFAULTS["preload"]
            rows, summary = run_set(params, ("unsecured", "secured"), [0, 1], [(0.0, 0.0)], f"mu{mu} m{mass} k{k:.0f}")
            lifted = [disturbed(r["socket"]) for r in rows if r["kind"] == "unsecured"]
            record["configs"].append({"params": params, "retention_N": retention, "weight_N": mass * G,
                                      "predicted_lift": retention > mass * G, "observed_lift": lifted,
                                      "summary": summary, "rows": rows})
            print(f"== mu {mu} m {mass} k {k:.0f}: retention {retention:.1f} N vs weight {mass * G:.1f} N -> "
                  f"predicted lift {retention > mass * G}, observed {lifted}; secured {summary['secured']}", flush=True)
    out.write_text(json.dumps(record, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
