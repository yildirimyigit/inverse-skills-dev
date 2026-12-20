"""SocketPress reaching handoff: how far can the socket be pushed before extract(peg,right) stops working?

Stage 4 of the training run (artifacts/press_reach_train_20261217) found that a learned press can meet its
contract, in_region(socket,home) included, and still leave extract(peg,right) unable to work: main seed 3
pushed the socket 6-15 mm sideways, inside the home predicate's robust band (13 mm), and the whole plan
restored the goal in 5 of 50 test scenes. This script measures, on calibration scenes only, which socket
displacements let the frozen extraction work.

One trial: the forward skill, then grasp and approach (the library), then the scripted press (slide, 8 mm
press: the Stage 4 reference), then a lateral drag: the left set-point moves `d` mm in direction `theta`
(world x-y), 1 mm per control step, and stays there, as a learned press's set-point does. Then the frozen
executive runs the rest of the plan, extract(peg,right) and withdraw(left), with its checks and retries.

Recorded per trial, before extract: the socket's displacement from home along each axis (the home
predicate's measure is the largest of the three), its tilt, the left set-point's lead over the hand, and
every predicate's score. After: the executive's steps, the complete goal judged without
in_region(socket,home) (the literal under calibration), and physical stabilization (the socket rises at
most 1 mm during the first lift). If the extraction worked, the forward skill runs again from the end
state (Stage 4's check: the goal is the forward skill's precondition, so it should be able to run), with
the socket's displacement measured just before it. Nothing here changes a predicate, the executive or a
skill.

Writes one JSON per call (refuses to overwrite).
Run (one shard per process):
  PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_home_calibrate.py --seeds 9400,9401 \
      --out artifacts/press_home_20261218/calibration/shard0.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import press_reach_stage4 as r4
import press_stage4_execute as s4
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs.press_hole_env import PressHoleEnv, load_spec, make_scene
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import spec_fences, spec_target

HOME = pdm.SOCKET_HOME
DIRECTIONS_DEG = tuple(range(0, 360, 45))
DRAGS_MM = (2, 4, 6, 8, 10, 12, 15, 18)
DRAG_PER_STEP = 0.001          # m of set-point travel per control step
SETTLE = 20                    # control steps held after the drag, before extract


def grid() -> list[tuple[int, int]]:
    """(direction in degrees, drag in mm): no drag once, then every drag in every direction."""
    return [(0, 0)] + [(theta, d) for d in DRAGS_MM for theta in DIRECTIONS_DEG]


def drag(env, obs, theta_deg: float, d_mm: float):
    """Move the left set-point d_mm along theta (world x-y), 1 mm per control step; it stays there."""
    start = env.unwrapped.setpoint["left"].copy()
    direction = np.array([np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg)), 0.0])
    for i in range(1, int(round(d_mm)) + 1):
        env.unwrapped.setpoint["left"] = start + direction * DRAG_PER_STEP * i
        obs = prim.step(env, obs)
    return prim.hold(env, obs, SETTLE)


def measured(env, obs) -> dict:
    shift = (prim.socket_pos(obs) - prim.home(obs)) * 1000
    lead = (env.unwrapped.setpoint["left"] - prim.tcp(obs, "left")) * 1000
    return {"shift_mm": [round(float(v), 3) for v in shift],
            "shift_linf_mm": round(float(np.abs(shift).max()), 3),
            "shift_xy_mm": round(float(np.linalg.norm(shift[:2])), 3),
            "tilt_deg": round(prim.socket_tilt_deg(obs), 3),
            "lead_mm": [round(float(v), 2) for v in lead],
            "scores": pex.scores(obs), **PressHoleEnv.physics(obs)}


def trial(env, seed, theta, d, start, forward, goal, domain, suffix, target, fences) -> dict:
    obs, rerolls = s4.inserted(env, seed, start, forward)
    row = {"seed": seed, "theta_deg": theta, "drag_mm": d, "forward_rerolls": rerolls}
    row["after_forward"] = measured(env, obs)
    obs = prim.grasp(env, obs)
    obs = pr.approach(env, obs)
    row["at_handoff"] = measured(env, obs)
    obs, row["touched"] = pr.scripted_press(env, obs, r4.D_REF)
    row["after_press"] = measured(env, obs)
    obs = drag(env, obs, theta, d)
    before = measured(env, obs)
    row["before_extract"] = before
    s = before["scores"]
    # The contract as the learned press is judged, without the literal under calibration: the target and
    # every other fence robustly held.
    row["valid_press_state"] = target.robustly_holds(s[target.atom]) and all(
        f.robustly_holds(s[f.atom]) for f in fences if f.atom != HOME)
    with r4.recording() as record:
        obs, report = pex.execute_plan(env, obs, suffix, goal=goal, domain=domain, learned={})
    final = report.final_scores
    row["steps"] = report.to_dict()["steps"]
    row["suffix_ok"] = all(step["ok"] for step in row["steps"]) and len(row["steps"]) == len(suffix)
    row["complete_goal"] = s4.judged(goal, final)
    row["goal_without_home"] = s4.judged(([a for a in goal[0] if a != HOME], goal[1]), final)
    first = s4.first_extraction(record)
    row["first_extraction"] = first
    row["stabilized"] = bool(first and first["stabilized"])
    row["extraction_ok"] = row["suffix_ok"] and row["goal_without_home"]["met"] and row["stabilized"]
    row["final"] = measured(env, obs)
    row["forward_again"] = s4.forward_again(env, obs, forward) if row["extraction_ok"] else None
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", default=None, help="smoke test only: 'theta:d,theta:d'")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")

    stage12 = r4.STAGE12
    spec = load_spec(stage12 / "hole_spec.json")
    target, fences = spec_target(spec), spec_fences(spec)
    goal = s4.goal_from_operator(stage12 / "stage1_operator.json")
    forward = s4.forward_effects(stage12 / "stage1_operator.json")
    starts = {frozenset(row["state"]) for row in json.loads((stage12 / "stage2_plan.json").read_text())["seeds"]}
    start = next(iter(starts))
    domain = pdm.domain()
    planned = hp.plan(domain, start, *goal)
    if list(planned.actions) != spec["plan"]:
        raise SystemExit("the plan differs from the trained one")
    suffix = [s for s in planned.steps if s.name in (r4.EXTRACT, "withdraw(left)")]
    cells = grid() if args.grid is None else [tuple(int(v) for v in c.split(":")) for c in args.grid.split(",")]

    env = make_scene()
    started = time.time()
    rows = []
    with pr.bound():
        for seed in args.seeds:
            for theta, d in cells:
                row = trial(env, seed, theta, d, start, forward, goal, domain, suffix, target, fences)
                rows.append(row)
                b = row["before_extract"]
                print(f"seed {seed} theta {theta:3d} drag {d:2d} mm: shift {b['shift_linf_mm']:5.1f} mm "
                      f"(xy {b['shift_xy_mm']:5.1f}) valid {row['valid_press_state']!s:5} "
                      f"extraction {'ok' if row['extraction_ok'] else 'FAILED'} "
                      f"forward again {'-' if row['forward_again'] is None else row['forward_again']['ok']}", flush=True)
    env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seeds": args.seeds, "grid": cells, "drag_per_step_m": DRAG_PER_STEP,
                                    "settle_steps": SETTLE, "press_depth_m": r4.D_REF,
                                    "minutes": round((time.time() - started) / 60, 1), "rows": rows}, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
