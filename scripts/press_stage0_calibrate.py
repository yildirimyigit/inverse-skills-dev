"""SocketPress Stage 0, calibration (scenes 6000-6029 only): artifacts/press_stage0_20261216/PROTOCOL.md §2.

  K1  the full scripted sequence with a 12 mm press: shifts, tilt, left-hand contacts, the tip's
      offset from the socket's axis
  K2  press depths at the press point: the sustained force at the handoff, the extraction's outcome
  K3  press points moved 10-20 mm (scenes 6000-6009): outcome and left-hand contacts
  K4  the spike battery: impacts followed by no press, a release, a light press, bounces

Each part writes artifacts/press_stage0_20261216/calibration/<part>.json (never overwritten);
`--summarize` applies the protocol's rules to them and writes values.json.

Run:  PYTHONNOUSERSITE=1 python scripts/press_stage0_calibrate.py --part K2
      PYTHONNOUSERSITE=1 python scripts/press_stage0_calibrate.py --summarize
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

import press_stage0_common as c
from inverse_skills.envs import press_primitives as prim

DIR = c.OUT / "calibration"
K1_DEPTH = 0.012
K3_SCENES = c.CALIBRATION[:10]
K3_OFFSETS = ((0.0, -0.010), (0.0, -0.020), (0.0, 0.010), (0.0, 0.020), (-0.020, 0.0), (0.020, 0.0))
K3_DEPTHS = (0.003, 0.005, 0.008)


def extraction(env, obs) -> dict:
    """Extract and summarize: the outcome and what happened during the lift."""
    with c.watching(env) as log:
        obs = prim.extract(env, obs)
    s = c.scores(obs)
    rise = max(r["shift"][2] for r in log)
    return {"success": c.succeeded(s, rise), "scores": s,
            "max_rise_mm": round(rise, 2),
            "max_tilt_deg": round(max(r["tilt"] for r in log), 2),
            "min_step_mean_during": round(min(r["step_mean"] for r in log), 2),
            "final_shift_mm": c.shift_mm(obs), "tip_offset_mm": c.tip_offset_mm(obs)}


def handoff_forces(obs) -> dict:
    return {"step_means": [round(float(v), 2) for v in prim.press_history(obs)],
            "end": round(prim.press_end(obs), 2),
            "sustained": {w: round(c.sustained(obs, w), 2) for w in (1, 2, 3, 4)}}


def k1(env, seed):
    phases = {}
    with c.watching(env) as log:
        obs = prim.reset(env, seed)
        start = {"scores": c.scores(obs), "tip_offset_mm": c.tip_offset_mm(obs)}
        for name, motion in (("forward", prim.forward), ("grasp", prim.grasp), ("approach", prim.approach)):
            obs = motion(env, obs)
            phases[name] = {"shift_mm": c.shift_mm(obs), "tilt_deg": round(prim.socket_tilt_deg(obs), 2)}
        obs, touched = prim.press(env, obs, K1_DEPTH)
        phases["press"] = {"shift_mm": c.shift_mm(obs), "tilt_deg": round(prim.socket_tilt_deg(obs), 2),
                           "touched": touched, **handoff_forces(obs)}
        obs = prim.extract(env, obs)
        phases["extract"] = {"shift_mm": c.shift_mm(obs), "tilt_deg": round(prim.socket_tilt_deg(obs), 2),
                             "tip_offset_mm": c.tip_offset_mm(obs), "scores": c.scores(obs)}
        obs = prim.withdraw(env, obs)
        phases["withdraw"] = {"shift_mm": c.shift_mm(obs), "scores": c.scores(obs)}
    return {"seed": seed, "start": start, "phases": phases,
            "max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
            "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2),
            "max_tilt_deg": round(max(r["tilt"] for r in log), 2)}


def k2(env, seed):
    rows = []
    for depth in c.PRESS_DEPTHS:
        obs = c.handoff(env, seed)
        obs, touched = prim.press(env, obs, depth)
        rows.append({"seed": seed, "depth_mm": depth * 1000, "touched": touched, **handoff_forces(obs),
                     **extraction(env, obs)})
    return rows


def k3(env, seed):
    rows = []
    for offset in K3_OFFSETS:
        for depth in K3_DEPTHS:
            obs = c.handoff(env, seed)
            with c.watching(env) as log:
                obs, touched = c.offset_press(env, obs, offset, depth)
                forces = handoff_forces(obs)
                result = extraction(env, obs)
            rows.append({"seed": seed, "offset_mm": [v * 1000 for v in offset], "depth_mm": depth * 1000,
                         "touched": touched, **forces, **result,
                         "max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
                         "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2)})
    return rows


def k4(env, seed):
    rows = []
    for speed in c.SPIKE_SPEEDS:
        for pattern in c.SPIKE_PATTERNS:
            obs = c.handoff(env, seed)
            obs, log = c.spike(env, obs, speed, pattern)
            rows.append({"seed": seed, "speed_mm": speed * 1000, "pattern": pattern, "steps": log,
                         "settled_end_n": round(prim.press_end(obs), 2)})
    return rows


PARTS = {"K1": (k1, c.CALIBRATION), "K2": (k2, c.CALIBRATION), "K3": (k3, K3_SCENES), "K4": (k4, c.CALIBRATION)}


def run(part: str) -> None:
    function, seeds = PARTS[part]
    path = DIR / f"{part}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: results are never overwritten")
    env = c.make()
    rows = []
    for seed in seeds:
        result = function(env, seed)
        rows.extend(result if isinstance(result, list) else [result])
        print(f"{part} seed {seed} done", flush=True)
    env.close()
    c.write_json(path, rows)


def summarize() -> None:
    """The protocol's rules (§2), applied mechanically."""
    k1_rows = json.loads((DIR / "K1.json").read_text())
    k2_rows = json.loads((DIR / "K2.json").read_text())
    k3_rows = json.loads((DIR / "K3.json").read_text())
    k4_rows = json.loads((DIR / "K4.json").read_text())

    # rule 5 first (the zone depends only on contacts), then rules 1-4 on the presses it keeps
    contact = any(r["max_left_on_peg_n"] > 1.0 or r["max_left_on_right_n"] > 1.0 for r in k3_rows)
    zone = 0.010 if contact else 0.020

    def failures(max_offset):
        rows = k2_rows + [r for r in k3_rows if max(abs(v) for v in r["offset_mm"]) <= max_offset * 1000]
        return [r["sustained"]["1"] for r in rows if not r["success"]]

    def window_and_threshold(f_fail):
        no_press = [r for r in k4_rows if r["pattern"] in ("at_touch", "rise", "bounce")]
        worst = {w: max(s["sustained"][str(w)] for r in no_press for s in r["steps"]) for w in (1, 2, 3, 4)}
        window = next((w for w in (1, 2, 3, 4) if worst[w] <= 0.8 * f_fail), 4)
        return window, worst, 1.25 * max(f_fail, worst[window])

    f_fail = max(failures(0.020), default=0.0)          # rule 1: every failed K2 and K3 extraction
    window, worst, f_rt = window_and_threshold(f_fail)
    if f_rt > 40.0 and zone > 0.010:
        zone = 0.010
        f_fail = max(failures(zone), default=0.0)
        window, worst, f_rt = window_and_threshold(f_fail)
    temp = f_rt / 6.0
    threshold = f_rt - 0.693 * temp

    # rule 6: the reference press
    d_ref = None
    for depth in c.PRESS_DEPTHS:
        forces = [r["sustained"][str(window)] for r in k2_rows if math.isclose(r["depth_mm"], depth * 1000)]
        if min(forces) >= 1.25 * f_rt:
            d_ref = depth
            break

    # rule 7: above's lateral reach
    offsets = [r["start"]["tip_offset_mm"] for r in k1_rows] + [r["phases"]["extract"]["tip_offset_mm"] for r in k1_rows]
    above_lateral_mm = max(10.0, math.ceil(1.5 * max(offsets) + 0.693 * 3.0))

    values = {"F_fail_n": round(f_fail, 2), "worst_no_press_sustained_by_window_n": {w: round(v, 2) for w, v in worst.items()},
              "PRESS_WINDOW": window, "F_rt_n": round(f_rt, 2), "_PRESS_FORCE": round(threshold, 2),
              "_PRESS_FORCE_TEMP": round(temp, 2), "k3_left_contact": contact, "_PRESS_ZONE": zone,
              "_PRESS_ZONE_TEMP": zone / 4, "D_ref_mm": None if d_ref is None else d_ref * 1000,
              "max_tip_offset_mm": max(offsets), "_ABOVE_LATERAL_mm": above_lateral_mm}
    print(json.dumps(values, indent=1))
    c.write_json(DIR / "values.json", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        run(args.part)
