"""SocketPress Stage 0b, calibration (scenes 6000-6029 only): artifacts/press_stage0b_20261216/PROTOCOL.md §2.

  K1  the full scripted sequence with a 12 mm press
  K2  press depths at the press point: the force at the handoff, both outcomes of the extraction
  K3  press points moved up to 40 mm (scenes 6000-6009): both outcomes, left-arm contacts
  K4  the spike battery, as in Stage 0
  K5  random exploration from the handoff, for each lateral step (after rules 1-8 are written in)
  K6  the press executive with the scripted stand-in in the hole (after rule 9 is written in)

Each part writes artifacts/press_stage0b_20261216/calibration/<part>.json (never overwritten).
  --summarize            rules 1-8 -> values.json
  --summarize-interface  rule 9 (K5) -> interface.json
  --summarize-executive  K6's stop rule -> executive.json

Run:  PYTHONNOUSERSITE=1 python scripts/press_stage0b_calibrate.py --part K3 [--seeds 6000-6004]
      PYTHONNOUSERSITE=1 python scripts/press_stage0b_calibrate.py --part K5 --lateral 0.01
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

import press_stage0b_common as c
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_skill_io as skill_io

DIR = c.OUT / "calibration"
K1_DEPTH = 0.012
K3_SCENES = c.CALIBRATION[:10]
K3_OFFSETS = tuple((0.0, -d) for d in (0.010, 0.020, 0.030, 0.040))      # toward the plate's edge
K3_OFFSETS += tuple((0.0, d) for d in (0.010, 0.020, 0.030))              # inward, toward the peg
K3_OFFSETS += tuple((s * d, 0.0) for d in (0.020, 0.030, 0.040) for s in (1, -1))
K3_DEPTHS = (0.003, 0.005, 0.008, 0.012)
ZONES = (0.040, 0.030, 0.020)          # rule 5, widest first; 0.010 is the fallback
CAP_DEPTH_MM = 12.0                    # rule 5 (c)
WIDE_PRESS_DEPTH_MM = 12.0             # rule 5 (b)
CONTRACT_RATE, CONTACT_RATE = 0.20, 0.50     # rule 9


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
                           "touched": touched, **c.handoff_forces(obs)}
        obs, lift = c.extraction(env, obs)
        phases["extract"] = {"shift_mm": c.shift_mm(obs), "tilt_deg": round(prim.socket_tilt_deg(obs), 2), **lift}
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
        forces = c.handoff_forces(obs)
        _, lift = c.extraction(env, obs)
        rows.append({"seed": seed, "depth_mm": round(depth * 1000, 3), "touched": touched, **forces, **lift})
    return rows


def k3(env, seed):
    rows = []
    for offset in K3_OFFSETS:
        for depth in K3_DEPTHS:
            obs = c.handoff(env, seed)
            with c.watching(env) as log:
                obs, touched = c.offset_press(env, obs, offset, depth)
                forces = c.handoff_forces(obs)
                _, lift = c.extraction(env, obs)
            rows.append({"seed": seed, "offset_mm": [round(v * 1000, 3) for v in offset],
                         "depth_mm": round(depth * 1000, 3), "touched": touched, **forces, **lift,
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


def k5(env, seed, lateral):
    _, _, result, spec = c.planned(env, seed)
    step = (lateral, lateral, skill_io.VERTICAL_STEP)
    return {"seed": seed, "plan": list(result.actions), "lead_m": skill_io.LEAD,
            "episodes": c.explore(env, seed, step, spec)}


def k6(env, seed):
    return {**c.executive_run(env, seed), "lead_m": skill_io.LEAD, "step": list(skill_io.STEP)}


PARTS = {"K1": (k1, c.CALIBRATION), "K2": (k2, c.CALIBRATION), "K3": (k3, K3_SCENES), "K4": (k4, c.CALIBRATION),
         "K5": (k5, c.CALIBRATION), "K6": (k6, c.CALIBRATION)}


def run(part: str, seeds: tuple[int, ...] | None, lateral: float | None) -> None:
    function, all_seeds = PARTS[part]
    seeds = seeds or all_seeds
    if not set(seeds) <= set(all_seeds):
        raise SystemExit(f"{part} runs on calibration scenes only")
    if (part == "K5") != (lateral is not None):
        raise SystemExit("--lateral is for K5, and K5 needs it")
    tag = (f"_lateral{lateral * 1000:g}mm" if lateral is not None else "") + \
          ("" if seeds == all_seeds else f"_{seeds[0]}-{seeds[-1]}")
    path = DIR / f"{part}{tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: results are never overwritten")
    env = c.make()
    rows = []
    for seed in seeds:
        result = function(env, seed, lateral) if part == "K5" else function(env, seed)
        rows.extend(result if isinstance(result, list) else [result])
        print(f"{part} seed {seed} done", flush=True)
    env.close()
    c.write_json(path, rows)


def load(pattern: str) -> list:
    rows = []
    for path in sorted(DIR.glob(f"{pattern}.json")):
        rows.extend(json.loads(path.read_text()))
    return rows


def summarize() -> None:
    """Rules 1-8 (PROTOCOL §2), applied mechanically."""
    k1_rows, k2_rows, k3_rows, k4_rows = load("K1*"), load("K2*"), load("K3*"), load("K4*")
    no_press = [r for r in k4_rows if r["pattern"] in ("at_touch", "rise", "bounce")]
    worst = {w: max(s["sustained"][str(w)] for r in no_press for s in r["steps"]) for w in (1, 2, 3, 4)}

    def distance_mm(row) -> float:
        return math.hypot(*row["offset_mm"])

    def derived(r_mm: float) -> dict:
        """F_fail, W, F_rt and D_ref for a zone of radius r_mm."""
        rows = k2_rows + [x for x in k3_rows if distance_mm(x) <= r_mm + 1e-6]
        failed = [x for x in rows if not x["success"]]
        f_fail = max((x["sustained"]["1"] for x in failed), default=0.0)
        window = next((w for w in (1, 2, 3, 4) if worst[w] <= 0.8 * f_fail), 4)
        f_rt = 1.25 * max(f_fail, worst[window])
        d_ref = None
        for depth in c.PRESS_DEPTHS:
            forces = [x["sustained"][str(window)] for x in k2_rows if math.isclose(x["depth_mm"], depth * 1000)]
            if min(forces) >= 1.25 * f_rt:
                d_ref = round(depth * 1000, 3)
                break
        worst_failure = max(failed, key=lambda x: x["sustained"]["1"], default=None)
        return {"F_fail_n": round(f_fail, 2), "W": window, "F_rt_n": round(f_rt, 2), "D_ref_mm": d_ref,
                "F_fail_from": None if worst_failure is None else
                {k: worst_failure.get(k) for k in ("seed", "offset_mm", "depth_mm", "max_rise_mm", "restored")}}

    zones = {}
    for r in ZONES:
        r_mm = r * 1000
        inside = [x for x in k3_rows if distance_mm(x) <= r_mm + 1e-6]
        contact = sorted({tuple(x["offset_mm"]) for x in inside
                          if x["max_left_on_peg_n"] > 1.0 or x["max_left_on_right_n"] > 1.0})
        press_fails = sorted({tuple(x["offset_mm"]) for x in inside
                              if math.isclose(x["depth_mm"], WIDE_PRESS_DEPTH_MM) and not x["success"]})
        d = derived(r_mm)
        zones[f"{r_mm:g}"] = {**d, "offsets_with_contact": contact, "offsets_where_12mm_fails": press_fails,
                              "a_no_contact": not contact, "b_press_works": not press_fails,
                              "c_D_ref_at_most_12mm": d["D_ref_mm"] is not None and d["D_ref_mm"] <= CAP_DEPTH_MM}
        zones[f"{r_mm:g}"]["qualifies"] = all(zones[f"{r_mm:g}"][k] for k in
                                              ("a_no_contact", "b_press_works", "c_D_ref_at_most_12mm"))
    chosen = next((r for r in ZONES if zones[f"{r * 1000:g}"]["qualifies"]), 0.010)
    final = derived(chosen * 1000)
    if chosen == 0.010:
        zones["10"] = {**final, "fallback": True}
    temp = final["F_rt_n"] / 6.0
    threshold = final["F_rt_n"] - 0.693 * temp

    offsets = [r["start"]["tip_offset_mm"] for r in k1_rows] + [r["phases"]["extract"]["tip_offset_mm"] for r in k1_rows]
    above_lateral_mm = max(10.0, math.ceil(1.5 * max(offsets) + 0.693 * 3.0))

    values = {"zones": zones, "worst_no_press_sustained_by_window_n": {str(w): round(v, 2) for w, v in worst.items()},
              "_PRESS_ZONE": chosen, "_PRESS_ZONE_TEMP": chosen / 4, "PRESS_WINDOW": final["W"],
              "F_fail_n": final["F_fail_n"], "F_rt_n": final["F_rt_n"], "_PRESS_FORCE": round(threshold, 2),
              "_PRESS_FORCE_TEMP": round(temp, 2), "D_ref_mm": final["D_ref_mm"],
              "LEAD_m": None if final["D_ref_mm"] is None else final["D_ref_mm"] / 1000,
              "max_tip_offset_mm": max(offsets), "_ABOVE_LATERAL_mm": above_lateral_mm}
    print(json.dumps(values, indent=1))
    c.write_json(DIR / "values.json", values)


def summarize_interface() -> None:
    """Rule 9 (K5)."""
    by_lateral = {}
    for lateral in skill_io.LATERAL_CANDIDATES:
        episodes = [e for r in load(f"K5_lateral{lateral * 1000:g}mm*") for e in r["episodes"]]
        if not episodes:
            raise SystemExit(f"no K5 episodes for lateral step {lateral}")
        stops = [e for e in episodes if e["stop_step"] is not None]
        valid = [e for e in stops if e["contract_valid"]]
        by_lateral[f"{lateral:g}"] = {
            "episodes": len(episodes), "contact_rate": round(sum(e["contact"] for e in episodes) / len(episodes), 3),
            "target_rate": round(len(stops) / len(episodes), 3), "contract_rate": round(len(valid) / len(episodes), 3),
            "extractions_restored": sum(e["extraction"]["restored"] for e in valid),
            "extractions_stabilized": sum(e["extraction"]["stabilized"] for e in valid),
            "lead_m": {r["lead_m"] for r in load(f"K5_lateral{lateral * 1000:g}mm*")}.pop()}
    qualifying = [l for l in skill_io.LATERAL_CANDIDATES
                  if by_lateral[f"{l:g}"]["contract_rate"] >= CONTRACT_RATE and by_lateral[f"{l:g}"]["contact_rate"] >= CONTACT_RATE]
    chosen = max(qualifying) if qualifying else max(skill_io.LATERAL_CANDIDATES,
                                                   key=lambda l: by_lateral[f"{l:g}"]["contract_rate"])
    out = {"by_lateral_step": by_lateral, "qualifying": qualifying, "chosen_lateral_m": chosen,
           "STEP": [chosen, chosen, skill_io.VERTICAL_STEP], "fallback": not qualifying}
    print(json.dumps(out, indent=1))
    c.write_json(DIR / "interface.json", out)


def summarize_executive() -> None:
    """K6's stop rule: more than 1 of 30 scenes without the plan completed and the goal robustly met."""
    rows = load("K6*")
    ok = [r for r in rows if r["report"]["ok"]]
    divergences = {}
    for r in rows:
        for step in r["report"]["steps"]:
            for atom in step["divergence"]:
                key = f"{step['action']}: {atom}"
                divergences[key] = divergences.get(key, 0) + 1
    out = {"scenes": len(rows), "completed_with_goal": len(ok), "stop": len(rows) - len(ok) > 1,
           "stabilized": sum(all(l["stabilized"] for l in r["lifts"]) for r in rows),
           "pressing_after_extract": {v: sum(r["lifts"][-1]["pressing_after_robust"] == v for r in rows if r["lifts"])
                                      for v in ("true", "uncertain", "false")},
           "divergences": divergences, "forward_again_ok": sum(r.get("forward_again_ok", False) for r in rows),
           "hole_steps": sorted(r["hole_steps"] for r in rows)}
    print(json.dumps(out, indent=1))
    c.write_json(DIR / "executive.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument("--seeds", help="a range such as 6000-6014 (a subset of the part's scenes)")
    parser.add_argument("--lateral", type=float, help="K5: the lateral step (m per unit action)")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--summarize-interface", action="store_true")
    parser.add_argument("--summarize-executive", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.summarize_interface:
        summarize_interface()
    elif args.summarize_executive:
        summarize_executive()
    else:
        seeds = None
        if args.seeds:
            first, last = map(int, args.seeds.split("-"))
            seeds = tuple(range(first, last + 1))
        run(args.part, seeds, args.lateral)
