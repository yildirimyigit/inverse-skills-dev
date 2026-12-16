"""SocketPress Stage 0b, evaluation (scenes 6300-6349 and 6400-6449): artifacts/press_stage0b_20261216/PROTOCOL.md §3.

  E12  start, forward, the library with the scripted press against the model (every literal, every
       step), restoration, the 1 mm rise reported apart, the left arm's clearance, the forward again
  E3   the premise: extraction with the left hand at rest
  E4   does pressing predict the extraction? (10 press depths per scene; its depth 0 is E3 ii)
  E5   the hold rule: SocketPeg-v1's re-anchoring instead of the set-point
  E6   the spike battery
  E7   random exploration from the handoff in the calibrated interface, with the contract checked
  E8   the press executive with the scripted stand-in in the hole, then the forward again

Refuses to run unless press_predicates.py and press_skill_io.py are the files frozen after
calibration (their sha256 in calibration/frozen.json). Each part writes
artifacts/press_stage0b_20261216/evaluation/<part>.json (never overwritten); `--summarize` checks
the gates.

Run:  PYTHONNOUSERSITE=1 python scripts/press_stage0b_evaluate.py --part E4 [--seeds 6300-6324]
      PYTHONNOUSERSITE=1 python scripts/press_stage0b_evaluate.py --summarize
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import press_stage0b_common as c
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_skill_io as skill_io
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE

DIR = c.OUT / "evaluation"
CAL = c.OUT / "calibration"
FROZEN_FILES = ("src/inverse_skills/envs/press_predicates.py", "src/inverse_skills/envs/press_skill_io.py")


def frozen_values() -> dict:
    frozen = json.loads((CAL / "frozen.json").read_text())
    for name in FROZEN_FILES:
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != frozen["sha256"][name]:
            raise SystemExit(f"{name} is not the file frozen after calibration")
    return {**json.loads((CAL / "values.json").read_text()), "interface": json.loads((CAL / "interface.json").read_text())}


def matches(s: dict[str, float], true: set[str]) -> bool:
    """Every atom robust, and the robustly true ones exactly `true`."""
    r = c.robust(s)
    return not r["uncertain"] and set(r["true"]) == set(true)


def differences(s: dict[str, float], predicted: set[str]) -> dict[str, str]:
    """The atoms whose measured robust value is not the model's: atom -> what was measured."""
    out = {}
    for atom, score in s.items():
        measured = c.robust_value(score)
        if measured != ("true" if atom in predicted else "false"):
            out[atom] = measured
    return out


def e12(env, seed, values):
    domain = pdm.domain(extra_actions=[pdm.scripted_press()])
    actions = {a.name: a for a in domain.actions}
    depth = values["D_ref_mm"] / 1000
    steps, lift, forces = [], None, None
    with c.watching(env) as log:
        obs = prim.reset(env, seed)
        start = c.scores(obs)
        start_ok = matches(start, set(c.GOAL_POSITIVE))
        obs = prim.forward(env, obs)
        after_forward = c.scores(obs)
        forward_ok = matches(after_forward, c.AFTER_FORWARD_TRUE)
        predicted = frozenset(c.robust(after_forward)["true"])
        sequence = (("grasp(peg,right)", prim.grasp), ("approach(socket,left)", prim.approach),
                    ("press(socket,left)", lambda e, o: prim.press(e, o, depth)[0]),
                    ("extract(peg,right)", None), ("withdraw(left)", prim.withdraw))
        for name, motion in sequence:
            predicted = domain.apply(predicted, actions[name])
            if motion is None:
                obs, lift = c.extraction(env, obs)
            else:
                obs = motion(env, obs)
            if name == "press(socket,left)":
                forces = c.handoff_forces(obs)
            s = c.scores(obs)
            steps.append({"action": name, "as_modelled": matches(s, set(predicted)),
                          "differs": differences(s, set(predicted)), "robust": c.robust(s), "shift_mm": c.shift_mm(obs)})
        final = c.scores(obs)
        clearance = {"max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
                     "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2)}
        obs = prim.forward(env, obs)
        again = c.scores(obs)
    return {"seed": seed, "start_ok": start_ok, "start": start, "forward_ok": forward_ok,
            "after_forward": after_forward, "press_forces": forces, "steps": steps,
            "all_as_modelled": all(s["as_modelled"] for s in steps), "lift": lift,
            "restored": matches(final, set(c.GOAL_POSITIVE)), "final": final, **clearance,
            "forward_again_ok": matches(again, c.AFTER_FORWARD_TRUE), "forward_again": again,
            "max_tilt_deg": round(max(r["tilt"] for r in log), 2)}


def e3(env, seed, values):
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
    _, lift = c.extraction(env, obs)
    return {"seed": seed, **lift}


def e4(env, seed, values):
    rows = []
    for depth in c.PRESS_DEPTHS:
        obs = c.handoff(env, seed)
        obs, touched = prim.press(env, obs, depth)
        forces = c.handoff_forces(obs)
        at_handoff = c.scores(obs)[pdm.PRESSING]
        _, lift = c.extraction(env, obs)
        rows.append({"seed": seed, "depth_mm": round(depth * 1000, 3), "touched": touched,
                     "pressing_at_handoff": at_handoff, **forces, **lift})
    return rows


def e5(env, seed, values):
    obs = c.handoff(env, seed)
    obs, _ = prim.press(env, obs, values["D_ref_mm"] / 1000)
    at_handoff = c.scores(obs)[pdm.PRESSING]
    env.unwrapped.setpoint["left"] = prim.tcp(obs, "left")       # SocketPeg-v1's rule: re-anchor
    _, lift = c.extraction(env, obs)
    return {"seed": seed, "pressing_at_handoff": at_handoff, **lift}


def e6(env, seed, values):
    rows = []
    for speed in c.SPIKE_SPEEDS:
        for pattern in c.SPIKE_PATTERNS:
            obs = c.handoff(env, seed)
            obs, log = c.spike(env, obs, speed, pattern)
            settled = prim.press_end(obs)
            robust_steps = [i for i, r in enumerate(log) if r["pressing_score"] >= ROBUST_TRUE]
            rows.append({"seed": seed, "speed_mm": speed * 1000, "pattern": pattern, "settled_end_n": round(settled, 2),
                         "robust_steps": robust_steps, "max_pressing_score": round(max(r["pressing_score"] for r in log), 4),
                         "premature": bool(robust_steps) and settled < values["F_rt_n"], "steps": log})
    return rows


def e7(env, seed, values):
    _, _, result, spec = c.planned(env, seed)
    return {"seed": seed, "plan": list(result.actions), "step": list(skill_io.STEP), "lead_m": skill_io.LEAD,
            "episodes": c.explore(env, seed, skill_io.STEP, spec)}


def e8(env, seed, values):
    return {**c.executive_run(env, seed), "lead_m": skill_io.LEAD, "step": list(skill_io.STEP)}


PARTS = {"E12": (e12, c.EVALUATION), "E3": (e3, c.EVALUATION), "E4": (e4, c.EVALUATION),
         "E5": (e5, c.EVALUATION), "E6": (e6, c.EVALUATION), "E7": (e7, c.EXPLORATION), "E8": (e8, c.EVALUATION)}


def run(part: str, seeds: tuple[int, ...] | None) -> None:
    values = frozen_values()
    function, all_seeds = PARTS[part]
    seeds = seeds or all_seeds
    if not set(seeds) <= set(all_seeds):
        raise SystemExit(f"{part} runs on its own scenes only")
    tag = "" if seeds == all_seeds else f"_{seeds[0]}-{seeds[-1]}"
    path = DIR / f"{part}{tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: results are never overwritten")
    env = c.make()
    rows = []
    for seed in seeds:
        result = function(env, seed, values)
        rows.extend(result if isinstance(result, list) else [result])
        print(f"{part} seed {seed} done", flush=True)
    env.close()
    c.write_json(path, rows)


def load(part: str) -> list:
    rows = []
    for path in sorted(DIR.glob(f"{part}.json")) + sorted(DIR.glob(f"{part}_*.json")):
        rows.extend(json.loads(path.read_text()))
    return rows


def rate(part, whole) -> float:
    return len(part) / max(1, len(whole))


def summarize() -> None:
    values = frozen_values()
    out = {}

    e12_rows = load("E12")
    out["E1"] = {"start_ok": sum(r["start_ok"] for r in e12_rows), "forward_ok": sum(r["forward_ok"] for r in e12_rows),
                 "scenes": len(e12_rows)}
    out["E1"]["pass"] = out["E1"]["start_ok"] >= 49 and out["E1"]["forward_ok"] >= 49
    differs = {}
    for r in e12_rows:
        for step in r["steps"]:
            for atom, measured in step["differs"].items():
                key = f"after {step['action']}: {atom} measured {measured}"
                differs[key] = differs.get(key, 0) + 1
    out["E2"] = {"i_as_modelled": sum(r["all_as_modelled"] for r in e12_rows), "i_differences": differs,
                 "ii_restored": sum(r["restored"] for r in e12_rows),
                 "iii_clear": sum(r["max_left_on_peg_n"] < 1.0 and r["max_left_on_right_n"] < 1.0 for r in e12_rows),
                 "iv_forward_again": sum(r["forward_again_ok"] for r in e12_rows),
                 "v_stabilized": sum(r["lift"]["stabilized"] for r in e12_rows), "scenes": len(e12_rows),
                 "max_rise_mm": max(r["lift"]["max_rise_mm"] for r in e12_rows),
                 "max_final_shift_mm": max(max(abs(v) for v in r["steps"][-1]["shift_mm"][:2]) for r in e12_rows)}
    e2 = out["E2"]
    e2["pass"] = (e2["i_as_modelled"] >= 49 and e2["ii_restored"] >= 49 and e2["iii_clear"] == 50
                  and e2["iv_forward_again"] >= 49 and e2["v_stabilized"] >= 49)

    e3_rows, e4_rows = load("E3"), load("E4")
    depth0 = [r for r in e4_rows if r["depth_mm"] == 0.0]
    out["E3"] = {"i_not_stabilized": sum(not r["stabilized"] for r in e3_rows), "i_not_restored": sum(not r["restored"] for r in e3_rows),
                 "i_rise_mm": [min(r["max_rise_mm"] for r in e3_rows), max(r["max_rise_mm"] for r in e3_rows)],
                 "ii_not_stabilized": sum(not r["stabilized"] for r in depth0), "ii_not_restored": sum(not r["restored"] for r in depth0),
                 "ii_rise_mm": [min(r["max_rise_mm"] for r in depth0), max(r["max_rise_mm"] for r in depth0)],
                 "scenes": [len(e3_rows), len(depth0)]}
    out["E3"]["pass"] = out["E3"]["i_not_stabilized"] >= 49 and out["E3"]["ii_not_stabilized"] >= 49

    classes = {"robust_true": lambda v: v >= ROBUST_TRUE, "uncertain": lambda v: ROBUST_FALSE < v < ROBUST_TRUE,
               "robust_false": lambda v: v <= ROBUST_FALSE}
    by_class = {}
    for name, test in classes.items():
        rows = [r for r in e4_rows if test(r["pressing_at_handoff"])]
        by_class[name] = {"handoffs": len(rows), "restored": sum(r["restored"] for r in rows),
                          "stabilized": sum(r["stabilized"] for r in rows), "both": sum(r["success"] for r in rows)}
    true_rows = [r for r in e4_rows if r["pressing_at_handoff"] >= ROBUST_TRUE]
    at_ref = [r for r in e4_rows if math.isclose(r["depth_mm"], values["D_ref_mm"])]
    by_depth = {}
    for depth in c.PRESS_DEPTHS:
        rows = [r for r in e4_rows if math.isclose(r["depth_mm"], depth * 1000)]
        handoff = [r["sustained"]["1"] for r in rows]
        by_depth[f"{depth * 1000:g}"] = {
            "handoff_force_n": [min(handoff), max(handoff)],
            "pressing_true_uncertain_false": [sum(classes[k](r["pressing_at_handoff"]) for r in rows) for k in classes],
            "restored": sum(r["restored"] for r in rows), "stabilized": sum(r["stabilized"] for r in rows),
            "max_rise_mm": max(r["max_rise_mm"] for r in rows)}
    out["E4"] = {"by_class": by_class, "by_depth": by_depth,
                 "i_restored_rate": rate([r for r in true_rows if r["restored"]], true_rows),
                 "ii_stabilized_rate": rate([r for r in true_rows if r["stabilized"]], true_rows),
                 "iii_robust_true_at_D_ref": sum(r["pressing_at_handoff"] >= ROBUST_TRUE for r in at_ref),
                 "iv_pressing_robust_throughout": sum(r["pressing_robust_throughout"] for r in true_rows),
                 "iv_pressing_after_extract": {v: sum(r["pressing_after_robust"] == v for r in true_rows)
                                               for v in ("true", "uncertain", "false")}}
    e4 = out["E4"]
    e4["pass"] = e4["i_restored_rate"] >= 0.98 and e4["ii_stabilized_rate"] >= 0.98 and e4["iii_robust_true_at_D_ref"] >= 45

    e5_rows = load("E5")
    out["E5"] = {"restored": sum(r["restored"] for r in e5_rows), "stabilized": sum(r["stabilized"] for r in e5_rows),
                 "scenes": len(e5_rows), "rise_mm": [min(r["max_rise_mm"] for r in e5_rows), max(r["max_rise_mm"] for r in e5_rows)]}

    e6_rows = load("E6")
    out["E6"] = {"episodes": len(e6_rows), "premature": sum(r["premature"] for r in e6_rows),
                 "max_score_by_pattern": {p: max(r["max_pressing_score"] for r in e6_rows if r["pattern"] == p)
                                          for p in c.SPIKE_PATTERNS}}
    out["E6"]["pass"] = out["E6"]["premature"] == 0

    episodes = [e for r in load("E7") for e in r["episodes"]]
    stops = [e for e in episodes if e["stop_step"] is not None]
    valid = [e for e in stops if e["contract_valid"]]
    out["E7"] = {"episodes": len(episodes), "handoff_ok": sum(e["handoff_ok"] for e in episodes),
                 "step": values["interface"]["STEP"], "lead_m": values["LEAD_m"],
                 "contact_rate": rate([e for e in episodes if e["contact"]], episodes),
                 "target_rate": rate(stops, episodes), "i_contract_rate": rate(valid, episodes),
                 "stops_with_a_fence_not_held": {f: sum(f in e["fences_not_held_at_stop"] for e in stops)
                                                 for f in sorted({f for e in stops for f in e["fences_not_held_at_stop"]})},
                 "stop_steps": sorted(e["stop_step"] for e in valid),
                 "ii_restored": sum(e["extraction"]["restored"] for e in valid),
                 "ii_stabilized": sum(e["extraction"]["stabilized"] for e in valid), "ii_extractions": len(valid),
                 "episodes_with_a_fence_robustly_broken_at_some_step": sum(e["steps_with_a_fence_robustly_broken"] > 0 for e in episodes),
                 "episodes_with_reward_above_minus_0.9": sum(e["steps_reward_above_minus_0.9"] > 0 for e in episodes)}
    e7 = out["E7"]
    e7["pass"] = (e7["i_contract_rate"] >= 0.10 and e7["contact_rate"] >= 0.50
                  and e7["ii_restored"] >= 0.98 * len(valid) and e7["ii_stabilized"] >= 0.98 * len(valid) and len(valid) > 0)

    e8_rows = load("E8")
    divergences, uncertain, broken = {}, {}, {}
    for r in e8_rows:
        for step in r["report"]["steps"]:
            for atom in step["divergence"]:
                divergences[f"after {step['action']}: {atom}"] = divergences.get(f"after {step['action']}: {atom}", 0) + 1
            for atom in step["uncertain"]:
                uncertain[f"after {step['action']}: {atom}"] = uncertain.get(f"after {step['action']}: {atom}", 0) + 1
            for atom in step["fences_broken"]:
                broken[f"after {step['action']}: {atom}"] = broken.get(f"after {step['action']}: {atom}", 0) + 1
    out["E8"] = {"scenes": len(e8_rows), "i_completed_with_goal": sum(r["report"]["ok"] for r in e8_rows),
                 "ii_stabilized": sum(bool(r["lifts"]) and all(l["stabilized"] for l in r["lifts"]) for r in e8_rows),
                 "failed_steps": sorted({f"{s['action']}: {s['detail']}" for r in e8_rows for s in r["report"]["steps"] if not s["ok"]}),
                 "attempts_above_1": sum(s["attempts"] > 1 for r in e8_rows for s in r["report"]["steps"]),
                 "divergences": divergences, "uncertain": uncertain, "fences_broken": broken,
                 "pressing_after_extract": {v: sum(r["lifts"][-1]["pressing_after_robust"] == v for r in e8_rows if r["lifts"])
                                            for v in ("true", "uncertain", "false")},
                 "force_before_extract_n": [min(r["before_extract"]["force"]["sustained"]["1"] for r in e8_rows if r["before_extract"]),
                                            max(r["before_extract"]["force"]["sustained"]["1"] for r in e8_rows if r["before_extract"])],
                 "hole_steps": sorted(r["hole_steps"] for r in e8_rows),
                 "forward_again_ok": sum(r.get("forward_again_ok", False) for r in e8_rows),
                 "clear": sum(r["max_left_on_peg_n"] < 1.0 and r["max_left_on_right_n"] < 1.0 for r in e8_rows)}
    out["E8"]["pass"] = out["E8"]["i_completed_with_goal"] >= 49 and out["E8"]["ii_stabilized"] >= 49

    print(json.dumps(out, indent=1))
    c.write_json(DIR / "summary.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument("--seeds", help="a range such as 6300-6324 (a subset of the part's scenes)")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        seeds = None
        if args.seeds:
            first, last = map(int, args.seeds.split("-"))
            seeds = tuple(range(first, last + 1))
        run(args.part, seeds)
