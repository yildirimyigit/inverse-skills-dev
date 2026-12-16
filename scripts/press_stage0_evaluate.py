"""SocketPress Stage 0, evaluation (scenes 6100-6149 and 6200-6249): artifacts/press_stage0_20261216/PROTOCOL.md §3.

  E1+E2  start, forward, the library with the scripted press against the model, restoration, the
         left hand's clearance, the forward skill again from the restored state
  E3     the premise: extraction with the left hand at rest
  E4     does pressing predict extraction? (10 press depths per scene)
  E5     the hold rule: SocketPeg-v1's re-anchoring instead of the set-point
  E6     the spike battery
  E7     random exploration from the handoff, in the draft action interface (two step sizes)

Refuses to run unless press_predicates.py is the file frozen after calibration (its sha256 in
calibration/frozen.json). Each part writes artifacts/press_stage0_20261216/evaluation/<part>.json
(never overwritten); `--summarize` checks the gates.

Run:  PYTHONNOUSERSITE=1 python scripts/press_stage0_evaluate.py --part E4 [--seeds 6100-6124]
      PYTHONNOUSERSITE=1 python scripts/press_stage0_evaluate.py --summarize
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import press_stage0_common as c
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_skill_io as skill_io
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import ROBUST_TRUE, robustly_unmet
from inverse_skills.operators.restoration import hole_reward

DIR = c.OUT / "evaluation"
CAL = c.OUT / "calibration"
PREDICATES = Path("src/inverse_skills/envs/press_predicates.py")
GOAL_POSITIVE = (pdm.GRASPED, pdm.ABOVE, pdm.SOCKET_HOME)        # the forward precondition, as designed
GOAL_NEGATIVE = (pdm.PEG_IN, pdm.PRESSING, pdm.LEFT_NEAR)
AFTER_FORWARD_TRUE = {pdm.PEG_IN, pdm.SOCKET_HOME}
EXPLORATION_EPISODES = 4
EXPLORATION_STEPS = 40


def frozen_values() -> dict:
    frozen = json.loads((CAL / "frozen.json").read_text())
    digest = hashlib.sha256(PREDICATES.read_bytes()).hexdigest()
    if digest != frozen["press_predicates_sha256"]:
        raise SystemExit("press_predicates.py is not the file frozen after calibration")
    return json.loads((CAL / "values.json").read_text())


def matches(s: dict[str, float], true: set[str]) -> bool:
    """Every atom robust, and the robustly true ones exactly `true`."""
    r = c.robust(s)
    return not r["uncertain"] and set(r["true"]) == set(true)


def e12(env, seed, values):
    domain = pdm.domain(extra_actions=[pdm.scripted_press()])
    actions = {a.name: a for a in domain.actions}
    depth = values["D_ref_mm"] / 1000
    steps = []
    with c.watching(env) as log:
        obs = prim.reset(env, seed)
        start = c.scores(obs)
        start_ok = matches(start, set(GOAL_POSITIVE))
        obs = prim.forward(env, obs)
        after_forward = c.scores(obs)
        forward_ok = matches(after_forward, AFTER_FORWARD_TRUE)
        predicted = frozenset(c.robust(after_forward)["true"])
        sequence = (("grasp(peg,right)", prim.grasp), ("approach(socket,left)", prim.approach),
                    ("press(socket,left)", lambda e, o: prim.press(e, o, depth)[0]),
                    ("extract(peg,right)", prim.extract), ("withdraw(left)", prim.withdraw))
        for name, motion in sequence:
            predicted = domain.apply(predicted, actions[name])
            obs = motion(env, obs)
            s = c.scores(obs)
            steps.append({"action": name, "as_modelled": matches(s, set(predicted)),
                          "robust": c.robust(s), "shift_mm": c.shift_mm(obs)})
        final = c.scores(obs)
        restored = matches(final, set(GOAL_POSITIVE))
        clearance = {"max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
                     "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2)}
        obs = prim.forward(env, obs)
        again = c.scores(obs)
    return {"seed": seed, "start_ok": start_ok, "start": start, "forward_ok": forward_ok,
            "after_forward": after_forward, "steps": steps, "all_as_modelled": all(s["as_modelled"] for s in steps),
            "restored": restored, "final": final, **clearance,
            "forward_again_ok": matches(again, AFTER_FORWARD_TRUE), "forward_again": again,
            "max_tilt_deg": round(max(r["tilt"] for r in log), 2)}


def e3(env, seed, values):
    obs = prim.reset(env, seed)
    obs = prim.forward(env, obs)
    obs = prim.grasp(env, obs)
    with c.watching(env) as log:
        obs = prim.extract(env, obs)
    s = c.scores(obs)
    rise = max(r["shift"][2] for r in log)
    return {"seed": seed, "extraction_succeeded": c.succeeded(s, rise), "scores": s,
            "max_rise_mm": round(rise, 2), "final_shift_mm": c.shift_mm(obs)}


def lift_with_scores(env, obs):
    with c.watching(env, with_scores=True) as log:
        obs = prim.extract(env, obs)
    s = c.scores(obs)
    rise = max(r["shift"][2] for r in log)
    return obs, {"success": c.succeeded(s, rise), "scores": s,
                 "min_pressing_during": round(min(r["scores"]["pressing(socket,left)"] for r in log), 4),
                 "min_step_mean_during": round(min(r["step_mean"] for r in log), 2),
                 "max_rise_mm": round(rise, 2),
                 "max_tilt_deg": round(max(r["tilt"] for r in log), 2), "final_shift_mm": c.shift_mm(obs)}


def e4(env, seed, values):
    rows = []
    for depth in c.PRESS_DEPTHS:
        obs = c.handoff(env, seed)
        obs, touched = prim.press(env, obs, depth)
        at_handoff = c.scores(obs)["pressing(socket,left)"]
        obs, result = lift_with_scores(env, obs)
        rows.append({"seed": seed, "depth_mm": depth * 1000, "touched": touched, "pressing_at_handoff": at_handoff,
                     "sustained_n": round(c.sustained(obs, values["PRESS_WINDOW"]), 2), **result})
    return rows


def e5(env, seed, values):
    obs = c.handoff(env, seed)
    obs, _ = prim.press(env, obs, values["D_ref_mm"] / 1000)
    at_handoff = c.scores(obs)["pressing(socket,left)"]
    env.unwrapped.setpoint["left"] = prim.tcp(obs, "left")       # SocketPeg-v1's rule: re-anchor
    obs, result = lift_with_scores(env, obs)
    return {"seed": seed, "pressing_at_handoff": at_handoff, **result}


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


def hole_problem(env, seed):
    """The planner's hole spec for this scene: target and fences (as the hole environment will use)."""
    obs = prim.reset(env, seed)
    obs = prim.forward(env, obs)
    start = hp.symbolic_state(c.scores(obs))
    domain = pdm.domain()
    result = hp.plan(domain, start, list(GOAL_POSITIVE), list(GOAL_NEGATIVE))
    spec = hp.hole_spec(domain, start, result, list(GOAL_POSITIVE), list(GOAL_NEGATIVE))
    return result.actions, spec


def e7(env, seed, values):
    actions, spec = hole_problem(env, seed)
    target, fences = hp.spec_target(spec), hp.spec_fences(spec)
    rows = []
    for step_size in skill_io.STEPS:
        for episode in range(EXPLORATION_EPISODES):
            rng = np.random.default_rng([seed, episode, int(step_size * 1000)])
            obs = c.handoff(env, seed)
            s = c.scores(obs)
            handoff_ok = not robustly_unmet(fences, s) and target.complement().robustly_holds(s[target.atom])
            rewards, contact, max_score, first_robust, fence_broken = [], False, 0.0, None, False
            for t in range(EXPLORATION_STEPS):
                if target.robustly_holds(s[target.atom]):        # the executive's stop
                    first_robust = t
                    break
                obs = skill_io.act(env, obs, rng.uniform(-1.0, 1.0, 3), step_size)
                s = c.scores(obs)
                rewards.append(hole_reward(target, fences, s))
                contact |= prim.press_history(obs)[-1] > 0.5
                max_score = max(max_score, s[target.atom])
                fence_broken |= any(f.complement().robustly_holds(s[f.atom]) for f in fences)
            else:
                if target.robustly_holds(s[target.atom]):
                    first_robust = EXPLORATION_STEPS
            row = {"seed": seed, "step_size": step_size, "episode": episode, "handoff_ok": handoff_ok,
                   "contact": bool(contact), "max_pressing": round(max_score, 4), "first_robust_step": first_robust,
                   "fence_broken": fence_broken, "max_reward": round(max(rewards), 4) if rewards else None,
                   "steps_reward_above_minus_0.9": int(sum(r > -0.9 for r in rewards))}
            if first_robust is not None:
                row["sustained_at_stop_n"] = round(c.sustained(obs, values["PRESS_WINDOW"]), 2)
                obs, result = lift_with_scores(env, obs)
                row["extraction"] = result
            rows.append(row)
    return {"seed": seed, "plan": actions, "target": str(target), "fences": sorted(map(str, fences)), "episodes": rows}


PARTS = {"E12": (e12, c.EVALUATION), "E3": (e3, c.EVALUATION), "E4": (e4, c.EVALUATION),
         "E5": (e5, c.EVALUATION), "E6": (e6, c.EVALUATION), "E7": (e7, c.EXPLORATION)}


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
    for path in sorted(DIR.glob(f"{part}*.json")):
        rows.extend(json.loads(path.read_text()))
    return rows


def summarize() -> None:
    values = frozen_values()
    out = {}
    e12_rows = load("E12")
    out["E1"] = {"start_ok": sum(r["start_ok"] for r in e12_rows), "forward_ok": sum(r["forward_ok"] for r in e12_rows),
                 "scenes": len(e12_rows)}
    out["E1"]["pass"] = out["E1"]["start_ok"] >= 49 and out["E1"]["forward_ok"] >= 49
    out["E2"] = {"as_modelled": sum(r["all_as_modelled"] for r in e12_rows), "restored": sum(r["restored"] for r in e12_rows),
                 "clear": sum(r["max_left_on_peg_n"] < 1.0 and r["max_left_on_right_n"] < 1.0 for r in e12_rows),
                 "forward_again": sum(r["forward_again_ok"] for r in e12_rows), "scenes": len(e12_rows),
                 "max_final_shift_mm": max(max(abs(v) for v in r["steps"][-1]["shift_mm"][:2]) for r in e12_rows)}
    out["E2"]["pass"] = (out["E2"]["as_modelled"] >= 49 and out["E2"]["restored"] >= 49 and out["E2"]["clear"] == 50
                         and out["E2"]["forward_again"] >= 49)
    e3_rows = load("E3")
    failed = sum(not r["extraction_succeeded"] for r in e3_rows)
    out["E3"] = {"extraction_failed": failed, "scenes": len(e3_rows), "pass": failed >= 49,
                 "rise_mm": [min(r["max_rise_mm"] for r in e3_rows), max(r["max_rise_mm"] for r in e3_rows)]}
    e4_rows = load("E4")
    robust_true = [r for r in e4_rows if r["pressing_at_handoff"] >= ROBUST_TRUE]
    held = [r for r in robust_true if r["success"] and r["min_pressing_during"] >= ROBUST_TRUE]
    at_ref = [r for r in e4_rows if abs(r["depth_mm"] - values["D_ref_mm"]) < 1e-6]
    by_class = {}
    for name, test in (("robust_true", lambda v: v >= ROBUST_TRUE), ("uncertain", lambda v: 0.2 < v < ROBUST_TRUE),
                       ("robust_false", lambda v: v <= 0.2)):
        rows = [r for r in e4_rows if test(r["pressing_at_handoff"])]
        by_class[name] = {"handoffs": len(rows), "succeeded": sum(r["success"] for r in rows)}
    successes = [r for r in robust_true if r["success"]]
    out["E4"] = {"by_class": by_class,
                 "robust_true_success_rate": by_class["robust_true"]["succeeded"] / max(1, len(robust_true)),
                 "held_during_lift_rate": len(held) / max(1, len(successes)),
                 "robust_true_at_D_ref": sum(r["pressing_at_handoff"] >= ROBUST_TRUE for r in at_ref)}
    out["E4"]["pass"] = (out["E4"]["robust_true_success_rate"] >= 0.98 and out["E4"]["held_during_lift_rate"] >= 0.98
                         and out["E4"]["robust_true_at_D_ref"] >= 45)
    e5_rows = load("E5")
    out["E5"] = {"succeeded": sum(r["success"] for r in e5_rows), "scenes": len(e5_rows)}
    e6_rows = load("E6")
    out["E6"] = {"episodes": len(e6_rows), "premature": sum(r["premature"] for r in e6_rows),
                 "max_score_by_pattern": {p: max(r["max_pressing_score"] for r in e6_rows if r["pattern"] == p)
                                          for p in c.SPIKE_PATTERNS}}
    out["E6"]["pass"] = out["E6"]["premature"] == 0
    e7_rows = [e for r in load("E7") for e in r["episodes"]]
    by_step = {}
    for step_size in skill_io.STEPS:
        rows = [e for e in e7_rows if e["step_size"] == step_size]
        reached = [e for e in rows if e["first_robust_step"] is not None]
        by_step[str(step_size)] = {
            "episodes": len(rows), "handoff_ok": sum(e["handoff_ok"] for e in rows),
            "contact_rate": sum(e["contact"] for e in rows) / len(rows),
            "robust_rate": len(reached) / len(rows),
            "first_robust_steps": sorted(e["first_robust_step"] for e in reached),
            "fence_broken_rate": sum(e["fence_broken"] for e in rows) / len(rows),
            "extractions": len(reached), "extractions_succeeded": sum(e["extraction"]["success"] for e in reached),
            "discoverable": len(reached) / len(rows) >= 0.10 and sum(e["contact"] for e in rows) / len(rows) >= 0.50}
    all_reached = [e for e in e7_rows if e["first_robust_step"] is not None]
    no_premature = sum(e["extraction"]["success"] for e in all_reached) / max(1, len(all_reached))
    out["E7"] = {"by_step_size": by_step, "extraction_success_rate": no_premature,
                 "pass": any(v["discoverable"] for v in by_step.values()) and no_premature >= 0.98}
    print(json.dumps(out, indent=1))
    c.write_json(DIR / "summary.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument("--seeds", help="a range such as 6100-6124 (a subset of the part's scenes)")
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
