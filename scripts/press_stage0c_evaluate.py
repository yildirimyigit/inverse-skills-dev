"""SocketPress Stage 0c, evaluation: artifacts/press_stage0c_20261216/PROTOCOL.md.

The one change from Stage 0b is the 5 mm hover of approach(socket,left) (press_primitives.HOVER).
Stage 0b's helpers (press_stage0b_common) are reused unchanged.

  E12  start, forward, the library with the scripted 8 mm press against the model after every step
       (Boolean agreement and robust state kept apart), restoration and stabilization apart, the
       left arm's clearance, the forward again
  S    the support comparison: no support, the 5 mm hover, resting on the plate, the 8 mm press
  E7   random exploration from the handoff in the frozen interface, with the contract checked
  E8   the press executive with the scripted stand-in in the hole, then the forward again

  --freeze      record the sha256 of every module and script the evaluation runs with (frozen.json);
                refuses unless the predicates and the interface are Stage 0b's frozen files
  --pilot       run a part on debugging scene 6000 into pilot/ (not a result)
  --part P      run part P on its scenes (or --seeds a-b of them); refuses unless frozen.json matches
  --summarize   compute the gates

Each part writes evaluation/<part>[_<a>-<b>].json (never overwritten).
Run:  PYTHONNOUSERSITE=1 python scripts/press_stage0c_evaluate.py --part S --seeds 6500-6524
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import press_stage0b_common as c
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_skill_io as skill_io
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE, TRUE_AT

OUT = Path("artifacts/press_stage0c_20261216")
DIR = OUT / "evaluation"
PILOT = (6000,)
EVALUATION = tuple(range(6500, 6550))
EXPLORATION = tuple(range(6600, 6650))
STAGE0B_FROZEN = c.OUT / "calibration" / "frozen.json"
CHECKED_AGAINST_STAGE0B = ("src/inverse_skills/envs/press_predicates.py", "src/inverse_skills/envs/press_skill_io.py")
RUNS_WITH = CHECKED_AGAINST_STAGE0B + (
    "src/inverse_skills/envs/press_env.py", "src/inverse_skills/envs/press_primitives.py",
    "src/inverse_skills/envs/press_domain.py", "src/inverse_skills/envs/press_executive.py",
    "scripts/press_stage0_common.py", "scripts/press_stage0b_common.py", "scripts/press_stage0c_evaluate.py")
EXCEPTION = ("extract(peg,right)", pdm.PRESSING)     # robust value only reported (PROTOCOL §0)
SUPPORTS = (("S0_no_support", False, None), ("S1_hover", True, None), ("S2_rest", True, 0.0), ("S3_press", True, "D_ref"))


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def d_ref() -> float:
    return json.loads((c.OUT / "calibration" / "values.json").read_text())["D_ref_mm"] / 1000


def freeze() -> None:
    stage0b = json.loads(STAGE0B_FROZEN.read_text())["sha256"]
    for name in CHECKED_AGAINST_STAGE0B:
        if sha256(name) != stage0b[name]:
            raise SystemExit(f"{name} is not Stage 0b's frozen file")
    if prim.HOVER != 0.005:
        raise SystemExit("press_primitives.HOVER is not the protocol's 5 mm")
    c.write_json(OUT / "frozen.json", {"frozen_on": "2026-12-16", "hover_m": prim.HOVER, "D_ref_m": d_ref(),
                                       "lead_m": skill_io.LEAD, "step_m": list(skill_io.STEP),
                                       "sha256": {name: sha256(name) for name in RUNS_WITH}})


def check_frozen() -> None:
    frozen = json.loads((OUT / "frozen.json").read_text())["sha256"]
    changed = [name for name in RUNS_WITH if sha256(name) != frozen[name]]
    if changed:
        raise SystemExit("changed since frozen.json: " + ", ".join(changed))


def gap_mm(obs) -> float:
    """How far the left TCP is above the press point (0 = the closed fingertips touch the plate)."""
    return round(float((prim.tcp(obs, "left") - prim.press_point(obs))[2]) * 1000, 2)


# -- parts ---------------------------------------------------------------------------------------------

def e12(env, seed):
    domain = pdm.domain(extra_actions=[pdm.scripted_press()])
    actions = {a.name: a for a in domain.actions}
    steps, lift, forces, gap = [], None, None, None
    with c.watching(env) as log:
        obs = prim.reset(env, seed)
        start = c.scores(obs)
        obs = prim.forward(env, obs)
        after_forward = c.scores(obs)
        predicted = frozenset(c.robust(after_forward)["true"])
        sequence = (("grasp(peg,right)", prim.grasp), ("approach(socket,left)", prim.approach),
                    ("press(socket,left)", lambda e, o: prim.press(e, o, d_ref())[0]),
                    ("extract(peg,right)", None), ("withdraw(left)", prim.withdraw))
        for name, motion in sequence:
            predicted = domain.apply(predicted, actions[name])
            if motion is None:
                obs, lift = c.extraction(env, obs)
            else:
                obs = motion(env, obs)
            if name == "approach(socket,left)":
                gap = gap_mm(obs)
            if name == "press(socket,left)":
                forces = c.handoff_forces(obs)
            steps.append({"action": name, "predicted": sorted(predicted), "scores": c.scores(obs),
                          "shift_mm": c.shift_mm(obs)})
        final = c.scores(obs)
        clearance = {"max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
                     "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2)}
        obs = prim.forward(env, obs)
        again = c.scores(obs)
    return {"seed": seed, "start": start, "after_forward": after_forward, "hover_gap_mm": gap,
            "press_forces": forces, "steps": steps, "lift": lift, "final": final, **clearance,
            "forward_again": again}


def support(env, seed):
    rows = []
    for name, approach, depth in SUPPORTS:
        obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
        touched = None
        if approach:
            obs = prim.approach(env, obs)
        if depth is not None:
            obs, touched = prim.press(env, obs, d_ref() if depth == "D_ref" else depth)
        at_handoff = {"gap_mm": gap_mm(obs), "pressing": round(c.scores(obs)[pdm.PRESSING], 4),
                      "force": c.handoff_forces(obs), "touched": touched}
        with c.watching(env, with_scores=True) as log:
            obs = prim.extract(env, obs)
        lift = c.lift_summary(log, c.scores(obs))
        rows.append({"seed": seed, "condition": name, "at_handoff": at_handoff,
                     "max_press_force_during_lift_n": round(max(r["step_mean"] for r in log), 2),
                     "final_shift_mm": c.shift_mm(obs), **{k: v for k, v in lift.items() if k != "scores"},
                     "scores": lift["scores"]})
    return rows


def e7(env, seed):
    _, _, result, spec = c.planned(env, seed)
    return {"seed": seed, "plan": list(result.actions), "step": list(skill_io.STEP), "lead_m": skill_io.LEAD,
            "hover_m": prim.HOVER, "episodes": c.explore(env, seed, skill_io.STEP, spec)}


def e8(env, seed):
    return {**c.executive_run(env, seed), "hover_m": prim.HOVER, "lead_m": skill_io.LEAD}


PARTS = {"E12": (e12, EVALUATION), "S": (support, EVALUATION), "E7": (e7, EXPLORATION), "E8": (e8, EVALUATION)}


def run(part: str, seeds, pilot: bool) -> None:
    function, all_seeds = PARTS[part]
    if pilot:
        seeds, folder = PILOT, OUT / "pilot"
    else:
        check_frozen()
        seeds, folder = seeds or all_seeds, DIR
        if not set(seeds) <= set(all_seeds):
            raise SystemExit(f"{part} runs on its own scenes only")
    tag = "" if tuple(seeds) == all_seeds else f"_{seeds[0]}-{seeds[-1]}"
    path = folder / f"{part}{tag}.json"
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


# -- the gates -------------------------------------------------------------------------------------------

def load(part: str) -> list:
    rows = []
    for path in sorted(DIR.glob(f"{part}.json")) + sorted(DIR.glob(f"{part}_*.json")):
        rows.extend(json.loads(path.read_text()))
    return rows


def matches(s: dict[str, float], true) -> bool:
    r = c.robust(s)
    return not r["uncertain"] and set(r["true"]) == set(true)


def boolean_differences(step: dict) -> list[str]:
    return sorted(a for a, v in step["scores"].items() if (v >= TRUE_AT) != (a in step["predicted"]))


def robust_differences(step: dict) -> dict[str, str]:
    """Atoms whose robust value is not the prediction (uncertain included), except the stated exception."""
    out = {}
    for atom, v in step["scores"].items():
        if (step["action"], atom) == EXCEPTION:
            continue
        measured = c.robust_value(v)
        if measured != ("true" if atom in step["predicted"] else "false"):
            out[atom] = measured
    return out


def count(keys) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in keys:
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def span(values) -> list[float]:
    values = list(values)
    return [round(min(values), 2), round(max(values), 2)] if values else []


def summarize() -> None:
    out = {}
    rows = load("E12")
    n = len(rows)
    start_ok = sum(matches(r["start"], c.GOAL_POSITIVE) for r in rows)
    forward_ok = sum(matches(r["after_forward"], c.AFTER_FORWARD_TRUE) for r in rows)
    out["E1"] = {"scenes": n, "start_ok": start_ok, "forward_ok": forward_ok, "pass": start_ok >= 49 and forward_ok >= 49}
    boolean_ok = sum(not any(boolean_differences(s) for s in r["steps"]) for r in rows)
    robust_ok = sum(not any(robust_differences(s) for s in r["steps"]) for r in rows)
    after_extract = [next(s for s in r["steps"] if s["action"] == EXCEPTION[0])["scores"][pdm.PRESSING] for r in rows]
    e2 = {"scenes": n,
          "i_a_boolean_agreement": boolean_ok,
          "i_a_boolean_differences": count(f"after {s['action']}: {a}" for r in rows for s in r["steps"]
                                           for a in boolean_differences(s)),
          "i_b_robust_as_modelled": robust_ok,
          "i_b_robust_differences": count(f"after {s['action']}: {a} measured {m}" for r in rows for s in r["steps"]
                                          for a, m in robust_differences(s).items()),
          "uncertain_by_step": count(f"after {s['action']}: {a}" for r in rows for s in r["steps"]
                                     for a in c.robust(s["scores"])["uncertain"]),
          "exception_pressing_after_extract": {"robust": count(c.robust_value(v) for v in after_extract),
                                               "boolean_true": sum(v >= TRUE_AT for v in after_extract),
                                               "score_range": span(after_extract)},
          "ii_restored": sum(matches(r["final"], c.GOAL_POSITIVE) for r in rows),
          "iii_clear": sum(r["max_left_on_peg_n"] < 1.0 and r["max_left_on_right_n"] < 1.0 for r in rows),
          "iv_forward_again": sum(matches(r["forward_again"], c.AFTER_FORWARD_TRUE) for r in rows),
          "v_stabilized": sum(r["lift"]["stabilized"] for r in rows),
          "max_rise_mm": max(r["lift"]["max_rise_mm"] for r in rows),
          "hover_gap_mm": span(r["hover_gap_mm"] for r in rows),
          "press_force_n": span(r["press_forces"]["sustained"]["3"] for r in rows),
          "max_final_sideways_shift_mm": max(max(abs(v) for v in r["steps"][-1]["shift_mm"][:2]) for r in rows)}
    e2["pass"] = (e2["i_a_boolean_agreement"] >= 49 and e2["i_b_robust_as_modelled"] >= 49 and e2["ii_restored"] >= 49
                  and e2["iii_clear"] == 50 and e2["iv_forward_again"] >= 49 and e2["v_stabilized"] >= 49)
    out["E2"] = e2

    rows = load("S")
    s_out = {}
    for name, _, _ in SUPPORTS:
        group = [r for r in rows if r["condition"] == name]
        s_out[name] = {"scenes": len(group), "restored": sum(r["restored"] for r in group),
                       "stabilized": sum(r["stabilized"] for r in group),
                       "rise_mm": span(r["max_rise_mm"] for r in group), "tilt_deg": span(r["max_tilt_deg"] for r in group),
                       "gap_at_handoff_mm": span(r["at_handoff"]["gap_mm"] for r in group),
                       "pressing_at_handoff": count(c.robust_value(r["at_handoff"]["pressing"]) for r in group),
                       "force_at_handoff_n": span(r["at_handoff"]["force"]["sustained"]["3"] for r in group),
                       "max_press_force_during_lift_n": span(r["max_press_force_during_lift_n"] for r in group)}
    s_out["pass"] = (all(s_out[k]["scenes"] - s_out[k]["stabilized"] >= 49 for k in ("S0_no_support", "S1_hover", "S2_rest"))
                     and s_out["S3_press"]["stabilized"] >= 49 and s_out["S3_press"]["restored"] >= 49)
    out["S"] = s_out

    episodes = [e for r in load("E7") for e in r["episodes"]]
    stops = [e for e in episodes if e["stop_step"] is not None]
    valid = [e for e in stops if e["contract_valid"]]
    e7 = {"episodes": len(episodes), "handoff_ok": sum(e["handoff_ok"] for e in episodes),
          "contact_rate": len([e for e in episodes if e["contact"]]) / max(1, len(episodes)),
          "target_rate": len(stops) / max(1, len(episodes)), "i_contract_rate": len(valid) / max(1, len(episodes)),
          "stops_with_a_fence_not_held": count(f for e in stops for f in e["fences_not_held_at_stop"]),
          "stop_steps": sorted(e["stop_step"] for e in valid),
          "force_at_valid_stops_n": span(e["force_at_stop"]["sustained"]["3"] for e in valid),
          "ii_extractions": len(valid), "ii_restored": sum(e["extraction"]["restored"] for e in valid),
          "ii_stabilized": sum(e["extraction"]["stabilized"] for e in valid),
          "rise_after_valid_stops_mm": span(e["extraction"]["max_rise_mm"] for e in valid),
          "episodes_with_a_fence_robustly_broken_at_some_step": sum(e["steps_with_a_fence_robustly_broken"] > 0 for e in episodes),
          "episodes_with_reward_above_minus_0.9": sum(e["steps_reward_above_minus_0.9"] > 0 for e in episodes)}
    e7["pass"] = (e7["i_contract_rate"] >= 0.10 and e7["contact_rate"] >= 0.50 and len(valid) > 0
                  and e7["ii_restored"] >= 0.98 * len(valid) and e7["ii_stabilized"] >= 0.98 * len(valid))
    out["E7"] = e7

    rows = load("E8")
    steps = [(r, s) for r in rows for s in r["report"]["steps"]]
    e8 = {"scenes": len(rows), "i_completed_with_goal": sum(r["report"]["ok"] for r in rows),
          "ii_stabilized": sum(bool(r["lifts"]) and all(l["stabilized"] for l in r["lifts"]) for r in rows),
          "iii_no_divergence": sum(not any(s["divergence"] for s in r["report"]["steps"]) for r in rows),
          "divergences": count(f"after {s['action']}: {a}" for _, s in steps for a in s["divergence"]),
          "uncertain_by_step": count(f"after {s['action']}: {a}" for _, s in steps for a in s["uncertain"]),
          "pressing_after_extract": count(r["lifts"][-1]["pressing_after_robust"] for r in rows if r["lifts"]),
          "fences_broken": count(f"after {s['action']}: {a}" for _, s in steps for a in s["fences_broken"]),
          "failed_steps": sorted({f"{s['action']}: {s['detail']}" for _, s in steps if not s["ok"]}),
          "attempts_above_1": sum(s["attempts"] > 1 for _, s in steps),
          "forward_again_ok": sum(r.get("forward_again_ok", False) for r in rows),
          "clear": sum(r["max_left_on_peg_n"] < 1.0 and r["max_left_on_right_n"] < 1.0 for r in rows),
          "hole_steps": span(r["hole_steps"] for r in rows),
          "force_before_extract_n": span(r["before_extract"]["force"]["sustained"]["3"] for r in rows if r["before_extract"]),
          "max_rise_mm": max(l["max_rise_mm"] for r in rows for l in r["lifts"])}
    e8["pass"] = e8["i_completed_with_goal"] >= 49 and e8["ii_stabilized"] >= 49 and e8["iii_no_divergence"] >= 49
    out["E8"] = e8
    out["all_pass"] = all(out[k]["pass"] for k in ("E1", "E2", "S", "E7", "E8"))
    print(json.dumps(out, indent=1))
    path = DIR / "summary.json"
    if path.exists():
        raise SystemExit(f"{path} exists: results are never overwritten")
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument("--seeds", help="a range such as 6500-6524 (a subset of the part's scenes)")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.summarize:
        summarize()
    else:
        chosen = None
        if args.seeds:
            first, last = map(int, args.seeds.split("-"))
            chosen = tuple(range(first, last + 1))
        run(args.part, chosen, args.pilot)
