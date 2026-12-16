"""Shared pieces of SocketPress Stage 0b (artifacts/press_stage0b_20261216/PROTOCOL.md).

Stage 0's helpers (press_stage0_common) are reused unchanged. Stage 0b adds:
  * its scenes and its folder;
  * the two outcomes of an extraction, kept apart: restored (symbolic) and stabilized (the socket
    rose at most 1 mm during the lift);
  * the press force at the handoff, recorded before the lift (Stage 0's E4 recorded it after);
  * random exploration with the preservation contract checked where the executive would stop
    (K5, E7);
  * one run of the planner's plan by the press executive, with a scripted stand-in in the hole
    (K6, E8).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from press_stage0_common import (MAX_RISE_MM, PATTERN_STEPS, PRESS_DEPTHS, SETTLE_STEPS,  # noqa: F401
                                 SPIKE_PATTERNS, SPIKE_SPEEDS, handoff, left_contacts, make, offset_press,
                                 robust, scores, shift_mm, spike, sustained, tip_offset_mm, watching,
                                 write_json)
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_skill_io as skill_io
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE, robustly_unmet
from inverse_skills.operators.restoration import hole_reward

CALIBRATION = tuple(range(6000, 6030))
EVALUATION = tuple(range(6300, 6350))
EXPLORATION = tuple(range(6400, 6450))
OUT = Path("artifacts/press_stage0b_20261216")

GOAL_POSITIVE = (pdm.GRASPED, pdm.ABOVE, pdm.SOCKET_HOME)        # the forward precondition, as designed
GOAL_NEGATIVE = (pdm.PEG_IN, pdm.PRESSING, pdm.LEFT_NEAR)
AFTER_FORWARD_TRUE = {pdm.PEG_IN, pdm.SOCKET_HOME}
EXPLORATION_EPISODES = 4
EXPLORATION_STEPS = 40
STAND_IN = np.array([0.0, 0.0, -1.0])     # K6/E8's scripted stand-in for the learned press: straight down


def restored(s: dict[str, float]) -> bool:
    """The symbolic outcome: the peg robustly out, the socket robustly home, the peg robustly held."""
    return (s[pdm.PEG_IN] <= ROBUST_FALSE and s[pdm.SOCKET_HOME] >= ROBUST_TRUE
            and s[pdm.GRASPED] >= ROBUST_TRUE)


def stabilized(max_rise_mm: float) -> bool:
    """The physical outcome: the socket never rose more than MAX_RISE_MM during the lift."""
    return max_rise_mm <= MAX_RISE_MM


def robust_value(score: float) -> str:
    return "true" if score >= ROBUST_TRUE else "false" if score <= ROBUST_FALSE else "uncertain"


def handoff_forces(obs) -> dict:
    """The press force now, before anything else moves."""
    return {"step_means": [round(float(v), 2) for v in prim.press_history(obs)],
            "end": round(prim.press_end(obs), 2),
            "sustained": {str(w): round(sustained(obs, w), 2) for w in (1, 2, 3, 4)}}


def lift_summary(log: list[dict], s: dict[str, float]) -> dict:
    """Both outcomes of an extraction, and what `pressing` read during and after it."""
    rise = max(r["shift"][2] for r in log)
    return {"restored": restored(s), "stabilized": stabilized(rise), "success": restored(s) and stabilized(rise),
            "max_rise_mm": round(rise, 2), "max_tilt_deg": round(max(r["tilt"] for r in log), 2),
            "min_step_mean_during": round(min(r["step_mean"] for r in log), 2),
            "pressing_robust_throughout": all(r["scores"][pdm.PRESSING] >= ROBUST_TRUE for r in log),
            "min_pressing_during": round(min(r["scores"][pdm.PRESSING] for r in log), 4),
            "pressing_after": round(s[pdm.PRESSING], 4), "pressing_after_robust": robust_value(s[pdm.PRESSING]),
            "scores": s}


def extraction(env, obs) -> tuple[object, dict]:
    """extract(peg,right), watched; returns the observation after it and its summary."""
    with watching(env, with_scores=True) as log:
        obs = prim.extract(env, obs)
    s = scores(obs)
    return obs, {**lift_summary(log, s), "final_shift_mm": shift_mm(obs), "tip_offset_mm": tip_offset_mm(obs),
                 "force_after": handoff_forces(obs)}


def planned(env, seed: int):
    """Reset, the forward skill, then the planner's plan and hole spec from the measured state."""
    obs = prim.forward(env, prim.reset(env, seed))
    state = hp.symbolic_state(scores(obs))
    domain = pdm.domain()
    result = hp.plan(domain, state, list(GOAL_POSITIVE), list(GOAL_NEGATIVE))
    spec = hp.hole_spec(domain, state, result, list(GOAL_POSITIVE), list(GOAL_NEGATIVE))
    return obs, domain, result, spec


def explore(env, seed: int, step, spec: dict) -> list[dict]:
    """K5/E7: EXPLORATION_EPISODES episodes of uniform random actions from the handoff, in the interface
    with these step sizes (x, y, z). Each stops at the first step where the target robustly holds, as
    the executive's does; there the contract is checked (every fence robustly held) and the
    extraction is run."""
    target, fences = hp.spec_target(spec), hp.spec_fences(spec)
    step = tuple(float(v) for v in step)
    rows = []
    for episode in range(EXPLORATION_EPISODES):
        rng = np.random.default_rng([seed, episode, round(step[0] * 10000), round(step[2] * 10000)])
        obs = handoff(env, seed)
        s = scores(obs)
        handoff_ok = not robustly_unmet(fences, s) and target.complement().robustly_holds(s[target.atom])
        rewards, contact, max_score, stop, broken_steps = [], False, 0.0, None, 0
        for t in range(EXPLORATION_STEPS):
            if target.robustly_holds(s[target.atom]):           # the executive's stop
                stop = t
                break
            obs = skill_io.act(env, obs, rng.uniform(-1.0, 1.0, 3), step=step)
            s = scores(obs)
            rewards.append(hole_reward(target, fences, s))
            contact |= prim.press_history(obs)[-1] > 0.5
            max_score = max(max_score, s[target.atom])
            broken_steps += any(f.complement().robustly_holds(s[f.atom]) for f in fences)
        else:
            if target.robustly_holds(s[target.atom]):
                stop = EXPLORATION_STEPS
        row = {"seed": seed, "step": list(step), "episode": episode, "handoff_ok": handoff_ok,
               "contact": bool(contact), "max_target_score": round(max_score, 4), "stop_step": stop,
               "steps_with_a_fence_robustly_broken": broken_steps,
               "max_reward": round(max(rewards), 4) if rewards else None,
               "steps_reward_above_minus_0.9": int(sum(r > -0.9 for r in rewards))}
        if stop is not None:
            unheld = sorted(str(f) for f in robustly_unmet(fences, s))
            row.update({"contract_valid": not unheld, "fences_not_held_at_stop": unheld,
                        "force_at_stop": handoff_forces(obs),
                        "hand_offset_at_stop_mm": round(float(np.linalg.norm(
                            (prim.tcp(obs, "left") - prim.press_point(obs))[:2])) * 1000, 1)})
            obs, row["extraction"] = extraction(env, obs)
        rows.append(row)
    return rows


def executive_run(env, seed: int) -> dict:
    """K6/E8: the planner's plan run by the press executive, with STAND_IN in the hole; then the
    forward skill again. `extract` is watched for the rise and for what `pressing` reads."""
    obs, domain, result, spec = planned(env, seed)
    target = hp.spec_target(spec)
    hole_steps = []

    def stand_in(obs_):
        hole_steps.append(1)
        return STAND_IN

    captured = {}
    extract = pex.PRIMITIVES["extract(peg,right)"]

    def watched_extract(env_, obs_):
        captured["before"] = {"pressing": round(scores(obs_)[pdm.PRESSING], 4), "force": handoff_forces(obs_),
                              "hand_offset_mm": round(float(np.linalg.norm(
                                  (prim.tcp(obs_, "left") - prim.press_point(obs_))[:2])) * 1000, 1)}
        with watching(env_, with_scores=True) as log:
            obs_ = extract(env_, obs_)
        captured.setdefault("lifts", []).append(lift_summary(log, scores(obs_)))
        return obs_

    pex.PRIMITIVES["extract(peg,right)"] = watched_extract
    try:
        with watching(env) as log:
            obs, report = pex.execute_plan(env, obs, list(result.steps), goal=(list(GOAL_POSITIVE), list(GOAL_NEGATIVE)),
                                           domain=domain, learned={target: stand_in})
    finally:
        pex.PRIMITIVES["extract(peg,right)"] = extract
    row = {"seed": seed, "plan": list(result.actions), "report": report.to_dict(), "hole_steps": len(hole_steps),
           "before_extract": captured.get("before"), "lifts": captured.get("lifts", []),
           "max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
           "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2)}
    if report.ok:
        obs = prim.forward(env, obs)
        again = robust(scores(obs))
        row["forward_again_ok"] = not again["uncertain"] and set(again["true"]) == AFTER_FORWARD_TRUE
    return row
