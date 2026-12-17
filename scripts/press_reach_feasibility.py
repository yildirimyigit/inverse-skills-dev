"""SocketPress with a reaching handoff: scripted feasibility (artifacts/press_reach_20261217/PROTOCOL.md).

Parts, each on its own scenes:
  W   no passive support. Per scene: the extraction with the left hand at rest, and with the left hand at
      the waiting pose and nothing else done (grasp, approach, extract, withdraw). Every physics substep of
      the lift is watched for contact between any left-arm link and the socket or the peg.
  E   the scripted reference: start, forward, grasp, approach, the scripted slide and 8 mm press, extract,
      withdraw, each step against the model (Boolean agreement and robust state kept apart); restoration
      and stabilization apart; the left arm's clearance; the forward skill again.
  X   the planner's plan from the extracted goal, run by the frozen press executive with press_reach's
      bindings and a scripted stand-in in the learned interface; then the forward skill again.
  XP  uniform random exploration in the learned interface from the planner's handoff, with the spec's
      target and fences checked where the executive would stop.

  --freeze      record the sha256 of every file the evaluation runs with (frozen.json)
  --pilot       run a part on debugging scene 8000 into pilot/ (not a result)
  --part P      run part P on its scenes (or --seeds a-b of them); refuses unless frozen.json matches
  --summarize   compute the gates (summary.json)

Each part writes evaluation/<part>[_<a>-<b>].json (never overwritten).
Run:  PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_feasibility.py --part W --seeds 8100-8124
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from mani_skill.utils.geometry.trimesh_utils import get_component_mesh

import press_stage0b_common as c
import press_stage2_plan as s2
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_hole_env as phe
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE, TRUE_AT, join, robust_value, robustly_unmet
from inverse_skills.operators.restoration import hole_reward

OUT = Path("artifacts/press_reach_20261217")
DIR = OUT / "evaluation"
STAGE12 = OUT / "stage12"
PILOT = (8000,)
EVALUATION = tuple(range(8100, 8150))
EXPLORATION = tuple(range(8200, 8250))
EXPLORATION_EPISODES = 20
D_REF = 0.008                     # the reference press depth (SocketPress Stage 0b rule 8)
CLEARANCE_MIN = 0.010             # W1: every left-arm link at least this far outside the plate's footprint
RISE_MATCH_MM = 1.0               # W2: the lift's largest rise within this of the hand-at-rest lift's
RUNS_WITH = ("src/inverse_skills/envs/press_reach.py", "src/inverse_skills/envs/press_env.py",
             "src/inverse_skills/envs/press_predicates.py", "src/inverse_skills/envs/press_primitives.py",
             "src/inverse_skills/envs/press_domain.py", "src/inverse_skills/envs/press_executive.py",
             "src/inverse_skills/operators/hole_planner.py", "src/inverse_skills/operators/exact_hole_planner.py",
             "src/inverse_skills/operators/restoration.py", "src/inverse_skills/operators/literals.py",
             "scripts/press_stage0_common.py", "scripts/press_stage0b_common.py", "scripts/press_stage2_plan.py",
             "scripts/press_reach_feasibility.py", str(STAGE12 / "hole_spec.json"), str(STAGE12 / "stage1_operator.json"))
EXCEPTION = ("extract(peg,right)", pdm.PRESSING)     # its robust value is only reported (SocketPress Stage 0b §4)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze() -> None:
    c.write_json(OUT / "frozen.json", {"frozen_on": "2026-12-17", "wait_offset_m": list(pr.WAIT_OFFSET),
                                       "near_radius_m": pr.NEAR_RADIUS, "step_m": list(pr.STEP), "lead_xy_m": pr.LEAD_XY,
                                       "lead_z_m": pr.LEAD_Z, "hold": pr.HOLD, "horizon_decisions": pr.HORIZON,
                                       "d_ref_m": D_REF, "sha256": {name: sha256(name) for name in RUNS_WITH}})


def check_frozen() -> None:
    frozen = json.loads((OUT / "frozen.json").read_text())["sha256"]
    changed = [name for name in RUNS_WITH if sha256(name) != frozen[name]]
    if changed:
        raise SystemExit("changed since frozen.json: " + ", ".join(changed))


def goal() -> tuple[list[str], list[str]]:
    return s2.goal_from_operator(STAGE12 / "stage1_operator.json")


def goal_met(s: dict[str, float]) -> bool:
    return not robustly_unmet(join(*goal()), s)


def goal_unmet(s: dict[str, float]) -> list[str]:
    return sorted(str(l) for l in robustly_unmet(join(*goal()), s))


# -- measurements -----------------------------------------------------------------------------------------

def footprint_gap(env) -> tuple[float, str]:
    """The smallest horizontal gap (m) between any left-arm link's bounding box and the plate's, and that
    link. Boxes are axis-aligned, so the gap is never overstated; negative = over the plate."""
    u = env.unwrapped
    plate_lo, plate_hi = get_component_mesh(u.socket_body._objs[0], to_world_frame=True).bounds
    gaps = []
    for link in u.left_agent.robot.links:
        mesh = get_component_mesh(link._objs[0], to_world_frame=True)
        if mesh is None:
            continue
        lo, hi = mesh.bounds
        dx, dy = max(plate_lo[0] - hi[0], lo[0] - plate_hi[0]), max(plate_lo[1] - hi[1], lo[1] - plate_hi[1])
        gap = float(np.hypot(max(dx, 0.0), max(dy, 0.0))) if (dx > 0 or dy > 0) else float(max(dx, dy))
        gaps.append((gap, link.name))
    return min(gaps)


@contextlib.contextmanager
def substep_contacts(env):
    """While active, the contact impulse between any left-arm link and the socket (any of its links), and
    the peg, summed over every physics substep; and the largest single-substep force."""
    u = env.unwrapped
    left = {link._bodies[0].entity for link in u.left_agent.robot.links}
    socket = {link._bodies[0].entity for link in u.socket.links}
    peg = u.peg._bodies[0].entity
    record = {"socket_impulse": 0.0, "peg_impulse": 0.0, "max_socket_force_n": 0.0, "substeps": 0}
    original = u._after_simulation_step

    def hook():
        original()
        on_socket = on_peg = 0.0
        for contact in u.scene.px.get_contacts():
            a, b = contact.bodies[0].entity, contact.bodies[1].entity
            other = b if a in left else a if b in left else None
            if other is None or not contact.points:
                continue
            impulse = float(np.linalg.norm(sum(p.impulse for p in contact.points)))
            if other in socket:
                on_socket += impulse
            elif other is peg:
                on_peg += impulse
        record["socket_impulse"] += on_socket
        record["peg_impulse"] += on_peg
        record["max_socket_force_n"] = max(record["max_socket_force_n"], on_socket / u.scene.px.timestep)
        record["substeps"] += 1

    u._after_simulation_step = hook
    try:
        yield record
    finally:
        del u._after_simulation_step                       # back to the class's method


def lift(env, obs) -> tuple[object, dict]:
    """extract(peg,right), watched step by step and substep by substep."""
    with substep_contacts(env) as touch, c.watching(env, with_scores=True) as log:
        obs = prim.extract(env, obs)
    s = pr.scores(obs)
    summary = {k: v for k, v in c.lift_summary(log, s).items() if k not in ("scores", "restored", "success")}
    return obs, {**summary, "left_contact": touch, "scores_after": s}


# -- parts --------------------------------------------------------------------------------------------------

def w(env, seed):
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
    obs, at_rest = lift(env, obs)

    obs = pr.approach(env, prim.grasp(env, prim.forward(env, prim.reset(env, seed))))
    gap, nearest = footprint_gap(env)
    waiting = {"scores": pr.scores(obs), "footprint_gap_mm": round(gap * 1000, 2), "nearest_link": nearest,
               "tcp_minus_press_point_mm": [round(v * 1000, 2) for v in prim.tcp(obs, "left") - prim.press_point(obs)],
               "off_waiting_point_mm": round(float(np.linalg.norm(prim.tcp(obs, "left") - pr.wait_point(obs))) * 1000, 2)}
    obs, unsupported = lift(env, obs)
    obs = prim.withdraw(env, obs)
    final = pr.scores(obs)
    return {"seed": seed, "at_rest": at_rest, "waiting": waiting, "unsupported": unsupported, "final": final,
            "goal_met": goal_met(final), "goal_unmet": goal_unmet(final)}


def e(env, seed):
    domain = pdm.domain(extra_actions=[pdm.scripted_press()])
    actions = {a.name: a for a in domain.actions}
    steps, lifted, slide, press = [], None, None, None
    with c.watching(env) as log:
        obs = prim.reset(env, seed)
        start = pr.scores(obs)
        obs = prim.forward(env, obs)
        after_forward = pr.scores(obs)
        predicted = frozenset(c.robust(after_forward)["true"])
        for name in ("grasp(peg,right)", "approach(socket,left)", "press(socket,left)", "extract(peg,right)", "withdraw(left)"):
            predicted = domain.apply(predicted, actions[name])
            if name == "grasp(peg,right)":
                obs = prim.grasp(env, obs)
            elif name == "approach(socket,left)":
                obs = pr.approach(env, obs)
            elif name == "press(socket,left)":
                before = len(log)
                shift_before = c.shift_mm(obs)
                obs, touched = pr.scripted_press(env, obs, D_REF)
                slide = {"steps": len(log) - before, "touched": touched,
                         "shift_change_mm": [round(b - a, 2) for a, b in zip(shift_before, c.shift_mm(obs))]}
                press = c.handoff_forces(obs)
            elif name == "extract(peg,right)":
                obs, lifted = lift(env, obs)
            else:
                obs = prim.withdraw(env, obs)
            steps.append({"action": name, "predicted": sorted(predicted), "scores": pr.scores(obs),
                          "shift_mm": c.shift_mm(obs)})
        final = pr.scores(obs)
        clearance = {"max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
                     "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2)}
        obs = prim.forward(env, obs)
        again = pr.scores(obs)
    return {"seed": seed, "start": start, "after_forward": after_forward, "slide": slide, "press_forces": press,
            "steps": steps, "lift": lifted, "final": final, "goal_met": goal_met(final), **clearance,
            "forward_again": again}


def stand_in(obs) -> np.ndarray:
    """The scripted stand-in for the learned skill, in its interface: toward the press point at the hover
    height (one decision moves the set-point at most the remaining offset), then straight down once within
    5 mm of it. It reads the true positions."""
    offset = prim.tcp(obs, "left") - prim.press_point(obs)
    per_decision = np.asarray(pr.STEP) * pr.HOLD
    a = np.clip(-offset / per_decision, -1.0, 1.0)
    a[2] = -1.0 if np.linalg.norm(offset[:2]) < 0.005 else float(np.clip((prim.HOVER - offset[2]) / per_decision[2], -1.0, 1.0))
    return a


def planned(env, seed):
    obs = prim.forward(env, prim.reset(env, seed))
    state = hp.symbolic_state(pr.scores(obs))
    domain = pdm.domain()
    result = hp.plan(domain, state, *goal())
    return obs, domain, result, hp.hole_spec(domain, state, result, *goal())


def x(env, seed):
    obs, domain, result, spec = planned(env, seed)
    target = hp.spec_target(spec)
    decisions, lifts = [], []
    with pr.bound() as primitives:
        def watched_extract(env_, obs_):
            after, summary = lift(env_, obs_)
            lifts.append(summary)
            return after

        primitives["extract(peg,right)"] = watched_extract

        def policy(obs_):
            decisions.append(1)
            return stand_in(obs_)

        with c.watching(env) as log:
            obs, report = pex.execute_plan(env, obs, list(result.steps), goal=goal(), domain=domain,
                                           learned={target: policy})
    row = {"seed": seed, "plan": list(result.actions), "spec_equals_stage2": spec == phe.load_spec(STAGE12 / "hole_spec.json"),
           "report": report.to_dict(), "decisions": len(decisions), "lifts": lifts,
           "max_left_on_peg_n": round(max(r["left_on_peg"] for r in log), 2),
           "max_left_on_right_n": round(max(r["left_on_right"] for r in log), 2)}
    if report.ok:
        obs = prim.forward(env, obs)
        again = c.robust(pr.scores(obs))
        row["forward_again_ok"] = not again["uncertain"] and set(again["true"]) == c.AFTER_FORWARD_TRUE
    return row


def save(env):
    u = env.unwrapped
    return (copy.deepcopy(u.get_state_dict()), u.home.clone(), dict(u.grip_cmd), {a: p.copy() for a, p in u.setpoint.items()},
            list(u.press_history), u.press_end, list(u.press_substeps), u._press_impulse)


def restore(env, saved):
    """As press_hole_env's cached handoff: the simulator state, the controllers' targets, the set-points,
    the gripper commands, home and the press record."""
    u = env.unwrapped
    state, home, grip, setpoint, history, end, substeps, impulse = saved
    state = copy.deepcopy(state)
    u.set_state_dict(state)
    u.agent.set_controller_state(state["controller"])
    u.home, u.grip_cmd = home.clone(), dict(grip)
    u.setpoint = {a: p.copy() for a, p in setpoint.items()}
    u.press_history.clear()
    u.press_history.extend(history)
    u.press_end, u.press_substeps, u._press_impulse = end, list(substeps), impulse
    return u.get_obs()


def xp(env, seed):
    """EXPLORATION_EPISODES episodes of uniform random decisions from the planner's handoff (cached: the
    forward skill and the prefix run once). Each stops where the executive would (the target robustly
    holds); there the contract is checked and the extraction run."""
    obs, domain, result, spec = planned(env, seed)
    target, fences = hp.spec_target(spec), hp.spec_fences(spec)
    prefix = [hp.Action.from_dict(a) for a in spec["prefix"]]
    obs, report = pr.execute_plan(env, obs, prefix, domain=domain)
    s = pr.scores(obs)
    handoff_ok = all(st.ok for st in report.steps) and not robustly_unmet(fences, s) \
        and target.complement().robustly_holds(s[target.atom])
    saved = save(env)
    rows = []
    for episode in range(EXPLORATION_EPISODES):
        rng = np.random.default_rng([seed, episode])
        obs = restore(env, saved)
        s = pr.scores(obs)
        row = {"seed": seed, "episode": episode, "handoff_ok": handoff_ok, "stop": None, "reached_zone": False,
               "contact": False, "contact_in_zone": False, "max_target_score": 0.0, "fence_broken_decisions": {},
               "fence_penalty_decisions": 0, "max_shift_mm": 0.0, "max_left_on_peg_n": 0.0, "max_left_on_right_n": 0.0,
               "min_distance_mm": 1e9}
        with c.watching(env) as log:
            for t in range(pr.HORIZON):
                if target.robustly_holds(s[target.atom]):
                    row["stop"] = t
                    break
                start = len(log)
                obs = pr.act(env, obs, rng.uniform(-1.0, 1.0, 3))
                s = pr.scores(obs)
                horizontal = float(np.linalg.norm((prim.tcp(obs, "left") - prim.press_point(obs))[:2]))
                force = max(r["step_mean"] for r in log[start:])
                row["min_distance_mm"] = min(row["min_distance_mm"], round(horizontal * 1000, 1))
                row["reached_zone"] |= horizontal <= 0.02
                row["contact"] |= force > 0.5
                row["contact_in_zone"] |= force > 0.5 and horizontal <= 0.02
                row["max_target_score"] = max(row["max_target_score"], round(s[target.atom], 4))
                for f in fences:
                    if f.complement().robustly_holds(s[f.atom]):
                        row["fence_broken_decisions"][str(f)] = row["fence_broken_decisions"].get(str(f), 0) + 1
                row["fence_penalty_decisions"] += hole_reward(target, fences, s) != hole_reward(target, frozenset(), s)
                row["max_shift_mm"] = max(row["max_shift_mm"], max(abs(v) for v in c.shift_mm(obs)))
            else:
                if target.robustly_holds(s[target.atom]):
                    row["stop"] = pr.HORIZON
            row["max_left_on_peg_n"] = round(max(r["left_on_peg"] for r in log), 2) if log else 0.0
            row["max_left_on_right_n"] = round(max(r["left_on_right"] for r in log), 2) if log else 0.0
        if row["stop"] is not None:
            unheld = sorted(str(f) for f in robustly_unmet(fences, s))
            row.update({"contract_valid": not unheld, "fences_not_held_at_stop": unheld,
                        "force_at_stop": c.handoff_forces(obs)})
            obs, summary = lift(env, obs)
            row["extraction"] = {"restored": c.restored(summary["scores_after"]), "stabilized": summary["stabilized"],
                                 "max_rise_mm": summary["max_rise_mm"]}
        rows.append(row)
    return rows


PARTS = {"W": (w, EVALUATION), "E": (e, EVALUATION), "X": (x, EVALUATION), "XP": (xp, EXPLORATION)}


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
    env = phe.make_scene()
    rows = []
    for seed in seeds:
        result = function(env, seed)
        rows.extend(result if isinstance(result, list) else [result])
        print(f"{part} seed {seed} done", flush=True)
    env.close()
    c.write_json(path, json.loads(json.dumps(rows, default=float)))


# -- the gates ------------------------------------------------------------------------------------------------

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
    out = {}
    for atom, v in step["scores"].items():
        if (step["action"], atom) == EXCEPTION:
            continue
        measured = robust_value(v)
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
    rows = load("W")
    n = len(rows)
    w1 = sum(r["waiting"]["scores"][pdm.LEFT_NEAR] >= ROBUST_TRUE and r["waiting"]["scores"][pdm.PRESSING] <= ROBUST_FALSE
             and r["waiting"]["footprint_gap_mm"] >= CLEARANCE_MIN * 1000 and r["waiting"]["off_waiting_point_mm"] <= 4.0
             for r in rows)
    untouched = sum(r["unsupported"]["left_contact"]["socket_impulse"] == 0.0 and r["unsupported"]["left_contact"]["peg_impulse"] == 0.0
                    for r in rows)
    same_lift = sum(abs(r["unsupported"]["max_rise_mm"] - r["at_rest"]["max_rise_mm"]) <= RISE_MATCH_MM for r in rows)
    not_restored = sum(not r["goal_met"] and not r["unsupported"]["stabilized"] for r in rows)
    out["W"] = {"scenes": n, "W1_waiting_pose_valid": w1, "W2a_no_left_contact_in_any_substep": untouched,
                "W2b_same_lift_as_hand_at_rest": same_lift, "W3_not_restored_and_not_stabilized": not_restored,
                "footprint_gap_mm": span(r["waiting"]["footprint_gap_mm"] for r in rows),
                "nearest_links": count(r["waiting"]["nearest_link"] for r in rows),
                "tcp_near_at_waiting": span(r["waiting"]["scores"][pdm.LEFT_NEAR] for r in rows),
                "rise_at_rest_mm": span(r["at_rest"]["max_rise_mm"] for r in rows),
                "rise_from_waiting_mm": span(r["unsupported"]["max_rise_mm"] for r in rows),
                "rise_difference_mm": span(abs(r["unsupported"]["max_rise_mm"] - r["at_rest"]["max_rise_mm"]) for r in rows),
                "goal_unmet_after_withdraw": count(l for r in rows for l in r["goal_unmet"]),
                "substeps_watched": span(r["unsupported"]["left_contact"]["substeps"] for r in rows)}
    out["W"]["pass"] = w1 == n == 50 and untouched == n and same_lift == n and not_restored == n

    rows = load("E")
    n = len(rows)
    after_extract = [next(s for s in r["steps"] if s["action"] == EXCEPTION[0])["scores"][pdm.PRESSING] for r in rows]
    e = {"scenes": n,
         "E1_start_and_forward_as_modelled": sum(matches(r["start"], c.GOAL_POSITIVE) and matches(r["after_forward"], c.AFTER_FORWARD_TRUE)
                                                  for r in rows),
         "E2a_boolean_agreement": sum(not any(boolean_differences(s) for s in r["steps"]) for r in rows),
         "boolean_differences": count(f"after {s['action']}: {a}" for r in rows for s in r["steps"] for a in boolean_differences(s)),
         "E2b_robust_as_modelled": sum(not any(robust_differences(s) for s in r["steps"]) for r in rows),
         "robust_differences": count(f"after {s['action']}: {a} measured {m}" for r in rows for s in r["steps"]
                                     for a, m in robust_differences(s).items()),
         "exception_pressing_after_extract": {"robust": count(robust_value(v) for v in after_extract),
                                              "boolean_true": sum(v >= TRUE_AT for v in after_extract)},
         "E3_restored": sum(r["goal_met"] for r in rows),
         "E4_stabilized": sum(r["lift"]["stabilized"] for r in rows),
         "E5_clear": sum(r["max_left_on_peg_n"] < 1.0 and r["max_left_on_right_n"] < 1.0 for r in rows),
         "E6_forward_again": sum(matches(r["forward_again"], c.AFTER_FORWARD_TRUE) for r in rows),
         "max_rise_mm": max(r["lift"]["max_rise_mm"] for r in rows),
         "press_force_n": span(r["press_forces"]["sustained"]["3"] for r in rows),
         "slide_steps": span(r["slide"]["steps"] for r in rows),
         "slide_shift_change_mm": span(max(abs(v) for v in r["slide"]["shift_change_mm"]) for r in rows),
         "pressing_robust_throughout_lift": sum(r["lift"]["pressing_robust_throughout"] for r in rows)}
    e["pass"] = (e["E1_start_and_forward_as_modelled"] >= 49 and e["E2a_boolean_agreement"] >= 49
                 and e["E2b_robust_as_modelled"] >= 49 and e["E3_restored"] >= 49 and e["E4_stabilized"] >= 49
                 and e["E5_clear"] == n == 50 and e["E6_forward_again"] >= 49)
    out["E"] = e

    rows = load("X")
    steps = [(r, s) for r in rows for s in r["report"]["steps"]]
    xo = {"scenes": len(rows), "plans": count(" -> ".join(r["plan"]) for r in rows),
          "spec_equals_stage2": sum(r["spec_equals_stage2"] for r in rows),
          "X1_completed_with_goal": sum(r["report"]["ok"] for r in rows),
          "X2_stabilized": sum(bool(r["lifts"]) and all(l["stabilized"] for l in r["lifts"]) for r in rows),
          "X3_no_divergence": sum(not any(s["divergence"] for s in r["report"]["steps"]) for r in rows),
          "divergences": count(f"after {s['action']}: {a}" for _, s in steps for a in s["divergence"]),
          "uncertain_by_step": count(f"after {s['action']}: {a}" for _, s in steps for a in s["uncertain"]),
          "fences_broken": count(f"after {s['action']}: {a}" for _, s in steps for a in s["fences_broken"]),
          "failed_steps": sorted({f"{s['action']}: {s['detail']}" for _, s in steps if not s["ok"]}),
          "attempts_above_1": sum(s["attempts"] > 1 for _, s in steps),
          "X4_forward_again": sum(r.get("forward_again_ok", False) for r in rows),
          "X5_clear": sum(r["max_left_on_peg_n"] < 1.0 and r["max_left_on_right_n"] < 1.0 for r in rows),
          "stand_in_decisions": span(r["decisions"] for r in rows),
          "max_rise_mm": max((l["max_rise_mm"] for r in rows for l in r["lifts"]), default=None)}
    xo["pass"] = (xo["X1_completed_with_goal"] >= 49 and xo["X2_stabilized"] >= 49 and xo["X3_no_divergence"] >= 49
                  and xo["X4_forward_again"] >= 49 and xo["X5_clear"] == xo["scenes"] == 50)
    out["X"] = xo

    episodes = load("XP")
    n = len(episodes)
    stops = [r for r in episodes if r["stop"] is not None]
    valid = [r for r in stops if r["contract_valid"]]
    xpo = {"episodes": n, "handoff_ok": sum(r["handoff_ok"] for r in episodes),
           "reached_zone": sum(r["reached_zone"] for r in episodes), "contact": sum(r["contact"] for r in episodes),
           "contact_in_zone": sum(r["contact_in_zone"] for r in episodes), "target_reached": len(stops),
           "XP1_contract_valid": len(valid), "contract_valid_rate": round(len(valid) / max(1, n), 4),
           "stops_with_a_fence_not_held": count(f for r in stops for f in r["fences_not_held_at_stop"]),
           "stop_decisions": sorted(r["stop"] for r in valid),
           "extractions_after_valid_stops": {"restored": sum(r["extraction"]["restored"] for r in valid),
                                             "stabilized": sum(r["extraction"]["stabilized"] for r in valid)},
           "episodes_with_a_fence_robustly_broken": count(f for r in episodes for f in r["fence_broken_decisions"]),
           "episodes_where_the_rewards_differ": sum(r["fence_penalty_decisions"] > 0 for r in episodes),
           "decisions_where_the_rewards_differ": sum(r["fence_penalty_decisions"] for r in episodes),
           "left_arm_touched_the_right_arm_over_1n": sum(r["max_left_on_right_n"] > 1.0 for r in episodes),
           "left_arm_touched_the_peg_over_1n": sum(r["max_left_on_peg_n"] > 1.0 for r in episodes)}
    xpo["pass"] = xpo["handoff_ok"] == n and len(valid) >= 0.002 * n
    out["XP"] = xpo
    out["all_pass"] = all(out[k]["pass"] for k in ("W", "E", "X", "XP"))
    print(json.dumps(out, indent=1))
    c.write_json(DIR / "summary.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument("--seeds", help="a range such as 8100-8124 (a subset of the part's scenes)")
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
