"""SocketPress Stage 4: the whole inverse, executed, and the measures the protocol asks for.

The protocol is artifacts/press_stage34_20261216/PROTOCOL.md §5 (SocketPeg's Stage 4,
socket_stage4_execute.py, with the press's bindings and the physical-stabilization measures). The
script refuses to run unless every file in the protocol's frozen.json still has its frozen hash.

Every episode: reset the scene (rebuilt, so it depends on its seed alone), run the forward skill
(insert), and check that it happened: the forward operator's signed effects robustly hold and the
measured Boolean state is the one Stage 2 planned from. If not, the scene is re-rolled at
seed + 10,000 k, at most 5 tries, and the re-roll is recorded. Then plan from the measured state with
the frozen planner, and run the plan with the press executive, unchanged: a learned step stops when
its target first robustly holds, at most 40 steps, up to 3 attempts. The final state is judged
against the complete signed goal G and the positive goal G+, robustly and as Boolean.

Modes and conditions (test scenes 7200-7249 unless --seeds):

  policy RUN    one trained run's selected checkpoint (its SHA-256 checked against its summary)
                  full           planned with G, the hole filled by the learned press; if G is met,
                                 the forward skill runs again and its effects must robustly hold
                  positive_only  planned with (G+, nothing), the same press
                  relearned      the learned press modelled from its own executions on the
                                 extraction scenes 7300-7309, added to the library, planned with G
                                 and no hole
  scripted      the references, once
                  scripted                Stage 0's scripted press (8 mm, D_ref) added to the library, G
                  scripted_positive_only  the same, with (G+, nothing)
                  library_only            no plan exists; the planned steps without the hole are run,
                                          to show where they stop
  baselines     no press, once; primitives called directly, bypassing the executive's checks
                  unsupported   grasp, extract: no left hand
                  hover_only    grasp, approach (the 5 mm hover), extract, withdraw

Recorded in each episode, beside the executive's report:
  * physical stabilization: during the first extract(peg,right), the socket's largest rise, which
    must be at most 1 mm (Stage 0b's `stabilized`), reported apart from symbolic restoration;
  * right after the first extract: peg robustly out, socket robustly home, peg robustly held
    (Stage 0b's `restored`), and what `pressing` read during the lift;
  * over every control step of the learned press, all attempts: each fence robustly broken and not
    robustly held, in steps; the socket's largest shift and rise; at each attempt's end, the target's
    score, the press force and the hand's offset from the press point.

To record these without changing the executive, the script wraps two of its entries while an episode
runs: the extract primitive (watched with Stage 0b's `watching`) and run_learned (it passes a
recording callback through run_learned's own `on_step`). For the scripted conditions it also binds
press(socket,left) to Stage 0's scripted press, as Stage 0c's E12 ran it. Nothing else changes.

Writes one JSON per call (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_stage4_execute.py policy <run dir> --out <file>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

import press_stage0b_common as c
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs.press_hole_env import PressHoleEnv, load_spec, make_scene, policy_for
from inverse_skills.logging.rollout import ForwardRollout
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.extractor import OperatorExtractor
from inverse_skills.operators.handoff import Prepared, collect_demonstrations, handoff_conditions, summarize_attempts
from inverse_skills.operators.hole_planner import Action, spec_fences, spec_target
from inverse_skills.operators.literals import ROBUST_FALSE, join, robust_value, robustly_unmet

torch.set_num_threads(1)

FOLDER = Path("artifacts/press_stage34_20261216")
FROZEN = FOLDER / "frozen.json"
STAGE12 = Path("artifacts/press_stage12_20261216")
TEST_SEEDS = tuple(range(7200, 7250))
EXTRACTION_SEEDS = tuple(range(7300, 7310))
EXTRACT, PRESS = "extract(peg,right)", "press(socket,left)"
D_REF = json.loads((c.OUT / "calibration" / "values.json").read_text())["D_ref_mm"] / 1000      # 8 mm
_MAX_FORWARD_ATTEMPTS = 5
_RE_ROLL = 10_000


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_frozen() -> None:
    changed = [f for f, digest in json.loads(FROZEN.read_text())["files"].items() if sha256(Path(f)) != digest]
    if changed:
        raise SystemExit("changed since the freeze: " + ", ".join(changed))


def goal_from_operator(path: Path) -> tuple[list[str], list[str]]:
    """The positive and negative goal literals of an extracted operator's inverse target (as Stage 2)."""
    terms = json.loads(path.read_text())["operator"]["inverse_target_terms"]
    return (sorted(t["key"] for t in terms if t["polarity"] == "positive"),
            sorted(t["key"] for t in terms if t["polarity"] == "negative"))


# -- the forward skill, checked ---------------------------------------------------------------------


def forward_effects(operator_path: Path):
    data = json.loads(Path(operator_path).read_text())["operator"]
    return join((t["key"] for t in data["add_effects"]), (t["key"] for t in data["delete_effects"]))


def not_inserted(scores: dict, expected: frozenset[str], forward) -> list[str]:
    """Why this scene is not the one the plan starts from; empty if it is."""
    reasons = [f"forward effect {l} not robustly measured ({scores[l.atom]:.2f})" for l in robustly_unmet(forward, scores)]
    state = hp.symbolic_state(scores)
    if state != expected:
        reasons.append("differs from the planned start: " + ", ".join(sorted(state ^ expected)))
    return reasons


def inserted(env, seed: int, expected: frozenset[str], forward):
    """The scene the forward skill leaves for this seed, re-rolled until it is the planned start."""
    for attempt in range(_MAX_FORWARD_ATTEMPTS):
        obs = prim.forward(env, prim.reset(env, seed + attempt * _RE_ROLL))
        if not not_inserted(pex.scores(obs), expected, forward):
            return obs, attempt
    raise RuntimeError(f"seed {seed}: the forward skill never produced the planned start")


# -- what the executive does not record ---------------------------------------------------------------


def measure(obs) -> dict:
    return {"scores": pex.scores(obs), **PressHoleEnv.physics(obs)}


def scripted_press(env, obs):
    """Stage 0's scripted press at the reference depth, as Stage 0c's E12 ran it."""
    return prim.press(env, obs, D_REF)[0]


@contextmanager
def recording(bind_scripted_press: bool = False):
    """While an episode runs: every control step of every learned attempt (index 0 is the attempt's
    start), and each extract(peg,right) watched step by step. What runs is unchanged."""
    record = {"attempts": [], "extractions": []}
    extract, run_learned = pex.PRIMITIVES[EXTRACT], pex.run_learned

    def recorded_extract(env, obs):
        before = {"pressing": pex.scores(obs)[pdm.PRESSING], "force": c.handoff_forces(obs),
                  **PressHoleEnv.physics(obs)}
        with c.watching(env, with_scores=True) as log:
            obs = extract(env, obs)
        record["extractions"].append({"before": before, **c.lift_summary(log, pex.scores(obs))})
        return obs

    def recorded_run_learned(env, obs, policy, target, steps=pex.LEARNED_STEPS, on_step=None):
        trace = [measure(obs)]

        def on_each(o):
            trace.append(measure(o))
            if on_step is not None:
                on_step(o)
        obs = run_learned(env, obs, policy, target, steps, on_step=on_each)
        record["attempts"].append(trace)
        return obs

    pex.PRIMITIVES[EXTRACT], pex.run_learned = recorded_extract, recorded_run_learned
    if bind_scripted_press:
        pex.PRIMITIVES[PRESS] = scripted_press
    try:
        yield record
    finally:
        pex.PRIMITIVES[EXTRACT], pex.run_learned = extract, run_learned
        pex.PRIMITIVES.pop(PRESS, None)


def learned_execution(record: dict, target, fences) -> dict | None:
    """The learned press's execution, over all its attempts."""
    if not record["attempts"]:
        return None
    steps = [m for trace in record["attempts"] for m in trace[1:]]     # the control steps it ran
    end = record["attempts"][-1][-1]
    return {
        "attempts": len(record["attempts"]),
        "control_steps": len(steps),
        "target_at_each_attempt_end": [trace[-1]["scores"][target.atom] for trace in record["attempts"]],
        "attempts_ending_uncertain": sum(robust_value(trace[-1]["scores"][target.atom]) == "uncertain"
                                         for trace in record["attempts"]),
        "target_at_end": target.robustly_holds(end["scores"][target.atom]),
        "fences_broken_at_end": [str(f) for f in sorted(fences) if f.complement().robustly_holds(end["scores"][f.atom])],
        "fences_not_held_at_end": [str(f) for f in sorted(fences) if not f.robustly_holds(end["scores"][f.atom])],
        "fence_broken_steps": {str(f): sum(f.complement().robustly_holds(m["scores"][f.atom]) for m in steps)
                               for f in sorted(fences)},
        "fence_not_held_steps": {str(f): sum(not f.robustly_holds(m["scores"][f.atom]) for m in steps)
                                 for f in sorted(fences)},
        "peg_left_socket": any(m["scores"][pdm.PEG_IN] <= ROBUST_FALSE for m in steps),
        "max_socket_shift_mm": max((m["socket_shift_mm"] for m in steps), default=0.0),
        "max_socket_rise_mm": max((m["socket_rise_mm"] for m in steps), default=0.0),
        "press_force_at_end_n": end["press_force_n"],
        "hand_offset_at_end_mm": end["hand_offset_mm"],
    }


def first_extraction(record: dict) -> dict | None:
    """Both outcomes of the first extract: restored (symbolic) and stabilized (physical), apart."""
    if not record["extractions"]:
        return None
    first = record["extractions"][0]
    return {k: v for k, v in first.items() if k != "scores"}


# -- one episode -----------------------------------------------------------------------------------


def judged(goal, scores: dict) -> dict:
    literals = join(*goal)
    unmet = [str(l) for l in robustly_unmet(literals, scores)]
    return {"met": not unmet, "met_boolean": all(l.boolean_holds(scores[l.atom]) for l in literals), "unmet": unmet}


def forward_again(env, obs, forward) -> dict:
    obs = prim.forward(env, obs)
    unmet = [str(l) for l in robustly_unmet(forward, pex.scores(obs))]
    return {"ok": not unmet, "effects_unmet": unmet}


def run_episode(env, seed: int, condition: dict, start, forward, goal, positive_goal, target, fences) -> dict:
    obs, rerolls = inserted(env, seed, start, forward)
    state = hp.symbolic_state(pex.scores(obs))
    row = {"seed": seed, "forward_rerolls": rerolls, "measured_state": sorted(state)}
    if condition.get("steps") is not None:                       # library only: the fixed steps
        steps = condition["steps"]
        row["plan_exists"] = bool(hp.plan(condition["domain"], state, *goal, max_delegated=0))
    else:
        result = hp.plan(condition["domain"], state, *condition["plan_goal"], max_delegated=condition["max_delegated"])
        steps = list(result.steps) if result else []
    row["plan"] = [s.name for s in steps]
    with recording(bind_scripted_press=condition.get("scripted_press", False)) as record:
        obs, report = pex.execute_plan(env, obs, steps, goal=condition["plan_goal"], domain=condition["domain"],
                                       learned=condition["learned"])
    final = report.final_scores
    row.update(report.to_dict())
    row["complete_goal"] = judged(goal, final)
    row["positive_goal"] = judged(positive_goal, final)
    row["concealed"] = row["positive_goal"]["met"] and not row["complete_goal"]["met"]
    row["learned_execution"] = learned_execution(record, target, fences)
    row["first_extraction"] = first_extraction(record)
    row["extractions"] = len(record["extractions"])
    if condition.get("forward_again") and row["complete_goal"]["met"]:
        row["forward_again"] = forward_again(env, obs, forward)
    return row


def baseline_episode(env, seed: int, hover: bool, start, forward, goal, positive_goal) -> dict:
    """No press: the primitives called directly, without the executive's precondition checks."""
    obs, rerolls = inserted(env, seed, start, forward)
    obs = prim.grasp(env, obs)
    if hover:
        obs = prim.approach(env, obs)
    with recording() as record:
        obs = pex.PRIMITIVES[EXTRACT](env, obs)                   # the watched extract
    if hover:
        obs = prim.withdraw(env, obs)
    final = pex.scores(obs)
    return {"seed": seed, "forward_rerolls": rerolls, "plan": ["grasp", *(["approach"] if hover else []), "extract",
                                                               *(["withdraw"] if hover else [])],
            "final_scores": final, "complete_goal": judged(goal, final), "positive_goal": judged(positive_goal, final),
            "concealed": judged(positive_goal, final)["met"] and not judged(goal, final)["met"],
            "first_extraction": first_extraction(record), "extractions": 1, "steps": [], "learned_execution": None}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    learned = [r["learned_execution"] for r in rows if r["learned_execution"]]
    lifts = [r for r in rows if r["first_extraction"] is not None]
    summary = {
        "episodes": n,
        "complete_goal_met": sum(r["complete_goal"]["met"] for r in rows),
        "complete_goal_met_boolean": sum(r["complete_goal"]["met_boolean"] for r in rows),
        "positive_goal_met": sum(r["positive_goal"]["met"] for r in rows),
        "concealed": sum(r["concealed"] for r in rows),
        "unmet_literals": sorted({l for r in rows for l in r["complete_goal"]["unmet"]}),
        "forward_rerolls": sum(r["forward_rerolls"] for r in rows),
        "diverging_steps": sum(bool(s["divergence"]) for r in rows for s in r["steps"]),
        "plans": sorted({" -> ".join(r["plan"]) or "no plan" for r in rows}),
        # the extraction: physical stabilization and symbolic restoration, apart
        "extracted": len(lifts),
        "stabilized": sum(r["first_extraction"]["stabilized"] for r in lifts),
        "restored_after_first_extract": sum(r["first_extraction"]["restored"] for r in lifts),
        "complete_goal_met_and_stabilized": sum(r["complete_goal"]["met"] and r["first_extraction"]["stabilized"]
                                                for r in lifts),
        "complete_goal_met_not_stabilized": sum(r["complete_goal"]["met"] and not r["first_extraction"]["stabilized"]
                                                for r in lifts),
        "max_rise_mm": max((r["first_extraction"]["max_rise_mm"] for r in lifts), default=None),
        "median_max_rise_mm": float(np.median([r["first_extraction"]["max_rise_mm"] for r in lifts])) if lifts else None,
        "pressing_robust_throughout_lift": sum(r["first_extraction"]["pressing_robust_throughout"] for r in lifts),
        "pressing_robustly_false_at_lowest": sum(r["first_extraction"]["min_pressing_during"] <= ROBUST_FALSE
                                                 for r in lifts),
    }
    if "plan_exists" in rows[0]:                       # library only: is there a plan at all?
        summary["plan_found"] = sum(r["plan_exists"] for r in rows)
    if any("forward_again" in r for r in rows):
        summary["forward_again_ok"] = sum(r["forward_again"]["ok"] for r in rows if "forward_again" in r)
    if learned:
        summary["learned"] = {
            "episodes_with_the_skill": len(learned),
            "target_at_end": sum(l["target_at_end"] for l in learned),
            "attempts_ending_uncertain": sum(l["attempts_ending_uncertain"] for l in learned),
            "episodes_retried": sum(l["attempts"] > 1 for l in learned),
            "episodes_with_a_fence_broken_at_end": sum(bool(l["fences_broken_at_end"]) for l in learned),
            "episodes_with_a_fence_broken_during": sum(any(l["fence_broken_steps"].values()) for l in learned),
            "fence_broken_steps": {f: sum(l["fence_broken_steps"][f] for l in learned) for f in learned[0]["fence_broken_steps"]},
            "fence_not_held_steps": {f: sum(l["fence_not_held_steps"][f] for l in learned) for f in learned[0]["fence_not_held_steps"]},
            "control_steps": sum(l["control_steps"] for l in learned),
            "median_control_steps": float(np.median([l["control_steps"] for l in learned])),
            "episodes_peg_left_socket": sum(l["peg_left_socket"] for l in learned),
            "max_socket_shift_mm": max(l["max_socket_shift_mm"] for l in learned),
            "max_socket_rise_mm": max(l["max_socket_rise_mm"] for l in learned),
            "median_press_force_at_end_n": float(np.median([l["press_force_at_end_n"] for l in learned])),
            "max_hand_offset_at_end_mm": max(l["hand_offset_at_end_mm"] for l in learned),
        }
    return summary


# -- the learned press as a library action ---------------------------------------------------------


def learn_operator(env, policy, spec: dict, start, domain, forward) -> tuple[Action, dict]:
    """Model the learned press from its own executions on the extraction scenes, each from a valid
    handoff checked before the policy runs (as SocketPeg's Stage 4)."""
    prefix = [Action.from_dict(a) for a in spec["prefix"]]
    target = spec_target(spec)
    conditions = handoff_conditions(domain, start, spec)

    def prepare(scene_seed: int) -> Prepared:
        obs = prim.forward(env, prim.reset(env, scene_seed))
        reasons = not_inserted(pex.scores(obs), start, forward)
        if reasons:
            return Prepared(failed_stage="forward", reason="; ".join(reasons))
        obs, report = pex.execute_plan(env, obs, prefix, domain=domain)      # as the hole environment's prefix
        failed = next((s for s in report.steps if not s.ok), None)
        if failed is not None or len(report.steps) != len(prefix):
            return Prepared(failed_stage="prefix", reason=f"{failed.action}: {failed.detail}" if failed else "stopped")
        return Prepared(scores=pex.scores(obs), context=obs)

    def demonstrate(scene_seed: int, obs) -> ForwardRollout:
        before = prim.obs_to_scene(obs)
        obs = pex.run_learned(env, obs, policy, target)
        return ForwardRollout(skill_name=f"learned:{target}", demo_id=f"run_{scene_seed}",
                              scenes=[before, prim.obs_to_scene(obs, timestep=1)])

    rollouts, attempts = collect_demonstrations(EXTRACTION_SEEDS, conditions, prepare, demonstrate)
    extracted = OperatorExtractor(ppr.registry()).extract(f"learned:{target}", rollouts)
    action = hp.learned_action(target, extracted.operator)
    return action, {"seeds": list(EXTRACTION_SEEDS), "rollouts": len(rollouts),
                    "handoff_conditions": conditions.to_dict(), "handoff_attempts": [a.to_dict() for a in attempts],
                    "handoff_summary": summarize_attempts(attempts), "operator": extracted.operator.to_dict(),
                    "scores": extracted.scores, "action": action.to_dict(),
                    "effects_contain_the_target": target in action.effect_literals}


# -- the modes ----------------------------------------------------------------------------------------


def checked_model(run_dir: Path, name: str):
    """A checkpoint of a run, after checking it is the file its summary recorded."""
    path = run_dir / f"{name}.zip"
    recorded = json.loads((run_dir / "summary.json").read_text())["checkpoints"][name]["sha256"]
    if sha256(path) != recorded:
        raise SystemExit(f"{path} is not the recorded checkpoint")
    return SAC.load(path, device="cuda"), recorded


def report_row(name: str, row: dict) -> str:
    failed = next((s for s in row["steps"] if not s["ok"]), None)
    status = "complete goal met" if row["complete_goal"]["met"] else (
        f"failed at {failed['action']} ({failed['detail']})" if failed else
        "complete goal not met: " + ", ".join(row["complete_goal"]["unmet"]))
    lift = row["first_extraction"]
    learned = row["learned_execution"]
    return (f"  seed {row['seed']}: {status}"
            + (f"; rise {lift['max_rise_mm']} mm ({'stabilized' if lift['stabilized'] else 'NOT stabilized'})" if lift else "")
            + (f"; press {learned['control_steps']} steps, {learned['attempts']} attempt(s)" if learned else "")
            + (f"; forward re-rolled {row['forward_rerolls']}x" if row["forward_rerolls"] else ""))


def run_conditions(env, conditions: dict, seeds, start, forward, goal, positive_goal, target, fences) -> dict:
    results = {}
    for name, condition in conditions.items():
        print(f"\n{name}", flush=True)
        rows = []
        for seed in seeds:
            if "hover" in condition:
                row = baseline_episode(env, seed, condition["hover"], start, forward, goal, positive_goal)
            else:
                row = run_episode(env, seed, condition, start, forward, goal, positive_goal, target, fences)
            rows.append(row)
            print(report_row(name, row), flush=True)
        results[name] = {"summary": summarize(rows), "rows": rows}
        s = results[name]["summary"]
        print(f"  {name}: complete goal {s['complete_goal_met']}/{s['episodes']} (Boolean {s['complete_goal_met_boolean']}),"
              f" stabilized {s['stabilized']}/{s['extracted']}, positive goal {s['positive_goal_met']},"
              f" concealed {s['concealed']}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("policy", "scripted", "baselines"))
    ap.add_argument("run", type=Path, nargs="?", help="a training run's folder (policy mode)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="full,positive_only,relearned", help="policy mode only")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=None)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    if args.mode == "policy" and args.run is None:
        raise SystemExit("policy mode needs a run folder")
    check_frozen()

    spec_path, operator_path, plan_path = STAGE12 / "hole_spec.json", STAGE12 / "stage1_operator.json", STAGE12 / "stage2_plan.json"
    spec = load_spec(spec_path)
    target, fences = spec_target(spec), spec_fences(spec)
    goal = goal_from_operator(operator_path)
    positive_goal = (goal[0], [])
    forward = forward_effects(operator_path)
    starts = {frozenset(row["state"]) for row in json.loads(plan_path.read_text())["seeds"]}
    if len(starts) != 1:
        raise SystemExit("the Stage 2 seeds measured different states; there is no single start")
    start = next(iter(starts))
    domain = pdm.domain()
    planned = hp.plan(domain, start, *goal)
    if list(planned.actions) != spec["plan"]:
        raise SystemExit("the plan differs from the one the press was trained for; rerun Stage 2")

    env = make_scene()
    started = time.time()
    seeds = args.seeds or list(TEST_SEEDS)
    record: dict = {"mode": args.mode, "inputs": {"spec": str(spec_path), "spec_sha256": sha256(spec_path),
                                                  "operator": str(operator_path), "plan": str(plan_path),
                                                  "frozen": str(FROZEN), "frozen_sha256": sha256(FROZEN)},
                    "start": sorted(start), "goal": [str(l) for l in sorted(join(*goal))], "target": str(target),
                    "fences": [str(f) for f in sorted(fences)]}

    if args.mode == "policy":
        model, digest = checked_model(args.run, "sac_hole_best")
        policy = policy_for(model, target)
        record["inputs"].update(run=str(args.run), checkpoint="sac_hole_best", checkpoint_sha256=digest)
        wanted = args.conditions.split(",")
        conditions = {}
        if "full" in wanted:
            conditions["full"] = {"domain": domain, "plan_goal": goal, "max_delegated": 2, "learned": {target: policy},
                                  "forward_again": True}
        if "positive_only" in wanted:
            conditions["positive_only"] = {"domain": domain, "plan_goal": positive_goal, "max_delegated": 2,
                                           "learned": {target: policy}}
        if "relearned" in wanted:
            print(f"modelling LEARNED[{target}] from its executions on scenes {EXTRACTION_SEEDS[0]}-{EXTRACTION_SEEDS[-1]}")
            action, learned_record = learn_operator(env, policy, spec, start, domain, forward)
            print(f"  pre {', '.join(str(l) for l in sorted(action.precondition_literals))}")
            print(f"  eff {', '.join(str(l) for l in sorted(action.effect_literals))}")
            print(f"  the extracted effects {'contain' if learned_record['effects_contain_the_target'] else 'do NOT contain'}"
                  f" {target}")
            relearned_domain = pdm.domain(extra_actions=[action])
            relearned_plan = hp.plan(relearned_domain, start, *goal, max_delegated=0)
            learned_record["plan_at_the_stage2_start"] = list(relearned_plan.actions) if relearned_plan else None
            record["learned_operator"] = learned_record
            conditions["relearned"] = {"domain": relearned_domain, "plan_goal": goal, "max_delegated": 0,
                                       "learned": {target: policy}}
        record["conditions"] = run_conditions(env, conditions, seeds, start, forward, goal, positive_goal, target, fences)

    elif args.mode == "scripted":
        scripted = pdm.domain(extra_actions=[pdm.scripted_press()])
        conditions = {
            "scripted": {"domain": scripted, "plan_goal": goal, "max_delegated": 0, "learned": {},
                         "scripted_press": True, "forward_again": True},
            "scripted_positive_only": {"domain": scripted, "plan_goal": positive_goal, "max_delegated": 0,
                                       "learned": {}, "scripted_press": True},
            "library_only": {"domain": domain, "plan_goal": goal, "max_delegated": 0, "learned": {},
                             "steps": [s for s in planned.steps if s.hole_for is None]},
        }
        record["scripted_press_depth_m"] = D_REF
        record["conditions"] = run_conditions(env, conditions, seeds, start, forward, goal, positive_goal, target, fences)

    else:                                                       # no press at all
        conditions = {"unsupported": {"hover": False}, "hover_only": {"hover": True}}
        record["conditions"] = run_conditions(env, conditions, seeds, start, forward, goal, positive_goal, target, fences)

    env.close()
    record["seeds"] = seeds
    record["minutes"] = round((time.time() - started) / 60, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    print(f"\nwrote {args.out} ({record['minutes']} min)")


if __name__ == "__main__":
    main()
