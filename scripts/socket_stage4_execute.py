"""Stage 4 for SocketPeg-v1: the whole inverse, executed, and the measures the protocol asks for.

The protocol is BIMANUAL_DRAFT.md §3.7 (artifacts/round3_20261210), with the two P4 conditions of
artifacts/p4_ablations_20261211/PLAN.md, frozen in artifacts/socketpeg_20261211/PROTOCOL.md.

Every episode: reset the scene (rebuilt, so it depends on its seed alone), run the forward skill
(insert), and check that it happened: the forward operator's signed effects robustly hold and the
measured Boolean state is the one Stage 2 planned from. If not, the scene is re-rolled at
seed + 10,000 k, at most 5 tries, and the re-roll is recorded (as in Stow). Then plan from the
measured state with the frozen exact planner, and run the plan with the socket executive,
unchanged: a learned step stops when its target first robustly holds, at most 40 steps, up to 3
attempts. The final state is judged against the complete signed goal G and the positive goal G+,
robustly and as Boolean.

Modes and conditions:

  policy RUN    one trained run's selected checkpoint (its SHA-256 checked against its summary)
                  full           planned with G, the hole filled by the learned skill
                  positive_only  planned with (G+, nothing), the same skill (P4 A2)
                  relearned      the learned skill modelled from its own executions on the
                                 extraction scenes 600-609, added to the library, planned with G and
                                 no holes
  scripted      the references
                  scripted                the scripted securing grasp added to the library, with G
                  scripted_positive_only  the same, with (G+, nothing) (P4 A2)
                  library_only            no plan exists; the planned steps without the hole are run,
                                          to show where they stop
  curve RUN     every kept checkpoint of a run, the "full" condition on the validation scenes
                500-519: the complete-restoration learning curve, never used for selection

Recorded in each episode, beside the executive's report:
  * over every control step of the learned skill, all attempts: each fence robustly broken and not
    robustly held, in steps; the socket's largest shift from home; whether the peg left the
    socket; the peak pinch force of the weaker finger (P4 B, "throughout execution");
  * each attempt's end: the target's score, so grips that end uncertain are counted;
  * after the first extract(peg,right): whether the peg is out and the socket robustly home. This
    is the check that `secured` predicts a successful extraction (§3.7).

To record these without changing the executive, the script wraps two of its entries while an episode
runs: the extract primitive (it records the scene after the primitive returns) and run_learned (it
passes a recording callback through run_learned's own `on_step`). Neither changes what runs.

Writes one JSON per call (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python scripts/socket_stage4_execute.py policy <run dir> --out <file>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_domain as sdm
from inverse_skills.envs import socket_executive as ex
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs.socket_hole_env import load_spec
from inverse_skills.logging.rollout import ForwardRollout
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.extractor import OperatorExtractor
from inverse_skills.operators.handoff import Prepared, collect_demonstrations, handoff_conditions, summarize_attempts
from inverse_skills.operators.hole_planner import Action, spec_fences, spec_target
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE, join, robust_value, robustly_unmet

torch.set_num_threads(1)

TEST_SEEDS = tuple(range(1000, 1050))
VALIDATION_SEEDS = tuple(range(500, 520))
EXTRACTION_SEEDS = tuple(range(600, 610))
EXTRACT = "extract(peg,right)"
PEG_IN, SOCKET_HOME = "in_socket(peg)", "in_region(socket,home)"
_MAX_FORWARD_ATTEMPTS = 5
_RE_ROLL = 10_000


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_env():
    return gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")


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
        obs = prim.forward_insert(env, prim.reset(env, seed + attempt * _RE_ROLL))
        if not not_inserted(ex.scores(obs), expected, forward):
            return obs, attempt
    raise RuntimeError(f"seed {seed}: the forward skill never produced the planned start")


# -- what the executive does not record ---------------------------------------------------------------


def measure(obs) -> dict:
    return {"scores": ex.scores(obs),
            "socket_shift_mm": float(np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000),
            "pinch_n": [float(p) for p in prim.pinch(obs, "left")]}


@contextmanager
def recording():
    """While an episode runs: the scene at every control step of every learned attempt (index 0 is
    the attempt's start), and the scores after every extract(peg,right). What runs is unchanged."""
    record = {"attempts": [], "extractions": []}
    extract, run_learned = ex.PRIMITIVES[EXTRACT], ex.run_learned

    def recorded_extract(env, obs):
        obs = extract(env, obs)
        record["extractions"].append(ex.scores(obs))
        return obs

    def recorded_run_learned(env, obs, policy, target, steps=ex.LEARNED_STEPS, on_step=None):
        trace = [measure(obs)]

        def on_each(o):
            trace.append(measure(o))
            if on_step is not None:
                on_step(o)
        obs = run_learned(env, obs, policy, target, steps, on_step=on_each)
        record["attempts"].append(trace)
        return obs

    ex.PRIMITIVES[EXTRACT], ex.run_learned = recorded_extract, recorded_run_learned
    try:
        yield record
    finally:
        ex.PRIMITIVES[EXTRACT], ex.run_learned = extract, run_learned


def learned_execution(record: dict, target, fences) -> dict | None:
    """The learned skill's execution, over all its attempts (P4 B)."""
    if not record["attempts"]:
        return None
    steps = [m for trace in record["attempts"] for m in trace[1:]]     # the control steps it ran
    end = record["attempts"][-1][-1]["scores"]
    return {
        "attempts": len(record["attempts"]),
        "control_steps": len(steps),
        "target_at_each_attempt_end": [trace[-1]["scores"][target.atom] for trace in record["attempts"]],
        "attempts_ending_uncertain": sum(robust_value(trace[-1]["scores"][target.atom]) == "uncertain"
                                         for trace in record["attempts"]),
        "target_at_end": target.robustly_holds(end[target.atom]),
        "fences_broken_at_end": [str(f) for f in sorted(fences) if f.complement().robustly_holds(end[f.atom])],
        "fences_not_held_at_end": [str(f) for f in sorted(fences) if not f.robustly_holds(end[f.atom])],
        "fence_broken_steps": {str(f): sum(f.complement().robustly_holds(m["scores"][f.atom]) for m in steps)
                               for f in sorted(fences)},
        "fence_not_held_steps": {str(f): sum(not f.robustly_holds(m["scores"][f.atom]) for m in steps)
                                 for f in sorted(fences)},
        "peg_left_socket": any(m["scores"][PEG_IN] <= ROBUST_FALSE for m in steps),
        "max_socket_shift_mm": max((m["socket_shift_mm"] for m in steps), default=0.0),
        "peak_pinch_n": max((min(m["pinch_n"]) for m in steps), default=0.0),
    }


def after_first_extraction(record: dict) -> dict | None:
    """§3.7: after the first extraction, is the peg out and the socket robustly home?"""
    if not record["extractions"]:
        return None
    s = record["extractions"][0]
    peg_out, home = s[PEG_IN] <= ROBUST_FALSE, s[SOCKET_HOME] >= ROBUST_TRUE
    return {"peg_out": peg_out, "socket_home": home, "succeeded": peg_out and home,
            "in_socket": s[PEG_IN], "socket_home_score": s[SOCKET_HOME]}


# -- one episode -----------------------------------------------------------------------------------


def judged(goal, scores: dict) -> dict:
    literals = join(*goal)
    unmet = [str(l) for l in robustly_unmet(literals, scores)]
    return {"met": not unmet, "met_boolean": all(l.boolean_holds(scores[l.atom]) for l in literals), "unmet": unmet}


def run_episode(env, seed: int, condition: dict, start, forward, goal, positive_goal, target, fences) -> dict:
    obs, rerolls = inserted(env, seed, start, forward)
    state = hp.symbolic_state(ex.scores(obs))
    row = {"seed": seed, "forward_rerolls": rerolls, "measured_state": sorted(state)}
    if condition.get("steps") is not None:                       # library only: the fixed steps
        steps = condition["steps"]
        row["plan_exists"] = bool(hp.plan(condition["domain"], state, *goal, max_delegated=0))
    else:
        result = hp.plan(condition["domain"], state, *condition["plan_goal"], max_delegated=condition["max_delegated"])
        steps = list(result.steps) if result else []
    row["plan"] = [s.name for s in steps]
    with recording() as record:
        obs, report = ex.execute_plan(env, obs, steps, goal=condition["plan_goal"], domain=condition["domain"],
                                      learned=condition["learned"])
    final = report.final_scores
    row.update(report.to_dict())
    row["complete_goal"] = judged(goal, final)
    row["positive_goal"] = judged(positive_goal, final)
    row["concealed"] = row["positive_goal"]["met"] and not row["complete_goal"]["met"]
    row["learned_execution"] = learned_execution(record, target, fences)
    row["after_first_extraction"] = after_first_extraction(record)
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    learned = [r["learned_execution"] for r in rows if r["learned_execution"]]
    secured = [r for r in rows if r["after_first_extraction"] is not None]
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
    }
    if "plan_exists" in rows[0]:                       # library only: is there a plan at all?
        summary["plan_found"] = sum(r["plan_exists"] for r in rows)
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
            "episodes_peg_left_socket": sum(l["peg_left_socket"] for l in learned),
            "max_socket_shift_mm": max(l["max_socket_shift_mm"] for l in learned),
            "median_peak_pinch_n": float(np.median([l["peak_pinch_n"] for l in learned])),
        }
    if secured:
        summary["after_first_extraction"] = {"extractions": len(secured),
                                             "succeeded": sum(r["after_first_extraction"]["succeeded"] for r in secured)}
    return summary


# -- the learned skill as a library action ---------------------------------------------------------


def learn_operator(env, model, spec: dict, start, domain, forward) -> tuple[Action, dict]:
    """Model the learned skill from its own executions on the extraction scenes, each from a valid
    handoff checked before the policy runs (as Stow's Stage 4)."""
    prefix = [Action.from_dict(a) for a in spec["prefix"]]
    target = spec_target(spec)
    conditions = handoff_conditions(domain, start, spec)

    def prepare(scene_seed: int) -> Prepared:
        obs = prim.forward_insert(env, prim.reset(env, scene_seed))
        reasons = not_inserted(ex.scores(obs), start, forward)
        if reasons:
            return Prepared(failed_stage="forward", reason="; ".join(reasons))
        obs, report = ex.execute_plan(env, obs, prefix, domain=domain)      # as the hole environment's prefix
        failed = next((s for s in report.steps if not s.ok), None)
        if failed is not None or len(report.steps) != len(prefix):
            return Prepared(failed_stage="prefix", reason=f"{failed.action}: {failed.detail}" if failed else "stopped")
        return Prepared(scores=ex.scores(obs), context=obs)

    def demonstrate(scene_seed: int, obs) -> ForwardRollout:
        before = prim.obs_to_scene(obs)
        obs = ex.run_learned(env, obs, model, target)
        return ForwardRollout(skill_name=f"learned:{target}", demo_id=f"run_{scene_seed}",
                              scenes=[before, prim.obs_to_scene(obs, timestep=1)])

    rollouts, attempts = collect_demonstrations(EXTRACTION_SEEDS, conditions, prepare, demonstrate)
    extracted = OperatorExtractor(spr.registry()).extract(f"learned:{target}", rollouts)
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


def run_conditions(env, conditions: dict, seeds, start, forward, goal, positive_goal, target, fences) -> dict:
    results = {}
    for name, condition in conditions.items():
        print(f"\n{name}", flush=True)
        rows = []
        for seed in seeds:
            row = run_episode(env, seed, condition, start, forward, goal, positive_goal, target, fences)
            rows.append(row)
            failed = next((s for s in row["steps"] if not s["ok"]), None)
            status = "complete goal met" if row["complete_goal"]["met"] else (
                f"failed at {failed['action']} ({failed['detail']})" if failed else
                "complete goal not met: " + ", ".join(row["complete_goal"]["unmet"]))
            learned = row["learned_execution"]
            print(f"  seed {seed}: {status}" + (f"; skill {learned['control_steps']} steps, {learned['attempts']} attempt(s)"
                                               if learned else "") + (f"; forward re-rolled {row['forward_rerolls']}x"
                                                                      if row["forward_rerolls"] else ""), flush=True)
        results[name] = {"summary": summarize(rows), "rows": rows}
        s = results[name]["summary"]
        print(f"  {name}: complete goal {s['complete_goal_met']}/{s['episodes']} (Boolean {s['complete_goal_met_boolean']}),"
              f" positive goal {s['positive_goal_met']}, concealed {s['concealed']}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("policy", "scripted", "curve"))
    ap.add_argument("run", type=Path, nargs="?", help="a training run's folder (policy and curve modes)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="full,positive_only,relearned", help="policy mode only")
    ap.add_argument("--checkpoint", default="sac_hole_best",
                    help="policy mode: which of the run's checkpoints (the second attempt names the selected ckpt_<n>)")
    ap.add_argument("--curve-interactions", type=lambda s: [int(x) for x in s.split(",")], default=None,
                    help="curve mode: only these checkpoints (default: every kept checkpoint)")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--spec", type=Path, default=Path("artifacts/socket/hole_spec.json"))
    ap.add_argument("--operator", type=Path, default=Path("artifacts/socket/stage1_operator.json"))
    ap.add_argument("--plan", type=Path, default=Path("artifacts/socket/stage2_plan.json"),
                    help="the Stage 2 record: its measured state is the one every episode must start in")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    if args.mode != "scripted" and args.run is None:
        raise SystemExit("policy and curve modes need a run folder")

    spec = load_spec(args.spec)
    target, fences = spec_target(spec), spec_fences(spec)
    goal = sdm.goal_from_operator(args.operator)
    positive_goal = (goal[0], set())
    forward = forward_effects(args.operator)
    starts = {frozenset(row["state"]) for row in json.loads(args.plan.read_text())["seeds"]}
    if len(starts) != 1:
        raise SystemExit("the Stage 2 seeds measured different states; there is no single start")
    start = next(iter(starts))
    domain = sdm.domain()
    planned = hp.plan(domain, start, *goal)
    if list(planned.actions) != spec["plan"]:
        raise SystemExit("the plan differs from the one the skill was trained for; rerun Stage 2")

    env = make_env()
    started = time.time()
    record: dict = {"mode": args.mode, "inputs": {"spec": str(args.spec), "spec_sha256": sha256(args.spec),
                                                  "operator": str(args.operator), "plan": str(args.plan)},
                    "start": sorted(start), "goal": [str(l) for l in sorted(join(*goal))], "target": str(target),
                    "fences": [str(f) for f in sorted(fences)]}

    if args.mode == "policy":
        model, digest = checked_model(args.run, args.checkpoint)
        record["inputs"].update(run=str(args.run), checkpoint=args.checkpoint, checkpoint_sha256=digest)
        seeds = args.seeds or list(TEST_SEEDS)
        wanted = args.conditions.split(",")
        conditions = {}
        if "full" in wanted:
            conditions["full"] = {"domain": domain, "plan_goal": goal, "max_delegated": 2, "learned": {target: model}}
        if "positive_only" in wanted:
            conditions["positive_only"] = {"domain": domain, "plan_goal": positive_goal, "max_delegated": 2,
                                           "learned": {target: model}}
        if "relearned" in wanted:
            print(f"modelling LEARNED[{target}] from its executions on scenes {EXTRACTION_SEEDS[0]}-{EXTRACTION_SEEDS[-1]}")
            action, learned_record = learn_operator(env, model, spec, start, domain, forward)
            print(f"  pre {', '.join(str(l) for l in sorted(action.precondition_literals))}")
            print(f"  eff {', '.join(str(l) for l in sorted(action.effect_literals))}")
            print(f"  the extracted effects {'contain' if learned_record['effects_contain_the_target'] else 'do NOT contain'}"
                  f" {target}")
            record["learned_operator"] = learned_record
            conditions["relearned"] = {"domain": sdm.domain(extra_actions=[action]), "plan_goal": goal,
                                       "max_delegated": 0, "learned": {target: model}}
        record["conditions"] = run_conditions(env, conditions, seeds, start, forward, goal, positive_goal, target, fences)

    elif args.mode == "scripted":
        seeds = args.seeds or list(TEST_SEEDS)
        scripted = sdm.domain(extra_actions=[sdm.scripted_secure()])
        conditions = {
            "scripted": {"domain": scripted, "plan_goal": goal, "max_delegated": 0, "learned": {}},
            "scripted_positive_only": {"domain": scripted, "plan_goal": positive_goal, "max_delegated": 0, "learned": {}},
            "library_only": {"domain": domain, "plan_goal": goal, "max_delegated": 0, "learned": {},
                             "steps": [s for s in planned.steps if s.hole_for is None]},
        }
        record["conditions"] = run_conditions(env, conditions, seeds, start, forward, goal, positive_goal, target, fences)

    else:                                                       # the complete-restoration curve
        seeds = args.seeds or list(VALIDATION_SEEDS)
        summary = json.loads((args.run / "summary.json").read_text())
        names = sorted((n for n in summary["checkpoints"] if n.startswith("ckpt_")), key=lambda n: int(n.split("_")[1]))
        if args.curve_interactions is not None:
            names = [n for n in names if int(n.split("_")[1]) in args.curve_interactions]
        record["inputs"]["run"] = str(args.run)
        record["curve"] = []
        for name in names:
            model, digest = checked_model(args.run, name)
            condition = {"full": {"domain": domain, "plan_goal": goal, "max_delegated": 2, "learned": {target: model}}}
            result = run_conditions(env, condition, seeds, start, forward, goal, positive_goal, target, fences)["full"]
            record["curve"].append({"interactions": int(re.sub(r"\D", "", name)), "sha256": digest, **result})

    env.close()
    record["seeds"] = seeds
    record["minutes"] = round((time.time() - started) / 60, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    print(f"\nwrote {args.out} ({record['minutes']} min)")


if __name__ == "__main__":
    main()
