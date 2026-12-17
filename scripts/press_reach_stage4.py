"""SocketPress with a reaching handoff, Stage 4: the whole inverse, executed, and the measures the protocol asks for.

The protocol is artifacts/press_reach_train_20261217/PROTOCOL.md §6: SocketPress Stage 4
(press_stage4_execute.py) with the reaching handoff's bindings. Every episode runs inside
press_reach.bound(): the frozen press executive with tcp_near at 20 cm, approach to the waiting pose, the
learned skill's interface (one decision = the action held 5 control steps) and its 40-decision budget.
The script refuses to run unless every file in the protocol's frozen.json still has its frozen hash.

Every episode: reset the scene, run the forward skill and check that it happened (re-rolled at
seed + 10,000 k, at most 5 tries, if not); plan from the measured state with the frozen planner; run the
plan with the executive (a learned step stops at its first robust target, at most 40 decisions, up to 3
attempts); judge the end against the complete signed goal G and the positive goal G+, robustly and as
Boolean.

Modes and conditions (test scenes 9200-9249 unless --seeds):

  policy RUN    one trained run's selected checkpoint (its SHA-256 checked against its summary)
                  full           planned with G, the hole filled by the learned skill; if G is met, the
                                 forward skill runs again and its effects must robustly hold
                  positive_only  planned with (G+, nothing), the same skill
                  relearned      the learned skill modelled from its own executions on the extraction
                                 scenes 9300-9309 (min_max extractor, this domain's predicates), added to
                                 the library, planned with G and no hole
  scripted      the references, once
                  scripted                the scripted slide and 8 mm press (press_reach.scripted_press) as
                                          press(socket,left), with G
                  scripted_positive_only  the same, with (G+, nothing)
                  library_only            no plan exists; the planned steps without the hole are run
  baselines     no press, once; primitives called directly, bypassing the executive's checks
                  unsupported   grasp, extract: the left hand at rest
                  waiting_only  grasp, approach (the waiting pose), extract, withdraw

Measured in each episode, as SocketPress Stage 4: physical stabilization (the socket's largest rise
during the first extract, at most 1 mm), apart from symbolic restoration; right after the first extract,
peg out, socket home, peg held, and what `pressing` read during the lift; over every decision of the
learned skill, all attempts: each fence robustly broken and not robustly held, the socket's largest shift
and rise, and at each attempt's end the target's score, the press force and the hand's offset.

Writes one JSON per call (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_stage4.py policy <run dir> --out <file>
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from stable_baselines3 import SAC

import press_stage0b_common as c
import press_stage4_execute as s4           # the registry-neutral pieces, unchanged
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs.press_hole_env import PressHoleEnv, load_spec, make_scene, policy_for
from inverse_skills.logging.rollout import ForwardRollout
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.extractor import OperatorExtractor
from inverse_skills.operators.handoff import Prepared, collect_demonstrations, handoff_conditions, summarize_attempts
from inverse_skills.operators.hole_planner import Action, spec_fences, spec_target
from inverse_skills.operators.literals import join

torch.set_num_threads(1)

FOLDER = Path("artifacts/press_reach_train_20261217")
FROZEN = FOLDER / "frozen.json"
STAGE12 = Path("artifacts/press_reach_20261217/stage12")
TEST_SEEDS = tuple(range(9200, 9250))
EXTRACTION_SEEDS = tuple(range(9300, 9310))
EXTRACT, PRESS = s4.EXTRACT, s4.PRESS
D_REF = s4.D_REF                                                   # 8 mm


def check_frozen() -> None:
    changed = [f for f, digest in json.loads(FROZEN.read_text())["files"].items() if s4.sha256(Path(f)) != digest]
    if changed:
        raise SystemExit("changed since the freeze: " + ", ".join(changed))


def scripted_press(env, obs):
    """The scripted reference: slide over the plate, then the 8 mm press (the feasibility study's E)."""
    return pr.scripted_press(env, obs, D_REF)[0]


@contextmanager
def recording(bind_scripted_press: bool = False):
    """As press_stage4_execute.recording, inside press_reach.bound(): every decision of every learned
    attempt (index 0 is the attempt's start), and each extract(peg,right) watched step by step. The
    learned budget is the one bound() gives run_learned (40 decisions). What runs is unchanged."""
    record = {"attempts": [], "extractions": []}
    extract, run_learned = pex.PRIMITIVES[EXTRACT], pex.run_learned

    def recorded_extract(env, obs):
        before = {"pressing": pex.scores(obs)[pdm.PRESSING], "force": c.handoff_forces(obs),
                  **PressHoleEnv.physics(obs)}
        with c.watching(env, with_scores=True) as log:
            obs = extract(env, obs)
        record["extractions"].append({"before": before, **c.lift_summary(log, pex.scores(obs))})
        return obs

    def recorded_run_learned(env, obs, policy, target, on_step=None):
        trace = [s4.measure(obs)]

        def on_each(o):
            trace.append(s4.measure(o))
            if on_step is not None:
                on_step(o)
        obs = run_learned(env, obs, policy, target, on_step=on_each)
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


def run_episode(env, seed: int, condition: dict, start, forward, goal, positive_goal, target, fences) -> dict:
    """As press_stage4_execute.run_episode, with this script's recording."""
    obs, rerolls = s4.inserted(env, seed, start, forward)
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
    row["complete_goal"] = s4.judged(goal, final)
    row["positive_goal"] = s4.judged(positive_goal, final)
    row["concealed"] = row["positive_goal"]["met"] and not row["complete_goal"]["met"]
    row["learned_execution"] = s4.learned_execution(record, target, fences)
    row["first_extraction"] = s4.first_extraction(record)
    row["extractions"] = len(record["extractions"])
    if condition.get("forward_again") and row["complete_goal"]["met"]:
        row["forward_again"] = s4.forward_again(env, obs, forward)
    return row


def baseline_episode(env, seed: int, waiting: bool, start, forward, goal, positive_goal) -> dict:
    """No press: the primitives called directly, without the executive's precondition checks."""
    obs, rerolls = s4.inserted(env, seed, start, forward)
    obs = prim.grasp(env, obs)
    if waiting:
        obs = pr.approach(env, obs)
    with recording() as record:
        obs = pex.PRIMITIVES[EXTRACT](env, obs)                   # the watched extract
    if waiting:
        obs = prim.withdraw(env, obs)
    final = pex.scores(obs)
    plan = ["grasp", *(["approach"] if waiting else []), "extract", *(["withdraw"] if waiting else [])]
    return {"seed": seed, "forward_rerolls": rerolls, "plan": plan, "final_scores": final,
            "complete_goal": s4.judged(goal, final), "positive_goal": s4.judged(positive_goal, final),
            "concealed": s4.judged(positive_goal, final)["met"] and not s4.judged(goal, final)["met"],
            "first_extraction": s4.first_extraction(record), "extractions": 1, "steps": [], "learned_execution": None}


def learn_operator(env, policy, spec: dict, start, domain, forward, seeds) -> tuple[Action, dict]:
    """As press_stage4_execute.learn_operator, with this domain's predicates (tcp_near at 20 cm)."""
    prefix = [Action.from_dict(a) for a in spec["prefix"]]
    target = spec_target(spec)
    conditions = handoff_conditions(domain, start, spec)

    def prepare(scene_seed: int) -> Prepared:
        obs = prim.forward(env, prim.reset(env, scene_seed))
        reasons = s4.not_inserted(pex.scores(obs), start, forward)
        if reasons:
            return Prepared(failed_stage="forward", reason="; ".join(reasons))
        obs, report = pex.execute_plan(env, obs, prefix, domain=domain)
        failed = next((s for s in report.steps if not s.ok), None)
        if failed is not None or len(report.steps) != len(prefix):
            return Prepared(failed_stage="prefix", reason=f"{failed.action}: {failed.detail}" if failed else "stopped")
        return Prepared(scores=pex.scores(obs), context=obs)

    def demonstrate(scene_seed: int, obs) -> ForwardRollout:
        before = prim.obs_to_scene(obs)
        obs = pex.run_learned(env, obs, policy, target)
        return ForwardRollout(skill_name=f"learned:{target}", demo_id=f"run_{scene_seed}",
                              scenes=[before, prim.obs_to_scene(obs, timestep=1)])

    rollouts, attempts = collect_demonstrations(seeds, conditions, prepare, demonstrate)
    extracted = OperatorExtractor(pr.registry()).extract(f"learned:{target}", rollouts)
    action = hp.learned_action(target, extracted.operator)
    return action, {"seeds": list(seeds), "rollouts": len(rollouts),
                    "handoff_conditions": conditions.to_dict(), "handoff_attempts": [a.to_dict() for a in attempts],
                    "handoff_summary": summarize_attempts(attempts), "operator": extracted.operator.to_dict(),
                    "scores": extracted.scores, "action": action.to_dict(),
                    "effects_contain_the_target": target in action.effect_literals}


def selected_model(run_dir: Path):
    """The run's selected checkpoint, after checking it is the file its summary recorded."""
    summary = json.loads((run_dir / "summary.json").read_text())
    name = f"ckpt_{summary['selected']['timesteps']}"
    path = run_dir / f"{name}.zip"
    recorded = summary["checkpoints"][name]["sha256"]
    if s4.sha256(path) != recorded:
        raise SystemExit(f"{path} is not the recorded checkpoint")
    return SAC.load(path, device="cuda"), name, recorded


def run_conditions(env, conditions: dict, seeds, start, forward, goal, positive_goal, target, fences) -> dict:
    results = {}
    for name, condition in conditions.items():
        print(f"\n{name}", flush=True)
        rows = []
        for seed in seeds:
            if "waiting" in condition:
                row = baseline_episode(env, seed, condition["waiting"], start, forward, goal, positive_goal)
            else:
                row = run_episode(env, seed, condition, start, forward, goal, positive_goal, target, fences)
            rows.append(row)
            print(s4.report_row(name, row), flush=True)
        results[name] = {"summary": s4.summarize(rows), "rows": rows}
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
    ap.add_argument("--extraction-seeds", type=lambda s: [int(x) for x in s.split(",")], default=list(EXTRACTION_SEEDS),
                    help="for the smoke test only; the protocol's are 9300-9309")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    if args.mode == "policy" and args.run is None:
        raise SystemExit("policy mode needs a run folder")
    check_frozen()

    spec_path, operator_path, plan_path = STAGE12 / "hole_spec.json", STAGE12 / "stage1_operator.json", STAGE12 / "stage2_plan.json"
    spec = load_spec(spec_path)
    target, fences = spec_target(spec), spec_fences(spec)
    goal = s4.goal_from_operator(operator_path)
    positive_goal = (goal[0], [])
    forward = s4.forward_effects(operator_path)
    starts = {frozenset(row["state"]) for row in json.loads(plan_path.read_text())["seeds"]}
    if len(starts) != 1:
        raise SystemExit("the Stage 2 seeds measured different states; there is no single start")
    start = next(iter(starts))
    domain = pdm.domain()
    planned = hp.plan(domain, start, *goal)
    if list(planned.actions) != spec["plan"]:
        raise SystemExit("the plan differs from the one the skill was trained for; rerun Stage 2")

    env = make_scene()
    started = time.time()
    seeds = args.seeds or list(TEST_SEEDS)
    record: dict = {"mode": args.mode, "inputs": {"spec": str(spec_path), "spec_sha256": s4.sha256(spec_path),
                                                  "operator": str(operator_path), "plan": str(plan_path),
                                                  "frozen": str(FROZEN), "frozen_sha256": s4.sha256(FROZEN)},
                    "start": sorted(start), "goal": [str(l) for l in sorted(join(*goal))], "target": str(target),
                    "fences": [str(f) for f in sorted(fences)]}

    with pr.bound():
        if args.mode == "policy":
            model, name, digest = selected_model(args.run)
            policy = policy_for(model, target)
            record["inputs"].update(run=str(args.run), checkpoint=name, checkpoint_sha256=digest)
            wanted = args.conditions.split(",")
            conditions = {}
            if "full" in wanted:
                conditions["full"] = {"domain": domain, "plan_goal": goal, "max_delegated": 2,
                                      "learned": {target: policy}, "forward_again": True}
            if "positive_only" in wanted:
                conditions["positive_only"] = {"domain": domain, "plan_goal": positive_goal, "max_delegated": 2,
                                               "learned": {target: policy}}
            if "relearned" in wanted:
                print(f"modelling LEARNED[{target}] from its executions on scenes {args.extraction_seeds}")
                action, learned_record = learn_operator(env, policy, spec, start, domain, forward, args.extraction_seeds)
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
            conditions = {"unsupported": {"waiting": False}, "waiting_only": {"waiting": True}}
            record["conditions"] = run_conditions(env, conditions, seeds, start, forward, goal, positive_goal, target, fences)

    env.close()
    record["seeds"] = seeds
    record["minutes"] = round((time.time() - started) / 60, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    print(f"\nwrote {args.out} ({record['minutes']} min)")


if __name__ == "__main__":
    main()
