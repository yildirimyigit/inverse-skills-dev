"""Feasibility study 1, StowCube, physical part (2026-12-09). No training.

  --part refused   The refused hole in_region(cube_a,src_a) against the chosen clear_of_walls(cube_a),
                   each filled by the same scripted reference controllers. A controller acts
                   only through the learned skill's interface (`stow_skill_io`: the 4-D observation,
                   the 2-D stroke-and-press action) and is run by the unchanged Stage 4 executive,
                   which stops it when the target robustly holds, after 40 steps per attempt and
                   3 attempts. The whole plan runs, prefix and suffix, and the complete signed goal
                   is judged robustly, as in Stage 4.

                   The refused plan is the planner's own cheapest plan for the refused hole set
                   that shares the chosen plan's prefix and suffix, so the two learning problems
                   differ only in the target literal: same registry, same domain object, same
                   reward function, fences derived by the same rule (checked below, not assumed).

  --part reuse     A different forward task, "stow A only" (B is never touched). Its operator
                   is extracted by the frozen extractor from its own demonstrations, the goal is
                   G = Pre of that operator, and every episode is planned from its measured state
                   with the Round 2 learned operator in the library and no holes (k = 0). The Round 2
                   policy runs unchanged: nothing is retrained.

Run from the repository root:
  PYTHONNOUSERSITE=1 python artifacts/feasibility_20261209/stow/physical.py --part refused
  PYTHONNOUSERSITE=1 python artifacts/feasibility_20261209/stow/physical.py --part reuse
Seeds 9000-9299 are unused by every earlier record (round2 seed audit).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
import stow_stage4_execute as s4  # noqa: E402  (the Stage 4 helpers, unchanged)

from inverse_skills.envs import stow_cube as geo  # noqa: E402
from inverse_skills.envs import stow_domain as sd  # noqa: E402
from inverse_skills.envs import stow_executive as ex_exec  # noqa: E402
from inverse_skills.envs import stow_predicates as sp  # noqa: E402
from inverse_skills.envs import stow_primitives as prim  # noqa: E402
from inverse_skills.logging.rollout import ForwardRollout  # noqa: E402
from inverse_skills.operators import exact_hole_planner as ex  # noqa: E402
from inverse_skills.operators import hole_planner as hp  # noqa: E402
from inverse_skills.operators.extractor import OperatorExtractor  # noqa: E402
from inverse_skills.operators.hole_planner import Action  # noqa: E402
from inverse_skills.operators.literals import join, pos, satisfied  # noqa: E402

torch.set_num_threads(1)
HERE = Path(__file__).parent
OPERATOR = Path("artifacts/signed_literals_20261111/E1_stage1/stow_stage1_operator.json")
STAGE2 = Path("artifacts/signed_literals_20261111/E2_stage2/stow_stage2_plan.json")
LEARNED = Path("artifacts/round2_20261112/R2_stage4/stow_learned_operator.json")
CHECKPOINT = Path("artifacts/round2_20261112/R1_training/stow/1794476593/sac_hole_best")
REFUSED = pos("in_region(cube_a,src_a)")


class Scripted:
    """A reference controller with a policy's interface: `predict(observation)` -> 2-D action.

    It reads only what a learned policy reads. observation[0] is the target's signed margin over
    its temperature (positive once the target holds). It strokes along -x at `stroke` and presses
    at `press`; with `slow_below`, it drops to `slow_stroke` once observation[0] rises above
    -slow_below, to stop inside a narrow region instead of crossing it."""

    def __init__(self, stroke: float, press: float, slow_below: float | None = None, slow_stroke: float = 0.3):
        self.stroke, self.press, self.slow_below, self.slow_stroke = stroke, press, slow_below, slow_stroke

    def predict(self, observation, deterministic=True):
        stroke = self.stroke
        if self.slow_below is not None and observation[0] > -self.slow_below:
            stroke = self.slow_stroke
        return np.array([-stroke, -self.press], dtype=np.float32), None

    def to_dict(self):
        return vars(self)


# (name, controller). "stage0" is the Stage 0 drag primitive's own command (stroke 0.2, press 0.05)
# written in the interface's units (ACTION_STROKE 0.3, ACTION_PRESS 0.15).
CONTROLLERS = {
    "stage0": Scripted(0.2 / 0.3, 0.05 / 0.15),
    "full_stroke": Scripted(1.0, 0.05 / 0.15),
    "full_stroke_hard_press": Scripted(1.0, 0.67),
    "full_then_slow": Scripted(1.0, 0.05 / 0.15, slow_below=3.0, slow_stroke=0.3),
}


def names(steps) -> list[str]:
    return [s.name for s in steps]


def plans(domain, start, goal_pos, goal_neg):
    """The chosen plan, and the refused hole's plan sharing its prefix and suffix, with specs."""
    goal = join(goal_pos, goal_neg)
    chosen = hp.plan(domain, start, goal_pos, goal_neg)
    i = chosen.hole_indices[0]
    hole_sets = ex._HoleSets(domain, start, goal, 2)
    assert not hole_sets.admissible(frozenset({REFUSED})) and hole_sets.minimal(frozenset({REFUSED}))
    cost, tied, expanded = ex._cheapest_plans(domain, start, lambda s: satisfied(goal, s),
                                              hole_sets.holes([REFUSED]))
    same_skeleton = [p for p in tied if names(p[:i]) == list(chosen.actions[:i])
                     and names(p[i + 1:]) == list(chosen.actions[i + 1:])]
    assert len(same_skeleton) == 1, [names(p) for p in tied]
    steps = same_skeleton[0]
    refused = ex.ExactPlanResult(
        actions=tuple(names(steps)), steps=steps, delegated=(REFUSED,), collateral=cost[0],
        hole_literals=ex._literals_the_holes_change(domain, start, steps), hole_indices=(i,),
        expanded=expanded, candidates=tuple(sorted(hole_sets.candidates)),
        hole_contexts=(ex._hole_context(domain, start, steps, i, goal),), no_context=hole_sets.no_context())
    specs = {"chosen": hp.hole_spec(domain, start, chosen, goal_pos, goal_neg),
             "refused": hp.hole_spec(domain, start, refused, goal_pos, goal_neg)}
    differs = sorted(k for k in specs["chosen"] if specs["chosen"][k] != specs["refused"][k])
    isolation = {
        "spec_keys_that_differ": differs,
        "fences_equal": specs["chosen"]["fences"] == specs["refused"]["fences"],
        "prefix_equal": specs["chosen"]["prefix"] == specs["refused"]["prefix"],
        "suffix_equal": specs["chosen"]["suffix"] == specs["refused"]["suffix"],
        "start_equal": (specs["chosen"]["start"], specs["chosen"]["start_absent"])
                       == (specs["refused"]["start"], specs["refused"]["start_absent"]),
        "registry": sorted(sp.registry().keys()),
        "reward": "restoration.hole_reward(target, fences, scores) for both (stow_hole_env._reward)",
        "tied_plans_for_refused_set": [names(p) for p in tied],
    }
    return {"chosen": list(chosen.steps), "refused": list(steps)}, specs, isolation


def run_episode(env, seed, steps, domain, goal, start, forward, policy, target):
    obs, regions, rerolls = s4.stowed(env, seed, start, forward)
    trace = []

    def on_step(o):
        a = prim.cube_pos(o, "cube_a")
        trace.append([float(a[0]), float(a[1])])

    src = prim.src_pos(obs, "cube_a")
    t0 = time.time()
    obs, report = ex_exec.execute_plan(env, obs, steps, regions=regions, goal=goal, domain=domain,
                                       learned={target: policy}, on_step=on_step)
    hole = next((s for s in report.steps if s.action.startswith(("HOLE", "LEARNED"))), None)
    return {
        "seed": seed, "forward_rerolls": rerolls, "goal_met": report.goal_met,
        "goal_met_boolean": report.goal_met_boolean, "goal_unmet": report.goal_unmet,
        "failed_at": next((f"{s.action}: {s.detail}" for s in report.steps if not s.ok), None),
        "learned_step": None if hole is None else {"ok": hole.ok, "attempts": hole.attempts, "detail": hole.detail,
                                                   "fences_broken": hole.fences_broken,
                                                   "env_steps": len(trace)},
        "a_src_xy": [float(src[0]), float(src[1])],
        "a_trace_every_5": trace[::5] + trace[-1:],
        "a_err_mm": report.cube_a_err_mm, "b_err_mm": report.cube_b_err_mm,
        "steps": [s.action for s in report.steps], "seconds": round(time.time() - t0, 1),
    }


def summarize(rows):
    hole_rows = [r["learned_step"] for r in rows if r["learned_step"] is not None]
    return {"episodes": len(rows),
            "goal_met": sum(r["goal_met"] for r in rows),
            "goal_met_boolean": sum(r["goal_met_boolean"] for r in rows),
            "target_in_first_attempt": sum(h["ok"] and h["attempts"] == 1 for h in hole_rows),
            "target_within_3_attempts": sum(h["ok"] for h in hole_rows),
            "fence_breaks": sum(bool(h["fences_broken"]) for h in hole_rows),
            "median_env_steps": float(np.median([h["env_steps"] for h in hole_rows])) if hole_rows else None}


def part_refused(args):
    goal = sd.goal_from_operator(OPERATOR)
    start = frozenset(json.loads(STAGE2.read_text())["seeds"][0]["state"])
    forward = s4.forward_effects(OPERATOR)
    domain = sd.domain()
    steps, specs, isolation = plans(domain, start, *goal)
    print("isolation:", json.dumps({k: v for k, v in isolation.items() if k != "tied_plans_for_refused_set"}))
    for k in ("chosen", "refused"):
        print(f"  {k}: {' -> '.join(names(steps[k]))}")
    spec_path = HERE / "refused_hole_spec.json"
    if not spec_path.exists():
        spec_path.write_text(json.dumps(specs["refused"], indent=2))
    env = prim.make_env()
    results = {}
    for cname in args.controllers:
        for which in ("chosen", "refused"):
            target = steps[which][specs[which]["hole_index"]].hole_for
            rows = []
            for seed in args.seeds:
                rows.append(run_episode(env, seed, steps[which], domain, goal, start, forward,
                                        CONTROLLERS[cname], target))
                r = rows[-1]
                print(f"  {cname:22s} {which:8s} seed {seed}: goal {'MET' if r['goal_met'] else 'no '} "
                      f"hole {r['learned_step']} fail {r['failed_at']}  ({r['seconds']}s)", flush=True)
            results[f"{cname}/{which}"] = {"summary": summarize(rows), "rows": rows}
            print(f"== {cname}/{which}: {results[f'{cname}/{which}']['summary']}", flush=True)
    env.close()
    return {"isolation": isolation, "specs": specs,
            "controllers": {k: CONTROLLERS[k].to_dict() for k in args.controllers}, "results": results}


# ── reuse: a different forward task ─────────────────────────────────────────

def forward_a_only(env, obs):
    """Push A into the pocket and leave B where it is; lift and open, as forward_stow ends."""
    obs = prim._push_along_x(env, obs, "cube_a", geo.POCKET_A_XY[0], n_steps=40)
    return prim.step_in_place(env, obs, 8, gripper_cmd=1.0)


def part_reuse(args):
    from stable_baselines3 import SAC
    env = prim.make_env()
    registry = sp.registry()
    rollouts = []
    for seed in args.extraction_seeds:
        obs = prim.reset(env, seed)
        regions = prim.regions(obs)
        before = prim.obs_to_scene(obs, regions)
        obs = forward_a_only(env, obs)
        rollouts.append(ForwardRollout(skill_name="stow_a", demo_id=f"demo_{seed}",
                                       scenes=[before, prim.obs_to_scene(obs, regions, timestep=1)]))
    extracted = OperatorExtractor(registry).extract("stow_a", rollouts)
    op_path = HERE / "stow_a_only_operator.json"
    if not op_path.exists():
        op_path.write_text(json.dumps({"seeds": list(args.extraction_seeds), "operator": extracted.operator.to_dict(),
                                       "scores": extracted.scores}, indent=2, default=str))
    goal = sd.goal_from_operator(op_path)
    forward = s4.forward_effects(op_path)
    print("stow A only: G =", sorted(map(str, join(*goal))))
    print("            effects =", sorted(map(str, forward)))
    round2_goal = sd.goal_from_operator(OPERATOR)
    learned = Action.from_dict(json.loads(LEARNED.read_text())["action"])
    domain = sd.domain(extra_actions=[learned])
    model = SAC.load(CHECKPOINT, device="cuda")
    target = learned.learned_for

    rows = []
    for seed in args.seeds:
        for attempt in range(5):        # the forward skill re-rolled when it did not happen, as Stage 4 does
            obs = prim.reset(env, seed + attempt * 10_000)
            regions = prim.regions(obs)
            obs = forward_a_only(env, obs)
            scores = s4.measured_scores(obs, regions)
            if not [l for l in forward if not l.robustly_holds(scores[l.atom])]:
                break
        state = hp.symbolic_state(scores)
        episode_plan = hp.plan(domain, state, *goal, max_delegated=0)
        steps = list(episode_plan.steps) if episode_plan else []
        trace = []
        obs, report = ex_exec.execute_plan(env, obs, steps, regions=regions, goal=goal, domain=domain,
                                           learned={target: model},
                                           on_step=lambda o: trace.append(float(prim.cube_pos(o, "cube_a")[0])))
        hole = next((s for s in report.steps if s.action.startswith("LEARNED")), None)
        rows.append({"seed": seed, "forward_rerolls": attempt, "measured_state": sorted(state),
                     "plan": names(steps), "goal_met": report.goal_met, "goal_met_boolean": report.goal_met_boolean,
                     "goal_unmet": report.goal_unmet,
                     "failed_at": next((f"{s.action}: {s.detail}" for s in report.steps if not s.ok), None),
                     "learned_step": None if hole is None else {"ok": hole.ok, "attempts": hole.attempts,
                                                                "detail": hole.detail, "fences_broken": hole.fences_broken,
                                                                "env_steps": len(trace)},
                     "a_err_mm": report.cube_a_err_mm, "b_err_mm": report.cube_b_err_mm})
        r = rows[-1]
        print(f"  seed {seed}: {' -> '.join(r['plan']) or 'NO PLAN'}\n     goal {'MET' if r['goal_met'] else 'no'} "
              f"(Boolean {r['goal_met_boolean']}), learned {r['learned_step']}, fail {r['failed_at']}", flush=True)
    env.close()
    return {"extraction_seeds": list(args.extraction_seeds), "goal": sorted(map(str, join(*goal))),
            "goal_equals_round2_goal": join(*goal) == join(*round2_goal),
            "forward_effects": sorted(map(str, forward)), "learned_action": learned.to_dict(),
            "summary": summarize(rows), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("refused", "reuse"), required=True)
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--controllers", type=lambda s: s.split(","), default=list(CONTROLLERS))
    ap.add_argument("--extraction-seeds", type=lambda s: [int(x) for x in s.split(",")],
                    default=list(range(9000, 9010)))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = HERE / f"physical_{args.part}{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; saved results are never overwritten (use --tag)")
    if args.seeds is None:
        args.seeds = list(range(9200, 9220)) if args.part == "refused" else list(range(9100, 9120))
    result = part_refused(args) if args.part == "refused" else part_reuse(args)
    out.write_text(json.dumps({"args": {k: v for k, v in vars(args).items()}, **result}, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
