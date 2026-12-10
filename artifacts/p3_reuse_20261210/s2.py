"""P3 S2: the Drawer's learned grasp, unchanged, in a different task and plan (PLAN_S2.md §B).

Subcommands, run from the repository root with PYTHONNOUSERSITE=1:

  gate        B.2, scripted only, seeds 8500-8509: the forward (the cube into the drawer, the drawer
              pushed shut) and the scripted inverse (open, take the cube out, put it back)
              -> s2_gate.json
  stage1      B.3: the forward operator from 10 demonstrations (8510-8519), frozen extractor
              -> s2_stage1_operator.json
  stage2      B.3: the plans, with each policy's S1 operator unchanged, and without it
              -> s2_stage2_plan.json
  stage4      B.4, seeds 8600-8649, one condition per process:
              --policy k   learned SAC seed k, planned with its operator and no holes
              --scripted   the scripted reference, and the library alone
              -> s2_stage4_<condition>.json
  summarize   -> s2_stage4.json

Output files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import s1  # noqa: E402  (the policies, checked by SHA-256, and their extracted operators)

import inverse_skills.envs  # noqa: E402,F401
from inverse_skills.envs import drawer_cube_domain as cd  # noqa: E402
from inverse_skills.envs import drawer_cube_executive as cex  # noqa: E402
from inverse_skills.envs import drawer_cube_predicates as cp  # noqa: E402
from inverse_skills.envs import drawer_cube_primitives as cprim  # noqa: E402
from inverse_skills.envs import drawer_domain as dd  # noqa: E402
from inverse_skills.envs import drawer_primitives as dprim  # noqa: E402
from inverse_skills.envs import motion  # noqa: E402
from inverse_skills.logging.rollout import ForwardRollout  # noqa: E402
from inverse_skills.operators import hole_planner as hp  # noqa: E402
from inverse_skills.operators.extractor import OperatorExtractor  # noqa: E402
from inverse_skills.operators.literals import Literal, join, neg, pos, robustly_unmet  # noqa: E402
from inverse_skills.operators.stage1_checks import signed_summary, stage1_checks  # noqa: E402

torch.set_num_threads(1)

HERE = s1.HERE
GATE_SEEDS = tuple(range(8500, 8510))
STAGE1_SEEDS = tuple(range(8510, 8520))
TEST_SEEDS = tuple(range(8600, 8650))
OPERATOR = HERE / "s2_stage1_operator.json"
EXPECTED_GOAL = ({cd.OPEN, cd.CUBE_SRC}, {cd.CLOSED, cd.CUBE_IN, cd.STANDOFF, cd.GRASPED})
DESIGNED_EFFECTS = {pos(cd.CLOSED), neg(cd.OPEN), pos(cd.CUBE_IN), neg(cd.CUBE_SRC)}
CONTROLLERS = {"approach_handle": dprim.approach_handle, "pull_open": dprim.pull_open,
               "pick_from_src": cprim.pick_cube, "pick_from_drawer": cprim.pick_cube,
               "place_at_src": cprim.place_at_src, "place_in_drawer": cprim.place_in_drawer}
WITH_SCRIPTED_GRASP = {**CONTROLLERS, "grasp_handle": dprim.test_grasp}


class Monitor(gym.Wrapper):
    """Per control step: the step being run, and the cube's two scores."""

    def __init__(self, env):
        super().__init__(env)
        self.current, self.trace, self.counts, self.last_obs = "", [], {}, None

    def step(self, action):
        out = self.env.step(action)
        obs = out[0]
        self.last_obs = obs
        self.counts[self.current] = self.counts.get(self.current, 0) + 1
        scene = cprim.obs_to_scene(obs)
        registry = cp.registry()
        self.trace.append((self.current, float(registry.get(cd.CUBE_IN).evaluate(scene).score),
                           float(registry.get(cd.CUBE_SRC).evaluate(scene).score)))
        return out


def make_env() -> Monitor:
    return Monitor(cprim.make_env())


def reset(env, seed: int):
    obs = motion.reset(env, seed, options={"opening": None})
    env.current, env.trace, env.counts = "forward", [], {}
    return obs


def write(path: Path, record: dict) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists; never overwritten")
    path.write_text(json.dumps(record, indent=2))
    print(f"wrote {path}")


# -- gate -------------------------------------------------------------------------------------------------

def gate(args) -> None:
    out = HERE / "s2_gate.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    env = make_env()
    rows = []
    for seed in GATE_SEEDS:
        obs = reset(env, seed)
        row = {"seed": seed, "start_opening_mm": round(dprim.opening(obs) * 1000, 1)}
        obs = cprim.forward_stash(env, obs)
        s = cex.scores(obs)
        row["forward_scores"] = {k: round(v, 3) for k, v in s.items()}
        row["forward_ok"] = bool(s[cd.CLOSED] >= 0.8 and s[cd.CUBE_IN] >= 0.8 and s[cd.CUBE_SRC] <= 0.2)
        row["after_forward_opening_mm"] = round(dprim.opening(obs) * 1000, 1)
        steps = []
        for name, motion_fn in (("approach_handle", dprim.approach_handle), ("grasp (scripted)", dprim.test_grasp),
                                ("pull_open", dprim.pull_open), ("pick_from_drawer", cprim.pick_cube),
                                ("place_at_src", cprim.place_at_src)):
            env.current = name
            obs = motion_fn(env, obs)
            s = cex.scores(obs)
            steps.append({"step": name, "opening_mm": round(dprim.opening(obs) * 1000, 1),
                          "cube": [round(float(x), 4) for x in cprim.cube_pos(obs)],
                          "scores": {k: round(v, 3) for k, v in s.items()}})
        final = cex.scores(obs)
        unmet = [str(l) for l in robustly_unmet(join(*EXPECTED_GOAL), final)]
        row.update(steps=steps, inverse_goal_met=not unmet, goal_unmet=unmet)
        in_drawer_until_pick = [c for name, c, _ in env.trace if name in ("approach_handle", "grasp (scripted)", "pull_open")]
        row["in_drawer_min_before_pick"] = round(min(in_drawer_until_pick), 3) if in_drawer_until_pick else None
        rows.append(row)
        print(f"seed {seed}: forward {row['forward_ok']} (closed {row['forward_scores'][cd.CLOSED]}, "
              f"in drawer {row['forward_scores'][cd.CUBE_IN]}); inverse goal {row['inverse_goal_met']} {unmet}; "
              f"in_drawer min before pick {row['in_drawer_min_before_pick']}", flush=True)
    env.close()
    passed = all(r["forward_ok"] for r in rows) and all(r["inverse_goal_met"] for r in rows)
    print("GATE:", "PASS" if passed else "FAIL",
          f"(forward {sum(r['forward_ok'] for r in rows)}/{len(rows)}, inverse {sum(r['inverse_goal_met'] for r in rows)}/{len(rows)})")
    write(out, {"seeds": list(GATE_SEEDS), "passed": passed, "rows": rows})


# -- stage 1 ------------------------------------------------------------------------------------------------

def stage1(args) -> None:
    env = make_env()
    rollouts = []
    for seed in STAGE1_SEEDS:
        obs = reset(env, seed)
        start = cprim.obs_to_scene(obs)
        obs = cprim.forward_stash(env, obs)
        rollouts.append(ForwardRollout(skill_name="stash", demo_id=f"demo_{seed}",
                                       scenes=[start, cprim.obs_to_scene(obs, timestep=1)]))
    env.close()
    registry = cp.registry()
    result = OperatorExtractor(registry).extract("stash", rollouts)
    summary = signed_summary(result.operator)
    checks = stage1_checks(result.operator, DESIGNED_EFFECTS, set(registry.robot_relative_keys()))
    goal = ({t["key"] for t in result.operator.to_dict()["inverse_target_terms"] if t["polarity"] == "positive"},
            {t["key"] for t in result.operator.to_dict()["inverse_target_terms"] if t["polarity"] == "negative"})
    checks["goal_as_expected"] = goal == EXPECTED_GOAL
    print("Pre:", summary["preconditions"]); print("Eff:", summary["effects"])
    print("goal:", summary["restoration_goal"]); print("checks:", checks)
    write(OPERATOR, {"seeds": list(STAGE1_SEEDS), "operator": result.operator.to_dict(), "signed": summary,
                     "scores": result.scores, "checks": checks})


def goal_and_forward():
    operator = json.loads(OPERATOR.read_text())["operator"]
    goal = ({t["key"] for t in operator["inverse_target_terms"] if t["polarity"] == "positive"},
            {t["key"] for t in operator["inverse_target_terms"] if t["polarity"] == "negative"})
    forward = join((t["key"] for t in operator["add_effects"]), (t["key"] for t in operator["delete_effects"]))
    return goal, forward


# -- stage 2 ------------------------------------------------------------------------------------------------

def stage2(args) -> None:
    goal, _ = goal_and_forward()
    start = frozenset({cd.CLOSED, cd.CUBE_IN})
    record = {"start": sorted(start), "goal": {"true": sorted(goal[0]), "false": sorted(goal[1])}, "policies": {}}
    for k in range(4):
        learned = s1.learned_action_of(k)
        result = hp.plan(cd.domain(extra_actions=[learned]), start, *goal, max_delegated=0)
        record["policies"][str(k)] = {"plan": list(result.actions) if result else None}
        print(f"SAC {k}: {record['policies'][str(k)]['plan']}")
    library = cd.domain()
    holed = hp.plan(library, start, *goal)
    spec = hp.hole_spec(library, start, holed, *goal) if holed else None
    record["library_with_holes"] = {"plan": list(holed.actions) if holed else None,
                                    "fences": None if spec is None else {"true": spec["preserve"], "false": spec["preserve_absent"]},
                                    "handoff_conditions": None if spec is None else spec["handoff_conditions"]}
    alone = hp.plan(library, start, *goal, max_delegated=0)
    record["library_only"] = {"plan": list(alone.actions) if alone else None}
    print("library with holes:", record["library_with_holes"]); print("library only:", record["library_only"])
    write(HERE / "s2_stage2_plan.json", record)


# -- stage 4 ------------------------------------------------------------------------------------------------

def episode(env, seed: int, domain, controllers, learned, goal, forward, max_delegated: int) -> dict:
    obs = reset(env, seed)
    obs = cprim.forward_stash(env, obs)
    measured = cex.scores(obs)
    state = hp.symbolic_state(measured)
    row = {"seed": seed, "measured_state": sorted(state), "forward_scores": {k: round(v, 3) for k, v in measured.items()},
           "forward_effects_unmet": [str(l) for l in robustly_unmet(forward, measured)], "ok": False, "steps": []}
    if row["forward_effects_unmet"]:
        row["stopped"] = "the forward's effects were not measured: nothing to invert"
        return row
    env.trace = []
    result = hp.plan(domain, state, *goal, max_delegated=max_delegated)
    row["plan"] = list(result.actions) if result else None
    if not result:
        row["stopped"] = "no plan"
        return row
    steps = list(result.steps)
    learned_step = next((s.name for s in steps if s.learned_for is not None or s.name.startswith("grasp_handle")), None)
    handoff = {}

    def on_action(name: str, attempt: int) -> None:
        env.current = name
        if name == learned_step and attempt == 1:
            s = cex.scores(env.last_obs)
            handoff.update(scores={k: round(v, 4) for k, v in s.items()}, state=sorted(hp.symbolic_state(s)))

    obs, report = cex.execute_plan(env, obs, steps, domain, goal, controllers, learned, on_action=on_action)
    row.update(report.to_dict())
    for step in row["steps"]:
        step["control_steps"] = env.counts.get(step["action"], 0)
    grasp = next((s for s in row["steps"] if s["action"] == learned_step), None)
    row["handoff"] = handoff or None
    row["grasp"] = None if grasp is None else {"precondition_met": grasp["attempts"] > 0, "attempts": grasp["attempts"],
                                               "ok": grasp["ok"], "first_attempt_ok": grasp["ok"] and grasp["attempts"] == 1,
                                               "control_steps": grasp["control_steps"], "detail": grasp["detail"]}
    # preservation of the cube in the drawer: every control step from the forward's end to the pick
    before_pick = []
    for name, in_drawer, _ in env.trace:
        if name.startswith("pick_from_drawer"):
            break
        before_pick.append(in_drawer)
    row["cube_in_drawer_until_pick"] = {"control_steps": len(before_pick),
                                        "min_score": round(min(before_pick), 4) if before_pick else None,
                                        "ever_below_robust": bool(before_pick and min(before_pick) < 0.8),
                                        "reached_pick": any(n.startswith("pick_from_drawer") for n, _, _ in env.trace)}
    row["final_cube_at_src"] = round(report.final_scores.get(cd.CUBE_SRC, float("nan")), 4)
    return row


def stage4(args) -> None:
    condition = "scripted" if args.scripted else f"learned_seed{args.policy}"
    out = HERE / f"s2_stage4_{condition}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    goal, forward = goal_and_forward()
    env = make_env()
    record = {"condition": condition, "seeds": list(TEST_SEEDS), "goal": {"true": sorted(goal[0]), "false": sorted(goal[1])}}
    if args.scripted:
        domain = cd.domain(extra_actions=[dd.scripted_grasp()])
        record["rows"] = [episode(env, s, domain, WITH_SCRIPTED_GRASP, {}, goal, forward, 2) for s in TEST_SEEDS]
        library = cd.domain()
        record["library_only"] = [{"seed": r["seed"], "plan": (list(p.actions) if (p := hp.plan(library, frozenset(r["measured_state"]), *goal, max_delegated=0)) else None)}
                                  for r in record["rows"]]
    else:
        policy = s1.load_policies()[args.policy]
        learned = s1.learned_action_of(args.policy)
        domain = cd.domain(extra_actions=[learned])
        record["learned_action"] = learned.to_dict()
        record["rows"] = [episode(env, s, domain, CONTROLLERS, {learned.learned_for: policy}, goal, forward, 0)
                          for s in TEST_SEEDS]
    env.close()
    rows = record["rows"]
    print(f"{condition}: restored {sum(bool(r['ok']) for r in rows)}/{len(rows)}; forward "
          f"{sum(not r['forward_effects_unmet'] for r in rows)}; cube left the drawer early "
          f"{sum(bool(r.get('cube_in_drawer_until_pick', {}).get('ever_below_robust')) for r in rows)}", flush=True)
    write(out, record)


def summarize(args) -> None:
    out = HERE / "s2_stage4.json"
    summary = {}
    for condition in ["scripted"] + [f"learned_seed{k}" for k in range(4)]:
        data = json.loads((HERE / f"s2_stage4_{condition}.json").read_text())
        rows = data["rows"]
        fwd = [r for r in rows if not r["forward_effects_unmet"]]
        failures = sorted({r.get("stopped") or next((f"{s['action']}: {s['detail']}" for s in r["steps"] if not s["ok"]), "goal not met: " + ", ".join(r.get("goal_unmet", [])))
                           for r in fwd if not r["ok"]})
        cube = [r["cube_in_drawer_until_pick"] for r in fwd if r.get("cube_in_drawer_until_pick")]
        grasp = [r["grasp"] for r in fwd if r.get("grasp")]
        summary[condition] = {
            "scenes": len(rows), "forward_measured": len(fwd),
            "plans": sorted({" -> ".join(r["plan"]) for r in fwd if r.get("plan")}),
            "restored": sum(bool(r["ok"]) for r in fwd),
            "goal_met_boolean": sum(bool(r.get("goal_met_boolean")) for r in fwd),
            "grasp_precondition_met": sum(g["precondition_met"] for g in grasp),
            "grasp_first_attempt": sum(g["first_attempt_ok"] for g in grasp),
            "grasp_steps": sorted(g["control_steps"] for g in grasp if g["ok"]),
            "cube_left_drawer_before_pick": sum(c["ever_below_robust"] for c in cube),
            "cube_in_drawer_min_score_before_pick": min((c["min_score"] for c in cube if c["min_score"] is not None), default=None),
            "model_vs_world_differences": sum(bool(s["divergence"]) for r in fwd for s in r["steps"]),
            "divergent_atoms": sorted({a for r in fwd for s in r["steps"] for a in s["divergence"]}),
            "failures": failures,
        }
        if condition == "scripted":
            summary["library_only"] = {"plans_found": sum(bool(x["plan"]) for x in data["library_only"]), "of": len(data["library_only"])}
        print(condition, summary[condition])
    write(out, summary)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("gate", "stage1", "stage2", "summarize"):
        sub.add_parser(name)
    t = sub.add_parser("stage4")
    t.add_argument("--policy", type=int)
    t.add_argument("--scripted", action="store_true")
    args = ap.parse_args()
    if args.command == "stage4" and (args.policy is None) == (not args.scripted):
        sys.exit("stage4 needs exactly one of --policy k or --scripted")
    {"gate": gate, "stage1": stage1, "stage2": stage2, "stage4": stage4, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
