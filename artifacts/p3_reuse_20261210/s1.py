"""P3 S1: the Drawer grasp policies, unchanged, at translated cabinet positions (PLAN.md).

Subcommands, run from the repository root with PYTHONNOUSERSITE=1:

  check       the translation moves the handle by exactly (dx, dy); and at (0, 0), this script's
              episodes reproduce Round 2's Drawer Stage 4 rows (seeds 2000-2019, 4 policies)
              -> checks.json
  calibrate   step 1: the scripted pipeline on the 35-offset grid, seeds 8000-8004
              -> calibration.json (the workspace: offsets restored 5 of 5)
  extract     step 2: each policy's learned operator from 10 executions at (0, 0), seeds 8100-8109
              -> learned_operators.json
  test        step 3: on every workspace offset, seeds 8200-8219, one condition per process:
              --policy k   (a) learned SAC seed k through the executive, plan with no holes, and
                           (b) the open-loop replay of policy k's actions at (0, 0)
              --scripted   (c) the scripted reference
              -> s1_test_<condition>.json
  summarize   the three levels of PLAN §6 per offset -> s1_summary.json

Nothing in the Drawer code, the planner, the extractor or the policies changes. Output files are
never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from mani_skill.utils.structs.pose import Pose

from inverse_skills.envs import drawer_domain as dd
from inverse_skills.envs import drawer_executive as ex
from inverse_skills.envs import drawer_predicates as dp
from inverse_skills.envs import drawer_primitives as prim
from inverse_skills.envs import drawer_skill_io as skill_io
from inverse_skills.envs.motion import step_in_place
from inverse_skills.logging.rollout import ForwardRollout
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.extractor import OperatorExtractor
from inverse_skills.operators.handoff import (Prepared, collect_demonstrations, handoff_conditions,
                                              summarize_attempts)
from inverse_skills.operators.hole_planner import Action, spec_target
from inverse_skills.operators.literals import Literal, join, neg, pos, robustly_unmet

torch.set_num_threads(1)

HERE = Path("artifacts/p3_reuse_20261210")
OPERATOR = Path("artifacts/signed_literals_20261111/E1_stage1/drawer_stage1_operator.json")
SPEC = Path("artifacts/signed_literals_20261111/E2_stage2/drawer_hole_spec.json")
POLICIES = Path("artifacts/round2_20261112/R1_training/drawer")
ROUND2_STAGE4 = Path("artifacts/round2_20261112/R2_stage4/drawer_stage4.json")

CALIBRATION_SEEDS = tuple(range(8000, 8005))
EXTRACTION_SEEDS = tuple(range(8100, 8110))
TEST_SEEDS = tuple(range(8200, 8220))
GRID_X = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)
GRID_Y = (-0.20, -0.10, 0.0, 0.10, 0.20)
ZERO = (0.0, 0.0)

LIBRARY = {"approach_handle": prim.approach_handle, "pull_open": prim.pull_open}
LIBRARY_WITH_SCRIPTED_GRASP = {**LIBRARY, "grasp_handle": prim.test_grasp}
GRASPED = "handle_grasped(drawer)"


# -- the scene ------------------------------------------------------------------------------------------

class Recorder(gym.Wrapper):
    """Counts control steps under the plan step being run, keeps the last observation, and records
    the commands sent while a learned step runs (for the open-loop replay)."""

    def __init__(self, env):
        super().__init__(env)
        self.current, self.counts, self.actions, self.last_obs = "", {}, [], None

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self.last_obs = out[0]
        return out

    def step(self, action):
        self.counts[self.current] = self.counts.get(self.current, 0) + 1
        if self.current.startswith("LEARNED["):
            self.actions.append(np.asarray(action, dtype=np.float64).tolist())
        out = self.env.step(action)
        self.last_obs = out[0]
        return out


def make_env() -> Recorder:
    return Recorder(prim.make_env())


def reset_translated(env, seed: int, offset) -> dict:
    """motion.reset (reconfigure, then 2 steps with the gripper open), with the cabinet moved by
    `offset` = (dx, dy) after the scene's own placement."""
    obs, _ = env.reset(seed=seed, options={"reconfigure": True, "opening": None})
    cabinet = env.unwrapped.cabinet
    p = cabinet.pose.p.clone()
    p[:, 0] += float(offset[0])
    p[:, 1] += float(offset[1])
    cabinet.set_pose(Pose.create_from_pq(p=p, q=cabinet.pose.q.clone()))
    obs = step_in_place(env, obs, 2, gripper_cmd=1.0)
    env.current, env.counts, env.actions = "forward", {}, []     # counting starts with the forward skill
    return obs


def scores(obs) -> dict[str, float]:
    return ex.scores(obs, dp.registry())


def at_handoff(obs) -> dict:
    """What PLAN §5 records at the moment the grasp starts."""
    s = scores(obs)
    grasped = dp.registry().get(GRASPED)
    return {"state": sorted(hp.symbolic_state(s)), "scores": {k: round(v, 4) for k, v in s.items()},
            "observation": [round(float(x), 5) for x in skill_io.observe(obs, grasped)],
            "qpos": [round(float(x), 5) for x in obs["agent"]["qpos"].squeeze()[:7].cpu().numpy()],
            "tcp": [round(float(x), 5) for x in prim.tcp_pos(obs)],
            "grasp_point": [round(float(x), 5) for x in prim.grasp_point(obs)],
            "tilt_deg": round(prim.tilt_deg(obs), 2)}


def inputs():
    forward = join((t["key"] for t in json.loads(OPERATOR.read_text())["operator"]["add_effects"]),
                   (t["key"] for t in json.loads(OPERATOR.read_text())["operator"]["delete_effects"]))
    goal = dd.goal_from_operator(OPERATOR)
    spec = json.loads(SPEC.read_text())
    return forward, goal, spec


def load_policies() -> dict[int, object]:
    """The four Round 2 grasp policies, each checked against its recorded SHA-256."""
    manifest = json.loads((POLICIES / "checkpoints.json").read_text())
    policies = {}
    for run, entry in manifest["runs"].items():
        path = POLICIES / run / entry["selected"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["files"][entry["selected"]]["sha256"]:
            raise SystemExit(f"{path} is not the recorded checkpoint")
        policies[entry["sac_seed"]] = SAC.load(path.with_suffix(""), device="cpu")
    return policies


# -- one episode through the executive ------------------------------------------------------------------

def plan_episode(env, seed: int, offset, domain, controllers, learned, goal, forward,
                 max_delegated: int = 2) -> dict:
    """Reset (translated), the forward push_close, plan from the measured state, execute the plan.
    The step that establishes handle_grasped is the grasp step; the state at its first attempt is
    the handoff."""
    obs = reset_translated(env, seed, offset)
    row = {"seed": seed, "offset": list(offset), "start_opening_mm": round(prim.opening(obs) * 1000, 1)}
    obs = prim.push_close(env, obs)
    measured = scores(obs)
    state = hp.symbolic_state(measured)
    row.update(after_forward_opening_mm=round(prim.opening(obs) * 1000, 1), measured_state=sorted(state),
               forward_effects_unmet=[str(l) for l in robustly_unmet(forward, measured)],
               forward_control_steps=env.counts.get("forward", 0), ok=False, goal_met=False, steps=[])
    if row["forward_effects_unmet"]:
        row["stopped"] = "the forward skill's effects were not measured: nothing to invert"
        return row
    result = hp.plan(domain, state, *goal, max_delegated=max_delegated)
    row["plan"] = list(result.actions) if result else None
    if not result:
        row["stopped"] = "no plan"
        return row
    steps = list(result.steps)
    grasp_step = next((s.name for s in steps if Literal(GRASPED, True) in s.effect_literals), None)
    row["grasp_step"] = grasp_step
    handoff = {}

    def on_action(name: str, attempt: int) -> None:
        env.current = name
        if name == grasp_step and attempt == 1:
            handoff.update(at_handoff(env.last_obs))
            env.actions = []

    obs, report = ex.execute_plan(env, obs, steps, domain, goal, controllers, learned, on_action=on_action)
    row.update(report.to_dict())
    for step in row["steps"]:
        step["control_steps"] = env.counts.get(step["action"], 0)
    grasp = next((s for s in row["steps"] if s["action"] == grasp_step), None)
    row["handoff"] = handoff or None
    row["grasp"] = None if grasp is None else {
        "reached": True, "precondition_met": grasp["attempts"] > 0, "attempts": grasp["attempts"],
        "ok": grasp["ok"], "first_attempt_ok": grasp["ok"] and grasp["attempts"] == 1,
        "control_steps": grasp["control_steps"], "detail": grasp["detail"]}
    row["learned_actions"] = list(env.actions) if learned else None
    row["inverse_control_steps"] = sum(n for name, n in env.counts.items() if name != "forward")
    return row


# -- check ------------------------------------------------------------------------------------------------

def check(args) -> None:
    out = HERE / "checks.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    forward, goal, spec = inputs()
    env = make_env()
    moved = []
    for offset in ((0.15, -0.20), (-0.15, 0.20), (0.05, 0.10)):
        base = reset_translated(env, 8000, ZERO)
        shifted = reset_translated(env, 8000, offset)
        moved.append({"offset": list(offset),
                      "grasp_point_moved": (prim.grasp_point(shifted) - prim.grasp_point(base)).round(7).tolist(),
                      "opening_change_mm": round(1000 * (prim.opening(shifted) - prim.opening(base)), 4)})
    translation_ok = all(np.allclose(m["grasp_point_moved"][:2], m["offset"], atol=1e-5)
                         and abs(m["grasp_point_moved"][2]) < 1e-5 and abs(m["opening_change_mm"]) < 1e-3
                         for m in moved)
    print("translation:", "OK" if translation_ok else "FAILED", moved)

    round2 = json.loads(ROUND2_STAGE4.read_text())["results"]
    policies = load_policies()
    target = spec_target(spec)
    keys = ("ok", "goal_met", "inverse_control_steps", "final_opening_mm", "forward_control_steps", "plan")
    regression = {}
    for k, policy in sorted(policies.items()):
        name = f"learned, SAC seed {k}"
        same = []
        for old in round2[name]:
            new = plan_episode(env, old["seed"], ZERO, dd.domain(), LIBRARY, {target: policy}, goal, forward)
            same.append(all(new.get(key) == old.get(key) for key in keys)
                        and [s["attempts"] for s in new["steps"]] == [s["attempts"] for s in old["steps"]])
        regression[name] = {"rows_reproduced": sum(same), "of": len(same)}
        print(f"{name}: {sum(same)}/{len(same)} Round 2 Stage 4 rows reproduced", flush=True)
    env.close()
    out.write_text(json.dumps({"translation_ok": translation_ok, "translation": moved,
                               "stage4_regression": regression, "compared": list(keys) + ["attempts per step"]},
                              indent=2))
    print(f"wrote {out}")


# -- step 1: calibration ------------------------------------------------------------------------------------

def calibrate(args) -> None:
    out = HERE / "calibration.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    forward, goal, spec = inputs()
    domain = dd.domain(extra_actions=[dd.scripted_grasp()])
    env = make_env()
    grid = []
    for dx in GRID_X:
        for dy in GRID_Y:
            rows = [plan_episode(env, seed, (dx, dy), domain, LIBRARY_WITH_SCRIPTED_GRASP, {}, goal, forward)
                    for seed in CALIBRATION_SEEDS]
            restored = sum(bool(r["ok"]) for r in rows)
            stops = sorted({r.get("stopped") or next((f"{s['action']}: {s['detail']}" for s in r["steps"] if not s["ok"]), "goal not met")
                            for r in rows if not r["ok"]})
            grid.append({"offset": [dx, dy], "restored": restored, "of": len(rows),
                         "forward_measured": sum(not r["forward_effects_unmet"] for r in rows), "failures": stops,
                         "rows": rows})
            print(f"offset ({dx:+.2f}, {dy:+.2f}): scripted restored {restored}/{len(rows)}"
                  + (f"; {stops}" if stops else ""), flush=True)
    env.close()
    workspace = [g["offset"] for g in grid if g["restored"] == g["of"]]
    out.write_text(json.dumps({"seeds": list(CALIBRATION_SEEDS), "workspace": workspace, "grid": grid}, indent=2))
    print(f"workspace: {len(workspace)} of {len(grid)} offsets; wrote {out}")


# -- step 2: the learned operators ----------------------------------------------------------------------------

def extract(args) -> None:
    out = HERE / "learned_operators.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    forward, goal, spec = inputs()
    domain = dd.domain()
    registry = dp.registry()
    target = spec_target(spec)
    approach = Action.from_dict(spec["prefix"][0])
    start = frozenset({"drawer_closed(drawer)"})          # the measured state after the push (Stage 4: every episode)
    conditions = handoff_conditions(domain, start, spec)
    recorded = spec["handoff_conditions"]
    if sorted(conditions.hold) != sorted(recorded["hold"]) or sorted(conditions.absent) != sorted(recorded["absent"]):
        raise SystemExit("the derived handoff conditions differ from the spec's")
    required = {str(Literal(p, True)) for p in conditions.hold} | {str(Literal(q, False)) for q in conditions.absent}
    env = make_env()
    record = {"seeds": list(EXTRACTION_SEEDS), "offset": list(ZERO), "handoff_conditions": conditions.to_dict(),
              "policies": {}}
    for k, policy in sorted(load_policies().items()):
        name = f"learned:{target}"

        def prepare(scene_seed: int) -> Prepared:
            obs = reset_translated(env, scene_seed, ZERO)
            obs = prim.push_close(env, obs)
            unmet = robustly_unmet(forward, scores(obs))
            if unmet:
                return Prepared(failed_stage="forward", reason="forward effect not measured: " + ", ".join(map(str, unmet)))
            obs, report = ex.execute_plan(env, obs, [approach], domain, goal, LIBRARY)
            if not report.steps or not report.steps[0].ok:
                return Prepared(failed_stage="prefix", reason=report.steps[0].detail if report.steps else "not run")
            return Prepared(scores=scores(obs), context=obs)

        def demonstrate(scene_seed: int, obs) -> ForwardRollout:
            before = prim.obs_to_scene(obs)
            obs = ex.run_learned(env, obs, policy, registry.get(target.atom), positive=target.positive)
            return ForwardRollout(skill_name=name, demo_id=f"run_{scene_seed}",
                                  scenes=[before, prim.obs_to_scene(obs, timestep=1)])

        rollouts, attempts = collect_demonstrations(EXTRACTION_SEEDS, conditions, prepare, demonstrate)
        extracted = OperatorExtractor(registry).extract(name, rollouts)
        action = hp.learned_action(target, extracted.operator)
        pre = sorted(action.precondition_literals)
        labels = {str(l): ("required" if str(l) in required else "incidental") for l in pre}
        record["policies"][str(k)] = {"rollouts": len(rollouts), "handoff_attempts": [a.to_dict() for a in attempts],
                                      "handoff_summary": summarize_attempts(attempts),
                                      "operator": extracted.operator.to_dict(), "scores": extracted.scores,
                                      "action": action.to_dict(), "precondition_labels": labels,
                                      "effects_contain_the_target": target in action.effect_literals}
        print(f"SAC seed {k}: pre {', '.join(f'{l} ({labels[str(l)]})' for l in pre)}; "
              f"eff {', '.join(str(l) for l in sorted(action.effect_literals))}", flush=True)
    env.close()
    out.write_text(json.dumps(record, indent=2))
    print(f"wrote {out}")


def learned_action_of(k: int) -> Action:
    entry = json.loads((HERE / "learned_operators.json").read_text())["policies"][str(k)]
    return Action.from_dict(entry["action"])


# -- step 3: the test ---------------------------------------------------------------------------------------------

def replay(env, seed: int, offset, actions: list, forward) -> dict:
    """(b) forward, approach_handle, then `actions` without feedback, stopping when the grasp
    robustly holds."""
    obs = reset_translated(env, seed, offset)
    obs = prim.push_close(env, obs)
    if robustly_unmet(forward, scores(obs)):
        return {"seed": seed, "stopped": "forward not measured", "ok": False}
    obs = prim.approach_handle(env, obs)
    handoff = at_handoff(obs)
    target = Literal(GRASPED, True)
    grasped = dp.registry().get(GRASPED)
    used = 0
    for action in actions:
        if target.robustly_holds(grasped.evaluate(prim.obs_to_scene(obs)).score):
            break
        obs, *_ = env.step(torch.tensor(action, dtype=torch.float32))
        used += 1
    ok = target.robustly_holds(grasped.evaluate(prim.obs_to_scene(obs)).score)
    return {"seed": seed, "ok": bool(ok), "control_steps": used, "recorded_actions": len(actions),
            "handoff": handoff}


def counterfactual(env, seed: int, offset, policy) -> dict:
    """The executive refused the learned step: run the same scene with the policy run anyway, to
    record whether the effect would have been achieved. Never counted as a restoration."""
    forward, _, _ = inputs()
    obs = reset_translated(env, seed, offset)
    obs = prim.push_close(env, obs)
    obs = prim.approach_handle(env, obs)
    obs = ex.run_learned(env, obs, policy, dp.registry().get(GRASPED))
    return {"effect_would_be_achieved": bool(Literal(GRASPED, True).robustly_holds(scores(obs)[GRASPED]))}


def test(args) -> None:
    condition = "scripted" if args.scripted else f"learned_seed{args.policy}"
    out = HERE / f"s1_test_{condition}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    forward, goal, spec = inputs()
    workspace = [tuple(o) for o in json.loads((HERE / "calibration.json").read_text())["workspace"]]
    if ZERO not in workspace:
        raise SystemExit("(0, 0) is not in the workspace; the replay needs it")
    offsets = [ZERO] + [o for o in workspace if o != ZERO]      # (0, 0) first: it records the actions to replay
    env = make_env()
    record = {"condition": condition, "seeds": list(TEST_SEEDS), "offsets": {}}
    if args.scripted:
        domain = dd.domain(extra_actions=[dd.scripted_grasp()])
        for offset in offsets:
            rows = [plan_episode(env, s, offset, domain, LIBRARY_WITH_SCRIPTED_GRASP, {}, goal, forward) for s in TEST_SEEDS]
            record["offsets"][str(list(offset))] = {"rows": rows}
            print(f"{offset}: scripted restored {sum(bool(r['ok']) for r in rows)}/{len(rows)}", flush=True)
    else:
        policy = load_policies()[args.policy]
        learned = learned_action_of(args.policy)
        domain = dd.domain(extra_actions=[learned])
        recorded = {}
        for offset in offsets:
            rows = []
            for s in TEST_SEEDS:
                row = plan_episode(env, s, offset, domain, LIBRARY, {learned.learned_for: policy}, goal, forward,
                                   max_delegated=0)
                if row.get("grasp") and not row["grasp"]["precondition_met"]:
                    row["counterfactual"] = counterfactual(env, s, offset, policy)
                if offset == ZERO:
                    recorded[s] = row["learned_actions"] or []
                row["replay"] = replay(env, s, offset, recorded[s], forward)
                rows.append(row)
            record["offsets"][str(list(offset))] = {"rows": rows}
            print(f"{offset}: restored {sum(bool(r['ok']) for r in rows)}/{len(rows)}, "
                  f"grasp {sum(bool(r.get('grasp') and r['grasp']['first_attempt_ok']) for r in rows)}, "
                  f"replay {sum(r['replay']['ok'] for r in rows)}", flush=True)
    env.close()
    out.write_text(json.dumps(record, indent=2))
    print(f"wrote {out}")


# -- summary --------------------------------------------------------------------------------------------------------

def summarize(args) -> None:
    out = HERE / "s1_summary.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    scripted = json.loads((HERE / "s1_test_scripted.json").read_text())["offsets"]
    learned = {k: json.loads((HERE / f"s1_test_learned_seed{k}.json").read_text())["offsets"] for k in range(4)}
    reference = {k: {r["seed"]: r for r in learned[k][str([0.0, 0.0])]["rows"]} for k in range(4)}
    summary = {}
    for key in scripted:
        s_rows = scripted[key]["rows"]
        s_fwd = [r for r in s_rows if not r["forward_effects_unmet"]]
        level = {"geometric": {"forward_measured": len(s_fwd), "of": len(s_rows),
                               "scripted_restored_given_forward": sum(bool(r["ok"]) for r in s_fwd),
                               "scripted_failures": sorted({next((f"{x['action']}: {x['detail']}" for x in r["steps"] if not x["ok"]), "goal not met")
                                                            for r in s_fwd if not r["ok"]})},
                 "closed_loop": {}, "symbolic": {}}
        obs_diff, joint_diff, state_same = [], [], []
        for k in range(4):
            all_rows = learned[k][key]["rows"]
            rows = [r for r in all_rows if not r["forward_effects_unmet"]]      # an inverse exists only after the forward
            for r in rows:
                ref = reference[k][r["seed"]].get("handoff")
                if r.get("handoff") and ref:
                    d = np.abs(np.array(r["handoff"]["observation"]) - np.array(ref["observation"]))
                    obs_diff.append({"offset_mm": float(d[1:4].max() * 50), "width_mm": float(d[4] * 80),
                                     "pinch_N": float(d[5:7].max() * 20), "margin": float(d[0])})
                    joint_diff.append(float(np.degrees(np.abs(np.array(r["handoff"]["qpos"]) - np.array(ref["qpos"]))).max()))
                    state_same.append(r["handoff"]["state"] == ref["state"])
            grasp = [r.get("grasp") for r in rows]
            pre_met = [g is not None and g["precondition_met"] for g in grasp]
            effect = [g is not None and g["first_attempt_ok"] for g in grasp]
            level["closed_loop"][k] = {"forward_measured": len(rows), "of": len(all_rows),
                                       "grasp_first_attempt": sum(effect), "replay": sum(r["replay"]["ok"] for r in rows),
                                       "grasp_steps": sorted(g["control_steps"] for g in grasp if g and g["ok"]),
                                       "failures": sorted({r.get("stopped") or next((f"{x['action']}: {x['detail']}" for x in r["steps"] if not x["ok"]), "goal not met")
                                                           for r in rows if not r["ok"]})}
            audit = {"pre_and_effect": sum(p and e for p, e in zip(pre_met, effect)),
                     "pre_without_effect": sum(p and not e for p, e in zip(pre_met, effect)),
                     "pre_failed": sum(g is not None and not g["precondition_met"] for g in grasp),
                     "pre_failed_effect_would_be_achieved": sum(bool(r.get("counterfactual", {}).get("effect_would_be_achieved"))
                                                                 for r in rows),
                     "not_reached": sum(g is None for g in grasp)}
            level["symbolic"][k] = {"plan_found": sum(bool(r.get("plan")) for r in rows),
                                    "plans": sorted({" -> ".join(r["plan"]) for r in rows if r.get("plan")}),
                                    "audit": audit, "restored": sum(bool(r["ok"]) for r in rows),
                                    "divergence": sum(bool(s["divergence"]) for r in rows for s in r["steps"])}
        level["geometric"]["handoff_state_same_as_at_0"] = f"{sum(state_same)}/{len(state_same)}"
        level["geometric"]["max_handoff_observation_difference"] = {
            k: round(max(d[k] for d in obs_diff), 3) for k in ("offset_mm", "width_mm", "pinch_N", "margin")} if obs_diff else None
        level["geometric"]["max_joint_difference_deg"] = round(max(joint_diff), 1) if joint_diff else None
        summary[key] = level
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("calibrate")
    sub.add_parser("extract")
    t = sub.add_parser("test")
    t.add_argument("--policy", type=int)
    t.add_argument("--scripted", action="store_true")
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.command == "test" and (args.policy is None) == (not args.scripted):
        sys.exit("test needs exactly one of --policy k or --scripted")
    {"check": check, "calibrate": calibrate, "extract": extract, "test": test, "summarize": summarize}[args.command](args)


if __name__ == "__main__":
    main()
