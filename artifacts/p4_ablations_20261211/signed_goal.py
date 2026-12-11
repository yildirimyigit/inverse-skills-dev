"""P4 ablation A: signed restoration conditions (PLAN.md §A).

  symbolic   A1: plans, holes and learning problems under the signed and the positive-only goal
  stow       A2: the positive-only plan executed in StowCube, in Round 2 Stage 4's setup
  rejudge    A3: every recorded final evaluation judged under G+ and under G

The signed goal is G = (G+, G-), from each task's frozen Stage 1 operator; the positive-only goal is
(G+, {}). Nothing else changes: every operator keeps its signed preconditions and effects.

Run from the repository root:
  PYTHONNOUSERSITE=1 python artifacts/p4_ablations_20261211/signed_goal.py <subcommand>
Never overwrites a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "artifacts" / "p3_reuse_20261210")]

import inverse_skills.envs  # noqa: E402,F401  (registers the environments)
from inverse_skills.envs import drawer_cube_domain as cd  # noqa: E402
from inverse_skills.envs import drawer_domain as dd  # noqa: E402
from inverse_skills.envs import socket_domain as sdm  # noqa: E402
from inverse_skills.envs import stow_domain as sd  # noqa: E402
from inverse_skills.operators import hole_planner as hp  # noqa: E402
from inverse_skills.operators.hole_planner import Action  # noqa: E402
from inverse_skills.operators.literals import boolean_unmet, join, robustly_unmet  # noqa: E402

A = Path("artifacts")
E1 = A / "signed_literals_20261111" / "E1_stage1"
E2 = A / "signed_literals_20261111" / "E2_stage2"
STOW_STAGE4 = A / "round2_20261112" / "R2_stage4" / "stow_stage4.json"
STOW_SEEDS = range(5000, 5050)


def write(path: Path, record: dict) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists; results are never overwritten")
    path.write_text(json.dumps(record, indent=2))
    print(f"wrote {path}")


def names(result) -> list[str] | None:
    return list(result.actions) if result else None     # the planner returns a falsy ExactNoPlan


# -- A1: symbolic -------------------------------------------------------------------------------------

def tasks() -> dict:
    import s1  # P3: the four Drawer policies' extracted operators, checked by SHA-256

    drawer_learned = {f"SAC {k}": s1.learned_action_of(k) for k in range(4)}
    stow_learned = Action.from_dict(json.loads(STOW_STAGE4.read_text())["learned_action"])

    def start_of(path) -> frozenset[str]:
        return frozenset(json.loads(Path(path).read_text())["seeds"][0]["state"])

    return {
        "StowCube": dict(domain=sd.domain, goal=sd.goal_from_operator(E1 / "stow_stage1_operator.json"),
                         start=start_of(E2 / "stow_stage2_plan.json"), learned={"Round 2": stow_learned}),
        "SlidingDrawer": dict(domain=dd.domain, goal=dd.goal_from_operator(E1 / "drawer_stage1_operator.json"),
                              start=start_of(E2 / "drawer_stage2_plan.json"), learned=drawer_learned),
        "SocketPeg": dict(domain=sdm.domain, goal=sdm.goal_from_operator(A / "socket" / "stage1_operator.json"),
                          start=start_of(A / "socket" / "stage2_plan.json"),
                          learned={"scripted securing (stands in; nothing trained yet)": sdm.scripted_secure()}),
        "S2": dict(domain=cd.domain, goal=dd.goal_from_operator(A / "p3_reuse_20261210" / "s2_stage1_operator.json"),
                   start=frozenset(json.loads((A / "p3_reuse_20261210" / "s2_stage2_plan.json").read_text())["start"]),
                   learned=drawer_learned),
    }


def unmet_at_end(domain, start, result, goal) -> list[str] | None:
    """The literals of the complete goal G that the plan's predicted final state leaves unmet."""
    if not result:
        return None
    end = hp.state_before(domain, start, result.steps, len(result.steps))
    return [str(l) for l in sorted(join(*goal)) if (l.atom in end) != l.positive]


def variant(task: dict, goal_negative) -> dict:
    from socket_stage2_plan import alternatives   # every subset-minimal hole set, with its cost and spec

    domain, start, (gp, gn) = task["domain"](), task["start"], task["goal"]
    holed = hp.plan(domain, start, gp, goal_negative)
    spec = hp.hole_spec(domain, start, holed, gp, goal_negative) if holed and any(a.hole_for for a in holed.steps) else None
    learned = {}
    for name, action in task["learned"].items():
        with_it = task["domain"](extra_actions=[action])
        result = hp.plan(with_it, start, gp, goal_negative, max_delegated=0)
        learned[name] = {"plan": names(result), "unmet_under_G_at_the_end": unmet_at_end(with_it, start, result, (gp, gn))}
    return {
        "holes_allowed": {
            "plan": names(holed),
            "unmet_under_G_at_the_end": unmet_at_end(domain, start, holed, (gp, gn)),
            "hole": None if spec is None else {"target": spec["target"], "fences_true": spec["preserve"],
                                               "fences_false": spec["preserve_absent"],
                                               "handoff_conditions": spec["handoff_conditions"]},
        },
        "hole_sets": [{k: r[k] for k in ("holes", "admissible", "planning_cost", "equally_cheap_plans", "plan")}
                      | {"fences": [{"true": s["preserve"], "false": s["preserve_absent"]} for s in r["specs"]]}
                      for r in alternatives(domain, start, gp, goal_negative)],
        "with_learned_operator": learned,
        "library_only": names(hp.plan(domain, start, gp, goal_negative, max_delegated=0)),
    }


def symbolic(args) -> None:
    record = {"goal_source": "each task's frozen Stage 1 operator", "tasks": {}}
    for name, task in tasks().items():
        gp, gn = task["goal"]
        signed, positive = variant(task, gn), variant(task, set())
        s_plan, p_plan = signed["holes_allowed"]["plan"], positive["holes_allowed"]["plan"]
        s_hole, p_hole = signed["holes_allowed"]["hole"], positive["holes_allowed"]["hole"]
        differences = {
            "same_plan": s_plan == p_plan,
            "steps_only_in_the_signed_plan": [a for a in (s_plan or []) if a not in (p_plan or [])],
            "same_hole_target": (s_hole or {}).get("target") == (p_hole or {}).get("target"),
            "fences_dropped": None if not (s_hole and p_hole) else {
                "true": sorted(set(s_hole["fences_true"]) - set(p_hole["fences_true"])),
                "false": sorted(set(s_hole["fences_false"]) - set(p_hole["fences_false"]))},
            "predicted_unmet_under_G_after_the_positive_only_plan": positive["holes_allowed"]["unmet_under_G_at_the_end"],
            "admissible_hole_sets": {"signed": [r["holes"] for r in signed["hole_sets"] if r["admissible"]],
                                     "positive_only": [r["holes"] for r in positive["hole_sets"] if r["admissible"]]},
        }
        record["tasks"][name] = {"start": sorted(task["start"]), "goal": {"true": sorted(gp), "false": sorted(gn)},
                                 "signed": signed, "positive_only": positive, "differences": differences}
        print(f"\n{name}\n  signed:        {' -> '.join(s_plan or ['NO PLAN'])}"
              f"\n  positive-only: {' -> '.join(p_plan or ['NO PLAN'])}"
              f"\n  predicted unmet under G after the positive-only plan: {differences['predicted_unmet_under_G_after_the_positive_only_plan']}"
              f"\n  fences dropped from the hole's learning problem: {differences['fences_dropped']}")
        for label, var in (("signed", signed), ("positive-only", positive)):
            for r in var["hole_sets"]:
                print(f"    [{label}] {r['holes']} cost {r['planning_cost']} "
                      f"{'admissible' if r['admissible'] else 'refused'}: {' -> '.join(r['plan'])}")
            for k, v in var["with_learned_operator"].items():
                print(f"    [{label}] learned operator, {k}: {' -> '.join(v['plan'] or ['NO PLAN'])}; unmet under G {v['unmet_under_G_at_the_end']}")
    write(HERE / "symbolic.json", record)


# -- A2: the positive-only plan executed in StowCube ----------------------------------------------------------

def judge(literals, scores: dict) -> tuple[bool, bool, list[str]]:
    """Robust verdict, Boolean verdict, and the robustly unmet literals."""
    unmet = robustly_unmet(literals, scores)
    return not unmet, not boolean_unmet(literals, scores), [str(l) for l in sorted(unmet)]


def stow(args) -> None:
    out = HERE / "stow_positive_only.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    from stable_baselines3 import SAC

    import stow_stage4_execute as s4     # Round 2 Stage 4's own functions: the forward, re-rolls, measuring
    from inverse_skills.envs import stow_executive as ex
    from inverse_skills.envs import stow_primitives as prim
    from inverse_skills.envs.stow_hole_env import load_spec
    from inverse_skills.operators.hole_planner import spec_target

    recorded = json.loads(STOW_STAGE4.read_text())
    inputs = recorded["inputs"]
    model = SAC.load(inputs["checkpoint"], device="cuda")
    target = spec_target(load_spec(Path(inputs["spec"])))
    gp, gn = sd.goal_from_operator(inputs["operator"])
    forward = s4.forward_effects(Path(inputs["operator"]))
    start = frozenset(recorded["start"])
    signed_runs = {r["seed"]: r for r in recorded["results"]["full"]}
    domain = sd.domain()
    env = prim.make_env()
    rows = []
    for seed in STOW_SEEDS:
        obs, regions, rerolls = s4.stowed(env, seed, start, forward)
        state = s4.measured(obs, regions)
        row = {"seed": seed, "forward_rerolls": rerolls, "measured_state": sorted(state)}
        try:
            result = hp.plan(domain, state, gp, set(), max_delegated=2)
        except hp.InconsistentState as error:
            result, row["plan_refused"] = None, str(error)
        steps = list(result.steps) if result else []
        obs, report = ex.execute_plan(env, obs, steps, regions=regions, goal=(gp, set()), domain=domain,
                                      learned={target: model})
        run = report.to_dict()
        final = run["final_scores"]
        g_plus = judge(join(gp, ()), final)
        g = judge(join(gp, gn), final)
        signed = signed_runs[seed]
        # Steps both plans share, in order, must play out the same: the same episode up to there.
        shared = [i for i, (a, b) in enumerate(zip(run["steps"], signed["steps"])) if a["action"] == b["action"]]
        differ = [run["steps"][i]["action"] for i in shared
                  if any(run["steps"][i][k] != signed["steps"][i][k] for k in ("ok", "attempts", "detail"))]
        row.update(plan=[s.name for s in steps], steps=run["steps"], final_scores=final,
                   g_plus_met=g_plus[0], g_plus_met_boolean=g_plus[1], g_plus_unmet=g_plus[2],
                   g_met=g[0], g_met_boolean=g[1], g_unmet=g[2],
                   signed_run={"plan": signed["plan"], "goal_met": signed["goal_met"],
                               "goal_met_boolean": signed["goal_met_boolean"], "goal_unmet": signed["goal_unmet"]},
                   shared_steps=len(shared), shared_steps_that_differ=differ)
        rows.append(row)
        print(f"seed {seed}: G+ {'met' if g_plus[0] else 'NOT met'}, G {'met' if g[0] else 'not met ' + str(g[2])}; "
              f"signed run {'met' if signed['goal_met'] else 'not met'}; shared steps {len(shared)}"
              + (f", DIFFER at {differ}" if differ else ""), flush=True)
    env.close()
    n = len(rows)
    summary = {
        "episodes": n,
        "positive_only_plan": Counter(" -> ".join(r["plan"]) for r in rows).most_common(),
        "g_plus_met": sum(r["g_plus_met"] for r in rows), "g_plus_met_boolean": sum(r["g_plus_met_boolean"] for r in rows),
        "g_met": sum(r["g_met"] for r in rows), "g_met_boolean": sum(r["g_met_boolean"] for r in rows),
        "concealed": sum(r["g_plus_met"] and not r["g_met"] for r in rows),
        "unmet_literals_when_concealed": Counter(l for r in rows if r["g_plus_met"] and not r["g_met"] for l in r["g_unmet"]),
        "signed_runs_g_met": sum(r["signed_run"]["goal_met"] for r in rows),
        "episodes_whose_shared_steps_differ": [r["seed"] for r in rows if r["shared_steps_that_differ"]],
    }
    print(json.dumps(summary, indent=2))
    write(out, {"protocol": "PLAN.md §A2", "inputs": inputs, "goal": {"true": sorted(gp), "false": sorted(gn)},
                "judged_also_under": "G+ alone", "seeds": [STOW_SEEDS.start, STOW_SEEDS.stop - 1],
                "summary": summary, "rows": rows})


# -- A3: the recorded final states judged again ---------------------------------------------------------------

def goal_of(record_goal) -> tuple[set[str], set[str]]:
    if isinstance(record_goal, dict):
        return set(record_goal["true"]), set(record_goal["false"])
    return ({g["atom"] for g in record_goal if g["polarity"] == "positive"},
            {g["atom"] for g in record_goal if g["polarity"] == "negative"})


def episodes():
    """(task, record, condition, goal, rows). Each row: seed, final scores or None, the record's own
    robust verdict on G, and the unmet literals it recorded."""
    p3 = A / "p3_reuse_20261210"
    stow_goal = sd.goal_from_operator(E1 / "stow_stage1_operator.json")
    drawer_goal = dd.goal_from_operator(E1 / "drawer_stage1_operator.json")

    data = json.loads(STOW_STAGE4.read_text())
    for cond, rows in data["results"].items():
        yield "StowCube", "Round 2 Stage 4 (5000-5049)", cond, goal_of(data["goal"]), \
            [(r["seed"], r["final_scores"], r["goal_met"], r["goal_unmet"]) for r in rows]
    for hole in ("chosen", "refused"):
        data = json.loads((A / "round3_20261210" / "R2_eval" / f"test_{hole}.json").read_text())
        for path, policy in data["policies"].items():
            seed = next(p for p in Path(path).parts if p.startswith("seed"))
            yield "StowCube", "Round 3 test", f"{hole}, SAC {seed}", stow_goal, \
                [(r["seed"], r["final_scores"], r["goal_met"], r["goal_unmet"]) for r in policy["rows"]]
    data = json.loads((A / "round2_20261112" / "R2_stage4" / "drawer_stage4.json").read_text())
    for cond, rows in data["results"].items():
        yield "SlidingDrawer", "Round 2 Stage 4 (2000-2019)", cond, goal_of(data["goal"]), \
            [(r["seed"], r["final_scores"], r["goal_met"], r["goal_unmet"]) for r in rows]
    for label, path in (("Round 2 final (7000-7049)", A / "round2_20261112" / "R3_final" / "final_targeted_vs_direct.json"),
                        ("SUPPLEMENTARY: Nov 11 stop-and-settle protocol, superseded (3000-3049)",
                         A / "signed_literals_20261111" / "E4_stage4" / "final_targeted_vs_direct.json")):
        data = json.loads(path.read_text())
        for cond, rows in data["results"].items():
            yield "SlidingDrawer", label, cond, goal_of(data["goal"]), \
                [(r["seed"], r["final_scores"], r["success"], r["goal_unmet"]) for r in rows
                 if "final_scores" in r]       # Nov 11 scene 3021: the forward failed, no inverse ran
    for name in [f"learned_seed{k}" for k in range(4)] + ["scripted"]:
        data = json.loads((p3 / f"s1_test_{name}.json").read_text())
        rows = [r for offset in data["offsets"].values() for r in offset["rows"] if not r["forward_effects_unmet"]]
        yield "SlidingDrawer", "S1, translated cabinet (439 scenes with a forward)", name, drawer_goal, \
            [((r["seed"], r["offset"]), r["final_scores"], r["goal_met"], r["goal_unmet"]) for r in rows]
    data = json.loads((p3 / "ajar.json").read_text())
    for k in range(4):
        yield "SlidingDrawer", "ajar drawer, run anyway (robust only)", f"learned_seed{k}", drawer_goal, \
            [((r["seed"], r["opening_mm"]), None, r["policies"][str(k)]["run_anyway"]["goal_met"],
              r["policies"][str(k)]["run_anyway"]["goal_unmet"]) for r in data["rows"]]
    yield "SlidingDrawer", "ajar drawer, run anyway (robust only)", "scripted", drawer_goal, \
        [((r["seed"], r["opening_mm"]), None, r["scripted"]["goal_met"], r["scripted"]["goal_unmet"]) for r in data["rows"]]
    for name in [f"learned_seed{k}" for k in range(4)] + ["scripted"]:
        data = json.loads((p3 / f"s2_stage4_{name}.json").read_text())
        yield "S2", "Stage 4 (8600-8649)", name, goal_of(data["goal"]), \
            [(r["seed"], r["final_scores"], r["goal_met"], r["goal_unmet"]) for r in data["rows"]]
    positive_only = HERE / "stow_positive_only.json"
    if positive_only.exists():
        data = json.loads(positive_only.read_text())
        yield "StowCube", "A2: the positive-only plan executed (5000-5049)", "full, positive-only plan", \
            goal_of(data["goal"]), [(r["seed"], r["final_scores"], r["g_met"], r["g_unmet"]) for r in data["rows"]]


def rejudge(args) -> None:
    out = HERE / "rejudge.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    table = []
    for task, record, condition, (gp, gn), rows in episodes():
        g_all, g_plus = join(gp, gn), join(gp, ())
        counts = Counter()
        concealed, concealed_literals, mismatches = [], Counter(), []
        for seed, scores, recorded_verdict, recorded_unmet in rows:
            if scores is not None:
                g_met, g_bool, g_unmet = judge(g_all, scores)
                p_met, p_bool, _ = judge(g_plus, scores)
                counts["g_met_boolean"] += g_bool
                counts["g_plus_met_boolean"] += p_bool
                counts["concealed_boolean"] += p_bool and not g_bool
            else:                       # unmet literals recorded, scores not: robust only
                g_unmet = sorted(recorded_unmet)
                g_met = not g_unmet
                p_met = not [l for l in g_unmet if not l.startswith("not ")]
            counts["g_met"] += g_met
            counts["g_plus_met"] += p_met
            if g_met != bool(recorded_verdict):
                mismatches.append(seed)
            if p_met and not g_met:
                concealed.append({"episode": seed, "unmet": g_unmet})
                concealed_literals.update(g_unmet)
        entry = {"task": task, "record": record, "condition": condition, "episodes": len(rows),
                 "g_met": counts["g_met"], "g_plus_met": counts["g_plus_met"], "concealed": len(concealed),
                 "concealed_literals": dict(concealed_literals),
                 "boolean": None if rows and rows[0][1] is None else
                 {k: counts[k] for k in ("g_met_boolean", "g_plus_met_boolean", "concealed_boolean")},
                 "verdict_differs_from_the_record": mismatches, "concealed_episodes": concealed}
        table.append(entry)
        print(f"{task:13s} | {record[:44]:44s} | {condition:28s} | n {len(rows):3d} | G {counts['g_met']:3d} | "
              f"G+ {counts['g_plus_met']:3d} | concealed {len(concealed):3d} {dict(concealed_literals) or ''}"
              + (f" | MISMATCH {len(mismatches)}" if mismatches else ""))
    write(out, {"protocol": "PLAN.md §A3", "concealed": "G+ robustly met and G not", "table": table})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["symbolic", "stow", "rejudge"])
    args = ap.parse_args()
    {"symbolic": symbolic, "stow": stow, "rejudge": rejudge}[args.command](args)


if __name__ == "__main__":
    main()
