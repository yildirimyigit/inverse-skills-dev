"""Feasibility study 1, StowCube, symbolic part (2026-12-09).

Two questions, both answered with the frozen planner and the Round 2 inputs, nothing edited:

  A. The refused alternative. Which minimal hole sets reach the signed goal, which one the
     upstream preference admits, and what plan and learning problem the refused set would get.
     The refused set's plan comes from the planner's own search (`_cheapest_plans`) given that
     set's holes, and its learning problem from the planner's own `hole_spec`. The domain object,
     the predicate registry, the reward function and the fence rule are the very same ones the
     chosen hole uses: only the hole set differs.

  B. Reuse. With the Round 2 learned operator added to the library (as Stage 4 adds it), which
     restoration tasks get a plan with no holes (k = 0) that runs LEARNED[clear_of_walls(cube_a)],
     and how those plans differ from the Round 2 plan.

Run from the repository root:  PYTHONNOUSERSITE=1 python artifacts/feasibility_20261209/stow/symbolic.py
Writes symbolic.json beside this file (refuses to overwrite).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from inverse_skills.envs import stow_domain as sd
from inverse_skills.envs import stow_predicates as sp
from inverse_skills.operators import exact_hole_planner as ex
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import Action
from inverse_skills.operators.literals import join, satisfied

HERE = Path(__file__).parent
OUT = HERE / "symbolic.json"
# The inputs Round 2 Stage 4 used (artifacts/round2_20261112/R2_stage4/stow_stage4.json, "inputs").
OPERATOR = Path("artifacts/signed_literals_20261111/E1_stage1/stow_stage1_operator.json")
STAGE2 = Path("artifacts/signed_literals_20261111/E2_stage2/stow_stage2_plan.json")
SPEC = Path("artifacts/signed_literals_20261111/E2_stage2/stow_hole_spec.json")
LEARNED = Path("artifacts/round2_20261112/R2_stage4/stow_learned_operator.json")


def names(steps) -> list[str]:
    return [s.name for s in steps]


def forced_plan(domain, start, goal, hole_sets, hole_set) -> ex.ExactPlanResult:
    """The plan the planner's own search gives for one chosen hole set, as an ExactPlanResult,
    so the planner's own `hole_spec` can turn it into a learning problem."""
    cost, plans, expanded = ex._cheapest_plans(domain, start, lambda s: satisfied(goal, s),
                                              hole_sets.holes(hole_set))
    chosen = plans[0]
    hole_indices = tuple(i for i, a in enumerate(chosen) if a.hole_for)
    return ex.ExactPlanResult(
        actions=tuple(names(chosen)), steps=chosen,
        delegated=tuple(sorted({a.hole_for for a in chosen if a.hole_for})),
        collateral=cost[0], hole_literals=ex._literals_the_holes_change(domain, start, chosen),
        hole_indices=hole_indices, expanded=expanded, candidates=tuple(sorted(hole_sets.candidates)),
        alternatives=tuple(plans[1:]),
        hole_contexts=tuple(ex._hole_context(domain, start, chosen, i, goal) for i in hole_indices),
        no_context=hole_sets.no_context())


def replacement(hole_sets, hole_set, literal):
    """The replacement that defeats `literal` in `hole_set`, if any: the first feasible set of
    size min(k, |pool|) drawn from the other holes and the candidates upstream of `literal`."""
    pool = sorted((hole_set - {literal}) | hole_sets.upstream[literal])
    size = min(hole_sets.budget, len(pool))
    return next((c for c in itertools.combinations(pool, size) if hole_sets.feasible(c)), None)


def spec_summary(spec: dict) -> dict:
    keys = ("hole", "target", "start", "start_absent", "preserve", "preserve_absent",
            "handoff_state", "handoff_conditions", "plan", "hole_index", "cost")
    return {k: spec[k] for k in keys}


def part_a(domain, start, goal_pos, goal_neg) -> dict:
    goal = join(goal_pos, goal_neg)
    chosen = hp.plan(domain, start, goal_pos, goal_neg)
    chosen_spec = hp.hole_spec(domain, start, chosen, goal_pos, goal_neg)
    saved_spec = json.loads(SPEC.read_text())
    same_as_round2 = spec_summary(chosen_spec) == spec_summary(saved_spec)

    hole_sets = ex._HoleSets(domain, start, goal, 2)
    rows = []
    for size in (1, 2):
        for combo in itertools.combinations(sorted(hole_sets.candidates), size):
            hole_set = frozenset(combo)
            if not hole_sets.minimal(hole_set):
                continue
            refusals = {str(l): [str(x) for x in r] for l in sorted(hole_set)
                        if (r := replacement(hole_sets, hole_set, l)) is not None}
            plan = forced_plan(domain, start, goal, hole_sets, hole_set)
            rows.append({"holes": [str(l) for l in sorted(hole_set)],
                         "admissible": hole_sets.admissible(hole_set),
                         "refused_because": refusals,
                         "plan": list(plan.actions), "planning_cost": list(plan.planning_cost),
                         "upstream_of_each": {str(l): sorted(map(str, hole_sets.upstream[l])) for l in hole_set}})

    refused = [r for r in rows if not r["admissible"]]
    specs = {}
    for row in refused:
        hole_set = frozenset(next(l for l in hole_sets.candidates if str(l) == h) for h in row["holes"])
        plan = forced_plan(domain, start, goal, hole_sets, hole_set)
        problems = hp.replay_problems(domain, start, plan.steps, goal_pos, goal_neg)
        specs["+".join(row["holes"])] = {
            "spec": hp.hole_spec(domain, start, plan, goal_pos, goal_neg),
            "replay_problems": problems,
            "tied_plans": [names(a) for a in plan.alternatives],
        }
    # Without the preference every minimal set of the smallest size would be admissible, and the
    # cheapest plan among them would be returned.
    smallest = min(len(r["holes"]) for r in rows)
    by_cost = sorted((r for r in rows if len(r["holes"]) == smallest), key=lambda r: r["planning_cost"])
    return {
        "candidates": [str(l) for l in sorted(hole_sets.candidates)],
        "chosen_plan": list(chosen.actions),
        "chosen_spec": spec_summary(chosen_spec),
        "chosen_spec_same_as_round2": same_as_round2,
        "minimal_sets": rows,
        "refused_specs": specs,
        "without_preference_cheapest_first": [{"holes": r["holes"], "planning_cost": r["planning_cost"]}
                                              for r in by_cost],
    }


TASKS = {
    # name: (start, goal_positive, goal_negative, where the goal comes from)
    "round2 (stow both)": (
        {"in_region(cube_a,pocket)", "in_region(cube_b,mouth)", "gripper_open()"}, None, None,
        "the Round 2 extracted operator"),
    "stow A only (B never moves)": (
        {"in_region(cube_a,pocket)", "in_region(cube_b,src_b)", "gripper_open()"}, None, None,
        "assumed equal to the Round 2 goal; to be confirmed by extracting the new forward skill"),
    "stow A, then B moved off every scored slot": (
        {"in_region(cube_a,pocket)", "gripper_open()"}, None, None,
        "the Round 2 goal; the inverse starts after a disturbance moved B somewhere unscored"),
    "retrieve A, keep B stowed (not G = Pre)": (
        {"in_region(cube_a,pocket)", "in_region(cube_b,mouth)", "gripper_open()"},
        {"clear_of_walls(cube_a)", "gripper_open()", "in_region(cube_a,src_a)", "in_region(cube_b,mouth)"},
        {"in_region(cube_a,pocket)", "tcp_near(cube_a)", "tcp_near(cube_b)"},
        "a partial goal, written by hand: not the Method's G = Pre(forward)"),
}


def part_b(goal_pos, goal_neg) -> dict:
    record = json.loads(LEARNED.read_text())
    learned = Action.from_dict(record["action"])
    base = sd.domain()
    with_learned = sd.domain(extra_actions=[learned])
    rows = {}
    for name, (start, gp, gn, source) in TASKS.items():
        start = frozenset(start)
        gp, gn = (gp, gn) if gp is not None else (goal_pos, goal_neg)
        reused = hp.plan(with_learned, start, gp, gn, max_delegated=0)
        fresh = hp.plan(base, start, gp, gn)
        rows[name] = {
            "start": sorted(start), "goal_positive": sorted(gp), "goal_negative": sorted(gn),
            "goal_source": source,
            "plan_k0_with_learned": list(reused.actions) if reused else None,
            "uses_learned": bool(reused) and learned.name in reused.actions,
            "replay_problems": hp.replay_problems(with_learned, start, reused.steps, gp, gn) if reused else ["no plan"],
            "plan_without_learned_k2": list(fresh.actions) if fresh else None,
            "holes_without_learned": [str(l) for l in fresh.delegated] if fresh else None,
        }
    return {"learned_action": record["action"], "tasks": rows}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; saved results are never overwritten")
    goal_pos, goal_neg = sd.goal_from_operator(OPERATOR)
    stage2 = json.loads(STAGE2.read_text())
    start = frozenset(stage2["seeds"][0]["state"])
    domain = sd.domain()
    print("registry:", sorted(sp.registry().keys()))
    a = part_a(domain, start, goal_pos, goal_neg)
    print("\nA. hole sets (k = 2)")
    print("  chosen plan:", " -> ".join(a["chosen_plan"]), "| spec same as Round 2:", a["chosen_spec_same_as_round2"])
    for row in a["minimal_sets"]:
        verdict = "ADMISSIBLE" if row["admissible"] else f"refused: {row['refused_because']}"
        print(f"  {row['holes']}  cost {row['planning_cost']}  {verdict}")
        print("     plan:", " -> ".join(row["plan"]))
    for key, item in a["refused_specs"].items():
        s = item["spec"]
        print(f"\n  refused {key}: replay {'OK' if not item['replay_problems'] else item['replay_problems']}")
        for k in ("start", "start_absent", "preserve", "preserve_absent", "handoff_state", "handoff_conditions"):
            print(f"    {k}: {s[k]}")
        print("    prefix:", [p["name"] for p in s["prefix"]], " suffix:", [p["name"] for p in s["suffix"]])
        if item["tied_plans"]:
            print("    tied:", item["tied_plans"])
    print("\n  without the preference, cheapest first:", a["without_preference_cheapest_first"])

    b = part_b(goal_pos, goal_neg)
    print("\nB. reuse with the Round 2 learned operator, no holes allowed (k = 0)")
    print("  LEARNED pre:", b["learned_action"]["pre"], " pre_absent:", b["learned_action"]["pre_absent"])
    for name, row in b["tasks"].items():
        print(f"  {name}: start {row['start']}")
        print("     k=0 plan:", " -> ".join(row["plan_k0_with_learned"] or ["NO PLAN"]),
              "| replay:", "OK" if not row["replay_problems"] else row["replay_problems"])
        print("     fresh holes would be:", row["holes_without_learned"])
    OUT.write_text(json.dumps({"inputs": {"operator": str(OPERATOR), "stage2": str(STAGE2), "spec": str(SPEC),
                                          "learned": str(LEARNED)},
                               "start": sorted(start), "goal_positive": sorted(goal_pos),
                               "goal_negative": sorted(goal_neg), "A": a, "B": b}, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
