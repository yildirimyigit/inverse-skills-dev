"""SocketPress Stage 1: extract the forward operator "insert" from scripted demonstrations
(artifacts/press_stage12_20261216/PROTOCOL.md, Stage 1).

Each demonstration spans the whole forward skill: the first scene is the reset (the peg already in
the right hand above the socket, the left arm at rest), the last the world the forward skill leaves
(the peg inserted, the right hand open and risen). The frozen extractor (default min_max rule) turns
them into an operator; its preconditions, with their signs, are the restoration goal G.

The designed effects are only compared with the result. The designed preconditions are reported
beside the extracted ones, never used.

Writes artifacts/press_stage12_20261216/stage1_operator.json (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python scripts/press_stage1_extract.py
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym

import inverse_skills.envs  # noqa: F401  (registers SocketPress-v1)
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.logging.rollout import ForwardRollout
from inverse_skills.operators.extractor import OperatorExtractor
from inverse_skills.operators.literals import neg, pos
from inverse_skills.operators.stage1_checks import signed_summary, stage1_checks, stage1_table, uncertain_at_start

OUT = Path("artifacts/press_stage12_20261216/stage1_operator.json")
SEEDS = tuple(range(6700, 6720))
DESIGNED_EFFECTS = {pos(pdm.PEG_IN), neg(pdm.ABOVE), neg(pdm.GRASPED)}
DESIGNED_PRECONDITIONS = {pos(pdm.GRASPED), pos(pdm.ABOVE), pos(pdm.SOCKET_HOME),
                          neg(pdm.PEG_IN), neg(pdm.PRESSING), neg(pdm.LEFT_NEAR)}     # assessment §3.2


def demonstrate(env, seed: int) -> ForwardRollout:
    obs = prim.reset(env, seed)
    start = prim.obs_to_scene(obs)
    obs = prim.forward(env, obs)
    return ForwardRollout(skill_name="insert", demo_id=f"demo_{seed}", scenes=[start, prim.obs_to_scene(obs, timestep=1)])


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    env = gym.make("SocketPress-v1", obs_mode="state_dict", control_mode=prim.CONTROL_MODE, sim_backend="cpu")
    rollouts = []
    for seed in SEEDS:
        rollouts.append(demonstrate(env, seed))
        print(f"demonstration {seed} done", flush=True)
    env.close()
    registry = ppr.registry()
    result = OperatorExtractor(registry).extract("insert", rollouts)
    operator = result.operator
    for line in stage1_table(result.scores):
        print(line)
    checks = stage1_checks(operator, DESIGNED_EFFECTS, set(registry.robot_relative_keys()))
    pre = operator.precondition_literals()
    gates = {"effects_are_the_designed_effects": checks["effects_match_the_designed_skill"],
             "effects_complement_in_preconditions": checks["effects_complement_in_preconditions"],
             "goal_is_pre": checks["goal_is_pre"]}
    reported = {"no_robot_relative_effects (expected false by design: the skill releases the peg)":
                checks["no_robot_relative_effects"],
                "preconditions_equal_the_designed_ones": pre == frozenset(DESIGNED_PRECONDITIONS),
                "designed_but_not_extracted": sorted(map(str, DESIGNED_PRECONDITIONS - pre)),
                "extracted_but_not_designed": sorted(map(str, pre - DESIGNED_PRECONDITIONS)),
                "uncertain_at_some_start": uncertain_at_start(result.scores)}
    summary = signed_summary(operator)
    out = {"seeds": list(SEEDS), "extractor": {"mode": "min_max", "true_at": 0.8, "false_at": 0.2},
           "operator": operator.to_dict(), "signed": summary, "scores": result.scores,
           "gates": gates, "passed": all(gates.values()), "reported": reported,
           "designed_effects": sorted(map(str, DESIGNED_EFFECTS)),
           "designed_preconditions": sorted(map(str, DESIGNED_PRECONDITIONS))}
    print(json.dumps({k: out[k] for k in ("signed", "gates", "reported")}, indent=1))
    print("STAGE 1:", "PASS" if out["passed"] else "FAIL")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
