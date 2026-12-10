"""Stage 1 for SocketPeg-v1: extract the forward operator "insert" from scripted demonstrations.

Each demonstration spans the whole forward skill: the first scene is the world before it (the
peg in its rack, the left arm at rest), the last the world it leaves (the peg in the socket, the
right hand risen and open). The frozen extractor (default min_max rule) turns them into an operator;
its preconditions, with their signs, are the restoration goal G.

Writes artifacts/socket/stage1_operator.json (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python scripts/socket_stage1_extract.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.logging.rollout import ForwardRollout
from inverse_skills.operators.extractor import OperatorExtractor
from inverse_skills.operators.literals import neg, pos
from inverse_skills.operators.stage1_checks import signed_summary, stage1_table

# What the forward skill is designed to do, as signed effects. Only compared with the result; the
# preconditions, and so the goal, are whatever the demonstrations show.
DESIGNED_EFFECTS = {pos("in_socket(peg)"), neg("in_region(peg,src)")}


def demonstrate(env, seed: int) -> ForwardRollout:
    obs = prim.reset(env, seed)
    start = prim.obs_to_scene(obs)
    obs = prim.forward_insert(env, obs)
    return ForwardRollout(skill_name="insert", demo_id=f"demo_{seed}", scenes=[start, prim.obs_to_scene(obs, timestep=1)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=list(range(200, 210)))
    ap.add_argument("--out", type=Path, default=Path("artifacts/socket/stage1_operator.json"))
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    rollouts = [demonstrate(env, seed) for seed in args.seeds]
    env.close()
    result = OperatorExtractor(spr.registry()).extract("insert", rollouts)
    operator = result.operator
    for line in stage1_table(result.scores):
        print(line)
    summary = signed_summary(operator)
    effects = {pos(t.key) for t in operator.add_effects} | {neg(t.key) for t in operator.delete_effects}
    print("extracted:", json.dumps(summary, indent=1, default=str))
    print("designed effects all extracted:", DESIGNED_EFFECTS <= effects)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seeds": args.seeds, "operator": operator.to_dict(), "signed": summary,
                                    "scores": result.scores,
                                    "designed_effects_extracted": DESIGNED_EFFECTS <= effects}, indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
