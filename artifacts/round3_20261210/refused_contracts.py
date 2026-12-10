"""Bimanual: can any controller satisfy the refused holes' derived contracts? (BIMANUAL_DRAFT §4)

For each refused hole set, its learning problem is the planner's own (`artifacts/socket/stage2_plan.json`,
"alternatives"). Scripted controllers fill the hole from its handoff (right after the forward skill;
the refused holes have no prefix), and the contract is judged where an executive would stop the
skill: the first state in which the target robustly holds. Contract = the target and every fence
robustly hold there.

  right_only   the right arm alone, by the library's motions: extract; for in_region(peg,src) also
               place, then retreat(right)
  bimanual     the left hand secures the socket first (approach, the scripted grasp), then as above;
               the left hand releases at the end

Nothing is learned. Run from the repository root with PYTHONNOUSERSITE=1. Writes refused_contracts.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym

import inverse_skills.envs  # noqa: F401
from inverse_skills.envs import socket_executive as ex
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.operators.literals import Literal, robustly_unmet

HERE = Path(__file__).parent
OUT = HERE / "refused_contracts.json"
SCENES = range(400, 410)


def contract(spec: dict):
    target = Literal.from_dict(spec["target"])
    fences = [Literal(a, True) for a in spec["preserve"]] + [Literal(a, False) for a in spec["preserve_absent"]]
    return target, fences


def motions(hole: str, kind: str):
    seq = []
    if kind == "bimanual":
        seq += [prim.approach_left, prim.grasp_left]
    seq.append(prim.extract)
    if hole == "in_region(peg,src)":
        seq += [prim.place, prim.retreat_right]
    if kind == "bimanual":
        seq.append(prim.release_left)
    return seq


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    alts = json.loads(Path("artifacts/socket/stage2_plan.json").read_text())["alternatives"]
    refused = [a for a in alts if not a["admissible"]]
    env = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    record = {}
    for alt in refused:
        target, fences = contract(alt["specs"][0])
        hole = target.atom
        for kind in ("right_only", "bimanual"):
            rows = []
            for seed in SCENES:
                obs = prim.forward_insert(env, prim.reset(env, seed))
                stop = None
                for motion in motions(hole, kind):
                    obs = motion(env, obs)
                    s = ex.scores(obs)
                    if target.robustly_holds(s[target.atom]):
                        stop = s
                        break
                at = stop if stop is not None else ex.scores(obs)
                broken = [str(f) for f in robustly_unmet(fences, at)]
                rows.append({"seed": seed, "target_reached": stop is not None, "fences_broken_at_stop": broken,
                             "contract": stop is not None and not broken})
            ok = sum(r["contract"] for r in rows)
            common = sorted({f for r in rows for f in r["fences_broken_at_stop"]})
            record[f"{target}/{kind}"] = {"contract_met": ok, "of": len(rows),
                                          "target_reached": sum(r["target_reached"] for r in rows),
                                          "fences_ever_broken": common, "rows": rows}
            print(f"{str(target):26s} {kind:10s}: target {sum(r['target_reached'] for r in rows)}/{len(rows)}, "
                  f"contract {ok}/{len(rows)}; fences broken: {common}", flush=True)
    env.close()
    OUT.write_text(json.dumps(record, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
