"""Bimanual: are the refused holes' contracts physically impossible, or only hard? (follow-up to
refused_contracts.py)

refused_contracts.py tried the obvious controllers: the right arm alone, and the left hand securing
the socket throughout. Both fail: alone, the socket comes up with the peg; secured, the left hand
still grips the socket when the target first holds, which breaks the left-arm fences. That leaves
one question open: is there any controller that meets the contract?

Here, the strongest scripted strategy we could think of for each refused hole. The contract is
judged as before, but after every control step, not after every motion: the first state in which
the target robustly holds, where an executive stops the skill.

  {not in_socket(peg)}   secure the socket; pull the peg up only until its tip has cleared the clip's
                         pads but is still robustly in the socket (aim: tip 36 mm above the socket's
                         base; the pads touch the tip below about 34 mm, and in_socket is robustly
                         true up to 42 mm); let go of the socket and retreat the left hand; only then
                         pull the peg the rest of the way out. The aim was set on scenes 400 and 401
                         (aiming at 39 mm, the peg slipped to 41-42 mm once the clip let go, 1 mm
                         from the limit), so these scenes are not held out: this asks whether some
                         controller exists, not how well one does.
  {in_region(peg,src)}   as above, then carry the peg over its rack, lower it until its tip is 25 mm
                         above the table (inside the rack's 40 mm walls), open the hand and lift it:
                         the peg drops the last 25 mm.

Also recorded: the same contract, and the complete goal G, at the end of the controller's motion, after
the hand has let go and risen. That separates what the stopping rule forbids from what restoration needs.

Nothing is learned. Same scenes as refused_contracts.py (400-409). Run from the repository root with
PYTHONNOUSERSITE=1. Writes refused_release_first.json, never overwriting it.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import inverse_skills.envs  # noqa: F401
from inverse_skills.envs import socket_domain as sdm
from inverse_skills.envs import socket_executive as ex
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.operators.literals import Literal, robustly_unmet

HERE = Path(__file__).parent
OUT = HERE / "refused_release_first.json"
SCENES = range(400, 410)
CLEAR_OF_PADS = 0.036      # the tip's height above the socket's base at which the left hand lets go
DROP_FROM = 0.025          # the tip's height above the table when the right hand lets go


class Watch(gym.Wrapper):
    """Records the scores after every control step, and the first step at which the target holds."""

    def __init__(self, env, target: Literal):
        super().__init__(env)
        self.target = target
        self.steps = 0
        self.stop = None          # (step, scores) where an executive would stop the skill
        self.socket_moved = 0.0   # the socket's largest displacement from home so far, metres

    def step(self, action):
        obs, *rest = self.env.step(action)
        self.steps += 1
        scores = ex.scores(obs)
        shift = float(np.max(np.abs(prim.socket_pos(obs) - prim.home(obs))))
        self.socket_moved = max(self.socket_moved, shift)
        if self.stop is None and self.target.robustly_holds(scores[self.target.atom]):
            self.stop = (self.steps, scores, shift)
        return obs, *rest


def tip_above_socket(obs) -> float:
    return float(prim.peg_bottom(obs)[2] - prim.socket_pos(obs)[2])


def lift_tip_to(env, obs, height: float, max_steps: int = 300):
    """Raise the right hand (gripping the peg) 2 mm per step, the left hand holding where it is, until
    the peg's tip is `height` above the socket's base. Closed loop on the tip's height relative to the
    socket: the securing arm is compliant, so the socket first rises with the peg (about 13 mm) until
    the arm's pull exceeds the clip's friction. (A first version moved the hand by the distance still
    to go, open loop; the tip ended 15 mm above the base, deep in the clip. Its log is kept as
    logs/refused_release_first.attempt1_open_loop_lift.log; it wrote no result.)"""
    targets = {arm: prim.tcp(obs, arm) for arm in prim.ARMS}
    for _ in range(max_steps):
        if tip_above_socket(obs) >= height:
            break
        targets["right"] = targets["right"] + np.array([0.0, 0.0, 0.002])
        obs = prim.step_targets(env, obs, targets)
    return prim.hold(env, obs, 10)


def grip_peg(env, obs):
    """The first half of the library's extract: grip the inserted peg near its top."""
    grasp = prim.peg_grasp_point(obs)
    obs = prim.set_gripper(env, obs, "right", prim.HALF_OPEN, steps=5)
    obs = prim.move(env, obs, "right", [grasp[0], grasp[1], prim.TRAVEL_Z])
    obs = prim.move(env, obs, "right", grasp, scale=0.5, tol=0.003)
    return prim.set_gripper(env, obs, "right", -1.0)


def release_first(env, obs, hole: str):
    obs = prim.approach_left(env, obs)
    obs = prim.grasp_left(env, obs)
    obs = grip_peg(env, obs)
    obs = lift_tip_to(env, obs, CLEAR_OF_PADS)
    tip_at_release = tip_above_socket(obs)
    obs = prim.release_left(env, obs)
    obs = prim.move(env, obs, "right", prim.tcp(obs, "right") + np.array([0.0, 0.0, 0.15]), scale=0.5)
    if hole == "in_region(peg,src)":
        obs = prim.move(env, obs, "right", [*prim.tcp(obs, "right")[:2], prim.TRAVEL_Z], scale=0.5)
        obs = prim._over(env, obs, prim.rack_xy(obs))
        goal = prim.tcp(obs, "right").copy()
        goal[2] -= prim.peg_bottom(obs)[2] - DROP_FROM
        obs = prim.move(env, obs, "right", goal, scale=0.3, tol=0.001)
        env.unwrapped.grip_cmd["right"] = 1.0
        obs = prim.move(env, obs, "right", prim.tcp(obs, "right") + np.array([0.0, 0.0, 0.10]), steps=20)
    return prim.hold(env, obs, 10), tip_at_release


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    alts = json.loads(Path("artifacts/socket/stage2_plan.json").read_text())["alternatives"]
    refused = [a for a in alts if not a["admissible"]]
    base = gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos", sim_backend="cpu")
    goal = [Literal(a, True) for a in sorted(sdm.goal_from_operator("artifacts/socket/stage1_operator.json")[0])]
    goal += [Literal(a, False) for a in sorted(sdm.goal_from_operator("artifacts/socket/stage1_operator.json")[1])]
    record = {"clear_of_pads_m": CLEAR_OF_PADS, "drop_from_m": DROP_FROM, "goal": [str(g) for g in goal], "holes": {}}
    for alt in refused:
        spec = alt["specs"][0]
        target = Literal.from_dict(spec["target"])
        fences = [Literal(a, True) for a in spec["preserve"]] + [Literal(a, False) for a in spec["preserve_absent"]]
        rows = []
        for seed in SCENES:
            obs = prim.forward_insert(base, prim.reset(base, seed))
            env = Watch(base, target)
            obs, tip_at_release = release_first(env, obs, target.atom)
            if env.stop is None:
                step, at, shift = None, ex.scores(obs), None
            else:
                step, at, shift = env.stop
            broken = [str(f) for f in robustly_unmet(fences, at)]
            end = ex.scores(obs)
            unmet_at_end = [str(f) for f in robustly_unmet([target, *fences], end)]
            goal_unmet_at_end = [str(g) for g in robustly_unmet(goal, end)]
            rows.append({"seed": seed, "target_reached": step is not None, "stop_step": step,
                         "fences_broken_at_stop": broken, "contract": step is not None and not broken,
                         "tip_above_socket_base_at_release_mm": round(1000 * tip_at_release, 1),
                         "socket_largest_shift_mm": round(1000 * env.socket_moved, 1),
                         "contract_at_end": not unmet_at_end, "contract_unmet_at_end": unmet_at_end,
                         "goal_at_end": not goal_unmet_at_end, "goal_unmet_at_end": goal_unmet_at_end,
                         "scores_at_stop": {k: round(v, 3) for k, v in at.items()},
                         "scores_at_end": {k: round(v, 3) for k, v in end.items()}})
        met = sum(r["contract"] for r in rows)
        record["holes"][str(target)] = {"contract_met": met, "of": len(rows),
                                        "target_reached": sum(r["target_reached"] for r in rows),
                                        "contract_at_end": sum(r["contract_at_end"] for r in rows),
                                        "goal_at_end": sum(r["goal_at_end"] for r in rows),
                                        "fences": [str(f) for f in fences], "rows": rows}
        print(f"{str(target):26s}: target {sum(r['target_reached'] for r in rows)}/{len(rows)}, contract {met}/{len(rows)}; "
              f"broken at stop: {sorted({f for r in rows for f in r['fences_broken_at_stop']})}; "
              f"socket shift max {max(r['socket_largest_shift_mm'] for r in rows)} mm; at the end: contract "
              f"{sum(r['contract_at_end'] for r in rows)}/{len(rows)}, goal {sum(r['goal_at_end'] for r in rows)}/{len(rows)}", flush=True)
    base.close()
    OUT.write_text(json.dumps(record, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
