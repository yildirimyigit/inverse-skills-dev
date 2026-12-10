"""Bimanual: the simulation-frequency sensitivity, reconciled (one denominator per table, one source per
number). Requested 2026-12-10, before the final report.

Part 1, the frozen environment. SocketPeg-v1 as frozen (§3 of BIMANUAL_DRAFT.md), with only the
simulation frequency and solver iterations changed, on the same 10 scenes (Stage 0's seeds 0-9) at
each setting:
  insertion           the scripted forward insertion leaves the peg robustly in the socket
  pad force           with the peg inserted and the hands away, each pad's contact force on the peg,
                      against the spring's nominal 10 N (k * preload)
  unsecured           the library's extract with the left hand away (Stage 0 part B): the socket's
                      largest rise during the pull, and whether it ends robustly off home
  secured             the scripted securing grasp, then extract (Stage 0 part C's success): the peg
                      robustly out and the socket robustly home; and the largest rise
Each scene runs from a fresh reset; the three settings use identical scene seeds.

Part 2, the feasibility spike's own numbers, re-tabulated on one denominator. The spike ran its two
alternative settings on 6 configurations (3 socket positions x 2 seeds); its nominal 500 Hz set
contains those same 6, which are picked out here. Nothing is rerun. Its criteria: "lifted" is a rise of
at least 10 mm; "functional" means the peg came out, the socket rose less than 10 mm and ended within
5 mm of home.

Run from the repository root with PYTHONNOUSERSITE=1. Writes sensitivity.json, never overwriting it.
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import inverse_skills.envs  # noqa: F401
from inverse_skills.envs import socket_env as geo
from inverse_skills.envs import socket_executive as ex
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE

HERE = Path(__file__).parent
OUT = HERE / "sensitivity.json"
SPIKE = Path("artifacts/feasibility_20261209/bimanual")
SEEDS = range(10)
SETTINGS = {"100 Hz / 15 (ManiSkill default)": (100, 15), "500 Hz / 50 (frozen)": (500, 50),
            "1000 Hz / 100": (1000, 100)}
LIFTED_MM = 10.0


class RiseWatch(gym.Wrapper):
    """The socket's largest rise above its home height since the last `start()`."""

    rise = 0.0

    def start(self):
        self.rise = 0.0

    def step(self, action):
        obs, *rest = self.env.step(action)
        self.rise = max(self.rise, float(prim.socket_pos(obs)[2] - prim.home(obs)[2]))
        return obs, *rest


def pad_forces(env) -> list[float]:
    u = env.unwrapped
    forces = []
    for name in ("pad_l", "pad_r"):
        f = u.scene.get_pairwise_contact_forces(u.socket.links_map[name], u.peg)
        forces.append(float(np.linalg.norm(f.squeeze(0).cpu().numpy())))
    return forces


def frozen_env_row(env, seed: int) -> dict:
    obs = prim.forward_insert(env, prim.reset(env, seed))
    s = ex.scores(obs)
    row = {"seed": seed, "inserted": s["in_socket(peg)"] >= ROBUST_TRUE, "pad_force_N": [round(f, 2) for f in pad_forces(env)]}
    env.start()
    obs = prim.extract(env, obs)
    s = ex.scores(obs)
    row["unsecured"] = {"max_rise_mm": round(1000 * env.rise, 1), "lifted": 1000 * env.rise >= LIFTED_MM,
                        "off_home": s["in_region(socket,home)"] <= ROBUST_FALSE}
    obs = prim.forward_insert(env, prim.reset(env, seed))
    obs = prim.grasp_left(env, prim.approach_left(env, obs))
    secured = ex.scores(obs)["secured(socket,left)"]
    env.start()
    obs = prim.extract(env, obs)
    s = ex.scores(obs)
    row["secured"] = {"secured_score": round(secured, 3), "max_rise_mm": round(1000 * env.rise, 1),
                      "succeeded": s["in_socket(peg)"] <= ROBUST_FALSE and s["in_region(socket,home)"] >= ROBUST_TRUE}
    return row


def spike_table() -> dict:
    sets = json.loads((SPIKE / "spike_numerics.json").read_text())["sets"]
    configs = sorted({(round(r["socket_xy"][0], 4), round(r["socket_xy"][1], 4), r["seed"])
                      for r in next(iter(sets.values()))["rows"]})
    nominal = [r for r in json.loads((SPIKE / "spike_nominal.json").read_text())["rows"]
               if (round(r["socket_xy"][0], 4), round(r["socket_xy"][1], 4), r["seed"]) in configs]
    table = {}
    for name, rows in (("500 Hz / 50 (nominal set, same 6)", nominal),
                       *((k, v["rows"]) for k, v in sets.items())):
        unsecured = [r for r in rows if r["kind"] == "unsecured"]
        secured = [r for r in rows if r["kind"] == "secured"]
        table[name] = {
            "configurations": len(unsecured),
            "unsecured_lifted": sum(r["socket"]["max_rise_mm"] >= LIFTED_MM for r in unsecured),
            "secured_functional": sum(bool(r.get("ok_functional")) for r in secured),
            "secured_max_rise_mm": max(r["socket"]["max_rise_mm"] for r in secured),
        }
    return {"configurations": [list(c) for c in configs], "table": table}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    record = {"seeds": list(SEEDS), "lifted_mm": LIFTED_MM, "nominal_pad_force_N": geo.PAD_K * geo.PRELOAD,
              "frozen_env": {}, "spike": spike_table()}
    for name, (freq, iters) in SETTINGS.items():
        env = RiseWatch(gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                                 sim_backend="cpu", params={"sim_freq": freq, "solver_iters": iters}))
        rows = [frozen_env_row(env, seed) for seed in SEEDS]
        env.close()
        forces = [f for r in rows for f in r["pad_force_N"]]
        summary = {
            "scenes": len(rows),
            "inserted": sum(r["inserted"] for r in rows),
            "pad_force_N": [round(min(forces), 2), round(float(np.median(forces)), 2), round(max(forces), 2)],
            "unsecured_lifted": sum(r["unsecured"]["lifted"] for r in rows),
            "unsecured_off_home": sum(r["unsecured"]["off_home"] for r in rows),
            "secured_robustly": sum(r["secured"]["secured_score"] >= ROBUST_TRUE for r in rows),
            "secured_succeeded": sum(r["secured"]["succeeded"] for r in rows),
            "secured_max_rise_mm": max(r["secured"]["max_rise_mm"] for r in rows),
        }
        record["frozen_env"][name] = {"summary": summary, "rows": rows}
        print(f"{name}: {summary}", flush=True)
    for name, row in record["spike"]["table"].items():
        print(f"spike {name}: {row}")
    OUT.write_text(json.dumps(record, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
