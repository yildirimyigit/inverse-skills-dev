"""Stage 0 for SocketPeg-v1: is the scene what the experiment needs, and what does secured mean?

  A  library and model: on each scene, the forward skill (insert) and then the intended inverse
     with the scripted securing grasp in the hole. After every step the measured Boolean state is
     compared with the symbolic model's prediction; the inverse must restore the start robustly.
  B  the asymmetry: after the forward skill, extract(peg,right) with the left hand at rest. The
     socket must leave home (in_region(socket,home) robustly false).
  C  does secured(socket,left) predict a successful extraction, or only detect contact? From the
     peg in the socket, the left hand grips with an offset (along y and z) and a grip command from
     firm (about 40 N per finger) down to a bare touch (0 N). Then extract(peg,right) runs. Success:
     the peg is out (in_socket robustly false) and the socket is home (robustly true). Each grip's
     secured score is compared with the outcome, and the sweep is the evidence for the threshold.
  D  numerics: B again at ManiSkill's default 100 Hz and 15 solver iterations. Documents that the
     task's physics needs the converged setting (feasibility report §2.2).

Writes artifacts/socket/stage0_gate.json (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python scripts/socket_stage0_gate.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_domain as sdm
from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE

INVERSE = (("approach(socket,left)", prim.approach_left), ("grasp(socket,left)", prim.grasp_left),
           ("extract(peg,right)", prim.extract), ("place(peg,src,right)", prim.place),
           ("retreat(right)", prim.retreat_right), ("release(socket,left)", prim.release_left))
# C: grip commands and the force each gives on the 60 mm socket (finger target vs. contact), and offsets
GRIPS = {-1.0: 40.0, -0.5: 27.5, 0.0: 15.0, 0.3: 7.5, 0.36: 6.0, 0.44: 4.0, 0.5: 2.5, 0.6: 0.0}
OFFSETS_Y = (-0.015, 0.0, 0.010, 0.020)
OFFSETS_Z = (-0.010, 0.0, 0.010)


def make(params=None):
    return gym.make("SocketPeg-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                    sim_backend="cpu", params=params or {})


def scores(obs) -> dict[str, float]:
    return {k: float(r.score) for k, r in spr.registry().evaluate_all(prim.obs_to_scene(obs)).items()}


def part_a(env, seeds) -> list[dict]:
    domain = sdm.domain(extra_actions=[sdm.scripted_secure()])
    actions = {a.name: a for a in domain.actions}
    rows = []
    for seed in seeds:
        obs = prim.reset(env, seed)
        start = hp.symbolic_state(scores(obs))
        obs = prim.forward_insert(env, obs)
        after_forward = scores(obs)
        predicted = hp.symbolic_state(after_forward)
        steps = []
        for name, motion in INVERSE:
            predicted = domain.apply(predicted, actions[name])
            obs = motion(env, obs)
            s = scores(obs)
            steps.append({"action": name, "divergence": sorted((predicted - {sdm.HOLDING}) ^ hp.symbolic_state(s)),
                          "uncertain": {k: round(v, 3) for k, v in s.items() if ROBUST_FALSE < v < ROBUST_TRUE}})
        final = scores(obs)
        restored = all((final[k] >= ROBUST_TRUE) == (k in start) and (final[k] <= ROBUST_FALSE) == (k not in start)
                       for k in final)
        rows.append({"seed": seed, "start": sorted(start), "after_forward": sorted(hp.symbolic_state(after_forward)),
                     "steps": steps, "restored_robustly": restored, "final_scores": final,
                     "socket_shift_mm": float(np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000)})
        print(f"A seed {seed}: restored {restored}; divergent steps "
              f"{sum(bool(s['divergence']) for s in steps)}; uncertain {sum(bool(s['uncertain']) for s in steps)}", flush=True)
    return rows


def part_b(env, seeds, label="B") -> list[dict]:
    rows = []
    for seed in seeds:
        obs = prim.reset(env, seed)
        obs = prim.forward_insert(env, obs)
        before = scores(obs)
        obs = prim.extract(env, obs)
        after = scores(obs)
        rows.append({"seed": seed, "home_before": before["in_region(socket,home)"],
                     "home_after": after["in_region(socket,home)"], "in_socket_after": after["in_socket(peg)"],
                     "socket_shift_mm": float(np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000),
                     "socket_left_home": after["in_region(socket,home)"] <= ROBUST_FALSE})
        print(f"{label} seed {seed}: socket shift {rows[-1]['socket_shift_mm']:.0f} mm, home score after "
              f"{after['in_region(socket,home)']:.2f}, peg in socket after {after['in_socket(peg)']:.2f}", flush=True)
    return rows


def part_c(env, seeds) -> list[dict]:
    rows = []
    for seed, (dy, dz), (grip, force) in itertools.product(seeds, itertools.product(OFFSETS_Y, OFFSETS_Z), GRIPS.items()):
        obs = prim.reset(env, seed, {"peg_inserted": True})
        obs = prim.approach_left(env, obs)
        obs = prim.move(env, obs, "left", prim.left_grasp_point(obs) + np.array([0.0, dy, dz]), scale=0.3, tol=0.002)
        obs = prim.set_gripper(env, obs, "left", grip)
        before = scores(obs)
        pinch = prim.pinch(obs, "left")
        obs = prim.extract(env, obs)
        after = scores(obs)
        success = after["in_socket(peg)"] <= ROBUST_FALSE and after["in_region(socket,home)"] >= ROBUST_TRUE
        rows.append({"seed": seed, "offset_mm": [0.0, dy * 1000, dz * 1000], "grip_command": grip,
                     "nominal_force_N": force, "pinch_N": [float(p) for p in pinch],
                     "secured_score": before["secured(socket,left)"], "home_before": before["in_region(socket,home)"],
                     "contact": bool(np.max(pinch) > 0.5),
                     "peg_out": after["in_socket(peg)"] <= ROBUST_FALSE, "home_after": after["in_region(socket,home)"],
                     "socket_shift_mm": float(np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000),
                     "extraction_succeeded": bool(success)})
        r = rows[-1]
        print(f"C seed {seed} dy {dy*1000:+.0f} dz {dz*1000:+.0f} grip {grip:+.1f}: pinch {np.round(pinch, 1)} "
              f"secured {r['secured_score']:.2f} -> success {success} (shift {r['socket_shift_mm']:.0f} mm)", flush=True)
    return rows


def confusion(rows) -> dict:
    def cell(sel):
        chosen = [r for r in rows if sel(r)]
        return {"n": len(chosen), "succeeded": sum(r["extraction_succeeded"] for r in chosen)}
    return {
        "secured_robustly_true": cell(lambda r: r["secured_score"] >= ROBUST_TRUE),
        "secured_uncertain": cell(lambda r: ROBUST_FALSE < r["secured_score"] < ROBUST_TRUE),
        "secured_robustly_false": cell(lambda r: r["secured_score"] <= ROBUST_FALSE),
        "contact_but_robustly_false": cell(lambda r: r["contact"] and r["secured_score"] <= ROBUST_FALSE),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("artifacts/socket/stage0_gate.json"))
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=list(range(10)))
    ap.add_argument("--sweep-seeds", type=lambda s: [int(x) for x in s.split(",")], default=[100, 101, 102])
    ap.add_argument("--parts", default="ABCD")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; results are never overwritten")
    started = time.time()
    record: dict = {"seeds": args.seeds, "sweep_seeds": args.sweep_seeds}
    env = make()
    if "A" in args.parts:
        record["A"] = part_a(env, args.seeds)
    if "B" in args.parts:
        record["B"] = part_b(env, args.seeds)
    if "C" in args.parts:
        record["C"] = part_c(env, args.sweep_seeds)
        record["C_confusion"] = confusion(record["C"])
        print("C:", json.dumps(record["C_confusion"]))
    env.close()
    if "D" in args.parts:
        default_env = make({"sim_freq": 100, "solver_iters": 15})
        record["D_default_numerics"] = part_b(default_env, args.seeds[:3], label="D")
        default_env.close()
    summary = {}
    if "A" in record:
        summary["A_restored"] = f"{sum(r['restored_robustly'] for r in record['A'])}/{len(record['A'])}"
        summary["A_divergent_steps"] = sum(bool(s["divergence"]) for r in record["A"] for s in r["steps"])
    if "B" in record:
        summary["B_socket_left_home"] = f"{sum(r['socket_left_home'] for r in record['B'])}/{len(record['B'])}"
    if "D_default_numerics" in record:
        summary["D_socket_left_home_at_default"] = (f"{sum(r['socket_left_home'] for r in record['D_default_numerics'])}"
                                                    f"/{len(record['D_default_numerics'])}")
    record["summary"] = summary
    record["minutes"] = round((time.time() - started) / 60, 1)
    print("summary:", json.dumps(summary))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
