"""Before training (PROTOCOL_V2.md §2): do the curriculum's starts meet the handoff conditions?

For every training scene (0-31) and u in {0, 0.25, 0.5, 0.75, 1}, the hole environment's own
curriculum move (`SocketHoleEnv._curriculum_start`) runs from the cached handoff. At the start it
leaves, every handoff condition of the hole spec must hold robustly:
  * the target not yet met: secured(socket,left) robustly false (score <= 0.2);
  * the fences held: in_region(socket,home) and in_socket(peg) robustly true;
  * the other conditions: gripper_open(left), tcp_near(socket,left) robustly true.
Also recorded: the socket's shift from home and the left fingers' pinch forces at the start.

Pass: every one of the 160 starts meets every condition. Otherwise training does not start.
Writes curriculum_check.json beside this script (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python artifacts/socketpeg_20261211/v2_curriculum/curriculum_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.envs.socket_hole_env import SocketHoleEnv, load_spec
from inverse_skills.operators.literals import robustly_unmet

torch.set_num_threads(1)

OUT = Path(__file__).resolve().parent / "curriculum_check.json"
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
SCENES = range(32)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    env = SocketHoleEnv(load_spec("artifacts/socket/hole_spec.json"), start_curriculum=True)
    rows = []
    for scene in SCENES:
        for u in FRACTIONS:
            obs, _attempts, valid_handoff = env._cached_handoff(scene)
            full_mm = float(np.linalg.norm(prim.tcp(obs, "left") - prim.left_grasp_point(obs)) * 1000)
            obs, _u, start_valid = env._curriculum_start(obs, scene, u=u)
            scores = env.scores(obs)
            unmet = [str(l) for l in robustly_unmet(env.handoff, scores)]
            rows.append({
                "scene": scene, "u": u, "handoff_valid": bool(valid_handoff), "start_valid": start_valid,
                "unmet": unmet, "handoff_distance_mm": full_mm,
                "start_distance_mm": float(np.linalg.norm(prim.tcp(obs, "left") - prim.left_grasp_point(obs)) * 1000),
                "socket_shift_mm": float(np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000),
                "pinch_n": [float(p) for p in prim.pinch(obs, "left")],
                "scores": {k: scores[k] for k in sorted(scores)},
            })
        print(f"scene {scene}: " + ", ".join(f"u={r['u']:.2f} {'ok' if r['start_valid'] else 'FAIL ' + str(r['unmet'])}"
                                             for r in rows[-len(FRACTIONS):]), flush=True)
    env.close()
    passed = all(r["start_valid"] and not r["unmet"] for r in rows)
    summary = {
        "starts": len(rows), "valid": sum(r["start_valid"] and not r["unmet"] for r in rows),
        "largest_secured_score": max(r["scores"]["secured(socket,left)"] for r in rows),
        "smallest_home_score": min(r["scores"]["in_region(socket,home)"] for r in rows),
        "smallest_in_socket_score": min(r["scores"]["in_socket(peg)"] for r in rows),
        "largest_socket_shift_mm": max(r["socket_shift_mm"] for r in rows),
        "largest_pinch_n": max(max(r["pinch_n"]) for r in rows),
        "handoff_distance_mm": [min(r["handoff_distance_mm"] for r in rows), max(r["handoff_distance_mm"] for r in rows)],
        "passed": passed,
    }
    print(json.dumps(summary, indent=1))
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("CURRICULUM CHECK:", "PASS" if passed else "FAIL")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
