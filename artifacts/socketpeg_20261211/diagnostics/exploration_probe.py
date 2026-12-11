"""Diagnostic, not an experiment: does random exploration ever see the securing reward?

Written after the frozen protocol's Stage 3 failed (STAGE3_FINDING.md), to explain why. It changes
nothing and is not a result of the protocol.

For each start distance k, the left hand is first moved, gripper open, to the point k mm back from the
socket's grasp point along the 45-degree approach line. The frozen handoff is 60 mm back. Then come 40
uniformly random actions, the exploration SAC begins with. Recorded per episode: the best secured
score, the closest approach to the grasp point, and the peak pinch force of the weaker finger. Training
scenes 0-7 (cached handoffs, as in training), random generator seed 0.

Writes exploration_probe.json beside this script (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python artifacts/socketpeg_20261211/diagnostics/exploration_probe.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.envs.socket_hole_env import SocketHoleEnv, load_spec

torch.set_num_threads(1)

OUT = Path(__file__).resolve().parent / "exploration_probe.json"
BACK = np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5)])      # away from the socket along the approach
DISTANCES_MM = (0, 15, 30, 45, 60)
SCENES = range(8)
SECURED = "secured(socket,left)"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    env = SocketHoleEnv(load_spec("artifacts/socket/hole_spec.json"))
    rng = np.random.default_rng(0)
    rows = []
    for back_mm in DISTANCES_MM:
        for scene in SCENES:
            env.reset(seed=scene)
            start = prim.left_grasp_point(env._obs) + BACK * back_mm / 1000
            env._obs = prim.move(env._env, env._obs, "left", start, scale=0.3, tol=0.002)
            env._hold = {arm: prim.tcp(env._obs, arm) for arm in prim.ARMS}
            best, closest, pinch = 0.0, float("inf"), 0.0
            for _ in range(40):
                _obs, _reward, _term, _trunc, info = env.step(rng.uniform(-1.0, 1.0, 4))
                best = max(best, info["scores"][SECURED])
                closest = min(closest, float(np.linalg.norm(prim.tcp(env._obs, "left")
                                                            - prim.left_grasp_point(env._obs)) * 1000))
                pinch = max(pinch, float(min(prim.pinch(env._obs, "left"))))
            rows.append({"start_mm_back": back_mm, "scene": scene, "best_secured_score": best,
                         "closest_mm": closest, "peak_pinch_n": pinch})
        chosen = [r for r in rows if r["start_mm_back"] == back_mm]
        print(f"start {back_mm:2d} mm back: secured >= 0.8 in {sum(r['best_secured_score'] >= 0.8 for r in chosen)}/8, "
              f">= 0.2 in {sum(r['best_secured_score'] >= 0.2 for r in chosen)}/8; closest "
              f"{min(r['closest_mm'] for r in chosen):.0f} mm", flush=True)
    env.close()
    OUT.write_text(json.dumps({"distances_mm": list(DISTANCES_MM), "scenes": list(SCENES), "rows": rows}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
