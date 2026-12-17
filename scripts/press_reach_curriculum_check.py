"""Option B's pre-check, before its protocol is frozen: do the curriculum's starts work, and does random
exploration find the target with the contract held from the curriculum's easy end?

As SocketPeg v2's curriculum_check.py, for the reaching handoff (artifacts/press_reach_train_20261217/
PROTOCOL_B.md §2). On the training scenes 9000-9031 (cached handoffs), with PressReachCurriculumEnv and u
set directly:

  starts       every scene x u in {0, 0.25, 0.5, 0.75, 1}: the start meets every handoff condition
               robustly (no fallback), and the socket is where it was at the handoff (u = 1, where the
               hand barely moves): its shift from home differs by at most 1 mm
  exploration  uniform random actions, as SAC's first 10,000 decisions, for 40 decisions: 10 episodes per
               scene at u = 0 and 5 at u = 0.25, 0.5 and 0.75. Recorded per episode: the target reached,
               the contract at the first target (the training script's discovery), the fences broken.

Gates, fixed before the check runs:
  G1  every start valid: 160/160, and the socket undisturbed by the slide in all
  G2  at u = 0, at least 1% of random episodes reach the target with every fence held (A's full handoff:
      0 of 1,000, feasibility study part XP)

Writes <out>/precheck.json (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_curriculum_check.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs.press_hole_env import PressHoleEnv, load_spec
from inverse_skills.envs.press_reach_curriculum import PressReachCurriculumEnv

torch.set_num_threads(1)

SPEC = Path("artifacts/press_reach_20261217/stage12/hole_spec.json")
TRAIN_SEEDS = tuple(range(9000, 9032))
START_US = (0.0, 0.25, 0.5, 0.75, 1.0)
EXPLORE = {0.0: 10, 0.25: 5, 0.5: 5, 0.75: 5}         # u: random episodes per scene
SHIFT_MM = 1.0
G2_RATE = 0.01


def start_row(env, seed: int, u: float) -> dict:
    env._fixed_u = u
    try:
        _obs, info = env.reset(seed=seed)
    finally:
        env._fixed_u = None
    raw = env._obs
    s = info["scores"]
    return {"seed": seed, "u": u, "start_valid": info["curriculum_start_valid"], "handoff_valid": info["handoff_valid"],
            # from the nominal start: hover + u (waiting pose - hover), the waiting pose 165 mm back at the same height
            "hand_error_mm": float(np.linalg.norm(prim.tcp(raw, "left") - prim.hover_point(raw)
                                                  - u * (pr.WAIT_OFFSET - [0.0, 0.0, prim.HOVER])) * 1000)
            if info["curriculum_start_valid"] else None,
            "scores": {env.target.atom: s[env.target.atom], **{f.atom: s[f.atom] for f in env.fences}},
            "physics": PressHoleEnv.physics(raw)}


def explore_row(env, seed: int, u: float, rng) -> dict:
    env._fixed_u = u
    try:
        env.reset(seed=seed)
    finally:
        env._fixed_u = None
    for _ in range(env.max_steps):
        env.step(rng.uniform(-1.0, 1.0, size=3).astype(np.float32))
    record = env.episodes[-1]
    return {k: record[k] for k in ("seed", "curriculum_u", "curriculum_start_valid", "first_satisfied_step",
                                   "contract_at_first_target", "fence_broken_steps", "fence_penalty_steps",
                                   "max_socket_shift_mm", "return")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=lambda s: tuple(int(x) for x in s.split(",")), default=TRAIN_SEEDS,
                    help="for a smoke test only")
    ap.add_argument("--episodes-scale", type=float, default=1.0, help="for a smoke test only")
    args = ap.parse_args()
    out = args.out / "precheck.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    started = time.time()
    env = PressReachCurriculumEnv(load_spec(SPEC), seed_pool=args.seeds)

    starts = [start_row(env, seed, u) for seed in args.seeds for u in START_US]
    at_handoff = {r["seed"]: r["physics"]["socket_shift_mm"] for r in starts if r["u"] == 1.0}
    for r in starts:
        r["shift_change_mm"] = r["physics"]["socket_shift_mm"] - at_handoff[r["seed"]]
    print(f"starts: {sum(r['start_valid'] for r in starts)}/{len(starts)} valid; largest hand error "
          f"{max(r['hand_error_mm'] or 0 for r in starts):.1f} mm; largest socket shift change "
          f"{max(abs(r['shift_change_mm']) for r in starts):.2f} mm", flush=True)

    rng = np.random.default_rng(0)
    explored = {}
    for u, per_scene in EXPLORE.items():
        n = max(1, round(per_scene * args.episodes_scale))
        rows = [explore_row(env, seed, u, rng) for seed in args.seeds for _ in range(n)]
        explored[str(u)] = {
            "episodes": len(rows),
            "fallbacks": sum(not r["curriculum_start_valid"] for r in rows),
            "reached_target": sum(r["first_satisfied_step"] is not None for r in rows),
            "contract_valid": sum(r["contract_at_first_target"] is True for r in rows),
            "contract_valid_rate": sum(r["contract_at_first_target"] is True for r in rows) / len(rows),
            "episodes_with_a_fence_broken": sum(r["fence_broken_steps"] > 0 for r in rows),
            "episodes_with_fence_penalty": sum(r["fence_penalty_steps"] > 0 for r in rows),
            "rows": rows,
        }
        e = explored[str(u)]
        print(f"u = {u}: {e['episodes']} random episodes, target {e['reached_target']}, with contract "
              f"{e['contract_valid']} ({e['contract_valid_rate']:.1%}), a fence broken in "
              f"{e['episodes_with_a_fence_broken']}, fallbacks {e['fallbacks']}", flush=True)
    env.close()

    g1 = all(r["start_valid"] for r in starts) and all(abs(r["shift_change_mm"]) <= SHIFT_MM for r in starts)
    g2 = explored["0.0"]["contract_valid_rate"] >= G2_RATE
    print(f"G1 (every start valid, socket undisturbed): {'PASS' if g1 else 'FAIL'}")
    print(f"G2 (u = 0: contract-valid in >= {G2_RATE:.0%} of random episodes): {'PASS' if g2 else 'FAIL'}")
    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seeds": list(args.seeds), "start_us": list(START_US), "explore": EXPLORE,
                               "gates": {"G1": g1, "G2": g2}, "starts": starts, "exploration": explored,
                               "minutes": round((time.time() - started) / 60, 1)}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
