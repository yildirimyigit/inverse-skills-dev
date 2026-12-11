"""Stage 3 for SocketPeg-v1, second attempt: the first attempt's training with a training-only start
curriculum (artifacts/socketpeg_20261211/v2_curriculum/PROTOCOL_V2.md, frozen before training).

The first attempt's script, socket_stage3_train.py, stays as it was. This one imports from it, so
these are identical by construction: the validation episode and how it is judged, the summaries, the
SAC settings, the scenes for training and validation, and the selection rule (the highest C_exec, the
earliest among equals).

What differs:
  curriculum   training episodes only (SocketHoleEnv start_curriculum): the open left hand starts
               a fraction u of the way from the socket's grasp point (u = 0) to the handoff (u = 1),
               u uniform in [0, p], with p = min(1, interactions / --curriculum-interactions)
  budget       150,000 interactions, validation every 5,000 (30 checkpoints, all kept). Which
               checkpoints selection may use, those up to 60,000 or all, is decided afterwards by
               the budget rule of PROTOCOL_V2.md, which looks at all four main runs
  test         not run here, because the selected checkpoint depends on that rule. It runs once,
               afterwards, in socket_stage3_test.py, on the new test scenes
  recorded     at every validation, the training episodes since the last one: their curriculum starts,
               how many reached the target, broke a fence, and how far they moved the socket

Validation is unchanged: fresh handoffs at the 60 mm pre-grasp, scenes 500-519.

Outputs under <out-dir>/<reward>_seed<k>_<start time>/: config.json, summary.json, ckpt_<n>.zip at
every validation, sac_hole_final.zip.
Run: PYTHONNOUSERSITE=1 python scripts/socket_stage3_train_v2.py --seed 0 --reward with_fences --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

import socket_stage3_train as v1           # the first attempt's script, beside this one

from inverse_skills.envs import socket_skill_io as skill_io
from inverse_skills.envs.socket_hole_env import SocketHoleEnv, load_spec
from inverse_skills.operators.hole_planner import spec_target

torch.set_num_threads(1)

BUDGETS = (60_000, 150_000)             # the primary budget, and the one the budget rule may extend to


class Curriculum(BaseCallback):
    """p = min(1, interactions / span): how far back from the grasp point a training episode may start."""

    def __init__(self, env: SocketHoleEnv, span: int):
        super().__init__()
        self.env = env
        self.span = span

    def _on_step(self) -> bool:
        self.env.set_curriculum(min(1.0, self.num_timesteps / self.span))
        return True


def training_window(episodes: list[dict]) -> dict:
    """The training episodes between two validations."""
    if not episodes:
        return {"episodes": 0}
    near = [e for e in episodes if e["curriculum_u"] >= 0.9]          # started near the real handoff
    return {
        "episodes": len(episodes),
        "mean_u": float(np.mean([e["curriculum_u"] for e in episodes])),
        "curriculum_fallbacks": sum(not e["curriculum_start_valid"] for e in episodes),
        "target_reached": float(np.mean([e["first_satisfied_step"] is not None for e in episodes])),
        "target_reached_from_u_at_least_0.9": (float(np.mean([e["first_satisfied_step"] is not None for e in near]))
                                               if near else None),
        "episodes_from_u_at_least_0.9": len(near),
        "fence_broken": float(np.mean([e["fence_broken_steps"] > 0 for e in episodes])),
        "median_max_socket_shift_mm": float(np.median([e["max_socket_shift_mm"] for e in episodes])),
    }


class Validate(BaseCallback):
    """Every `every` interactions: validate (the first attempt's rollout), keep the checkpoint, and
    record the training episodes since the last validation."""

    def __init__(self, train_env: SocketHoleEnv, eval_env: SocketHoleEnv, every: int, run_dir: Path):
        super().__init__()
        self.train_env = train_env
        self.eval_env = eval_env
        self.every = every
        self.run_dir = run_dir
        self.history: list[dict] = []
        self._seen = 0

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every:
            return True
        finished = self.train_env.episodes[self._seen:-1]       # the last one is still running
        self._seen = len(self.train_env.episodes) - 1
        stats = v1.rollout(self.eval_env, v1.VALIDATION_SEEDS, v1.sac_policy(self.model))
        stats["timesteps"] = self.num_timesteps
        stats["training_window"] = training_window(finished)
        stats["curriculum_progress"] = self.train_env.curriculum_progress
        self.model.save(self.run_dir / f"ckpt_{self.num_timesteps}")
        self.history.append(stats)
        w = stats["training_window"]
        print(f"  {self.num_timesteps:>6} | training: p {stats['curriculum_progress']:.2f}, {w['episodes']} episodes, "
              f"target {w.get('target_reached', 0):.0%}, fence broken {w.get('fence_broken', 0):.0%} | validation: "
              f"target {stats['reached_rate']:.0%}, C_exec {stats['contract_rate_at_stop']:.0%}, a fence not held at "
              f"the stop {stats['episodes_with_a_fence_not_held_at_stop']}/20, socket shift at the stop (median) "
              f"{stats['median_socket_shift_at_stop_mm']:.1f} mm", flush=True)
        return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reward", choices=sorted(v1.REWARDS), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--timesteps", type=int, default=BUDGETS[-1])
    ap.add_argument("--eval-every", type=int, default=5_000)
    ap.add_argument("--curriculum-interactions", type=int, default=30_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--spec", type=Path, default=Path("artifacts/socket/hole_spec.json"))
    args = ap.parse_args()
    spec = load_spec(args.spec)
    target = spec_target(spec)
    print(f"hole: target {target}, reward {args.reward}, curriculum over {args.curriculum_interactions} interactions")

    run_dir = args.out_dir / f"{args.reward}_seed{args.seed}_{int(time.time())}"
    run_dir.mkdir(parents=True)              # fails, rather than share a folder with another run
    (run_dir / "config.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "seed": args.seed, "reward": args.reward,
        "fence_reward": v1.REWARDS[args.reward], "timesteps": args.timesteps, "eval_every": args.eval_every,
        "curriculum_interactions": args.curriculum_interactions, "budgets": list(BUDGETS),
        "device": args.device, "spec": str(args.spec), "spec_sha256": v1.sha256(args.spec), "target": target.to_dict(),
        "sac": v1.SAC_SETTINGS, "seeds": {"train": list(v1.TRAIN_SEEDS), "validation": list(v1.VALIDATION_SEEDS)},
        "curriculum": "training only: u ~ U[0, p], p = min(1, interactions / curriculum_interactions); the start is "
                      "grasp point + u (handoff - grasp point), the left hand open; validation: the handoff",
        "selection": "the highest contract_rate_at_stop (C_exec), the earliest checkpoint among equals, among the "
                     "checkpoints the budget rule allows (PROTOCOL_V2.md)",
    }, indent=2))

    train_env = SocketHoleEnv(spec, seed_pool=v1.TRAIN_SEEDS, fence_reward=v1.REWARDS[args.reward],
                              start_curriculum=True)
    exact_env = SocketHoleEnv(spec, exact_handoff=True, fence_reward=v1.REWARDS[args.reward])

    print("reference on the validation scenes: the scripted securing controller")
    reference = v1.rollout(exact_env, v1.VALIDATION_SEEDS, skill_io.scripted_secure)
    print(f"  C_exec {reference['contract_rate_at_stop']:.0%}, reached {reference['reached_rate']:.0%}", flush=True)

    model = SAC("MlpPolicy", train_env, verbose=0, seed=args.seed, device=args.device, **v1.SAC_SETTINGS)
    validator = Validate(train_env, exact_env, args.eval_every, run_dir)
    print(f"training SAC for {args.timesteps} interactions ({args.device})", flush=True)
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps,
                callback=[Curriculum(train_env, args.curriculum_interactions), validator])
    minutes = (time.perf_counter() - started) / 60.0
    model.save(run_dir / "sac_hole_final")
    train_env.close()
    exact_env.close()

    history = validator.history
    selections = {}
    for budget in BUDGETS:
        chosen = v1.select([h for h in history if h["timesteps"] <= budget])
        selections[str(budget)] = {"checkpoint": f"ckpt_{chosen['timesteps']}",
                                   **{k: chosen[k] for k in ("timesteps", "contract_rate_at_stop", "reached_rate")}}
    firsts = {budget: {"contract_at_90": next((h["timesteps"] for h in history if h["timesteps"] <= budget
                                                and h["contract_rate_at_stop"] >= 0.9), None),
                       "target_at_90": next((h["timesteps"] for h in history if h["timesteps"] <= budget
                                              and h["reached_rate"] >= 0.9), None)} for budget in BUDGETS}
    print(f"\ntrained in {minutes:.1f} min")
    for budget, chosen in selections.items():
        print(f"  budget {budget}: selected {chosen['checkpoint']}, C_exec {chosen['contract_rate_at_stop']:.0%}")
    checkpoints = sorted(run_dir.glob("*.zip"))
    (run_dir / "summary.json").write_text(json.dumps({
        "reward": args.reward,
        "seed": args.seed,
        "minutes": minutes,
        "spec": spec,
        "target": target.to_dict(),
        "checkpoints": {p.stem: {"path": str(p), "sha256": v1.sha256(p)} for p in checkpoints},
        "reference_scripted": reference,
        "selections": selections,
        "firsts": {str(b): f for b, f in firsts.items()},
        "history": history,
        "training_episodes": validator.train_env.episodes,
    }, indent=2))
    print(f"wrote {run_dir}/summary.json")


if __name__ == "__main__":
    main()
