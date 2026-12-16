"""SocketPress Stage 3: learn the press, HOLE[pressing(socket,left)], with SAC.

The protocol is artifacts/press_stage34_20261216/PROTOCOL.md (SocketPeg's Stage 3, socket_stage3_train.py,
with the press's hole environment, scenes and budget):

  training     SAC (stable-baselines3), learning starts at 1,000, batch 256, one gradient step per
               interaction, other settings default; 60,000 interactions; no curriculum; scenes
               7000-7031 with cached handoffs (press_hole_env.PressHoleEnv)
  validation   scenes 7100-7119 every 2,500 interactions, from fresh handoffs (`exact_handoff`): the
               policy for the 40-step horizon, judged where the executive would stop it, at the first
               state in which the target robustly holds (one execution, no retries). A checkpoint is
               kept at every validation.
  C_exec       at the stop, the target and every fence robustly hold; a target never reached fails
  selection    the highest C_exec, the earliest checkpoint among equals
  test         scenes 7200-7249, once, by the selected checkpoint

`--reward fence_free` is the ablation: the hole environment's reward without the fence terms.
Everything else, including validation and selection, is the same. The selection uses the contract,
so the fences still take part in selecting the fence-free checkpoint; the protocol states this, and
every checkpoint's fence breaches are recorded.

Recorded for every validation and test episode, over the skill's execution (from the handoff to the
stop, or all 40 steps if the target is never reached): each fence robustly broken (score at most 0.2)
and not robustly held (below 0.8), in steps; the socket's largest shift from home and largest rise;
whether the peg left the socket; at the stop, the press force and the hand's horizontal offset from the
press point. Also the scripted straight-down press (press_hole_env.scripted_press_down) on the
validation scenes, as a reference.

Outputs under <out-dir>/<reward>_seed<k>_<start time>/: config.json, summary.json, ckpt_<n>.zip at
every validation, sac_hole_best.zip (the selected checkpoint) and sac_hole_final.zip.

Run: PYTHONNOUSERSITE=1 python scripts/press_stage3_train.py --seed 0 --reward with_fences --out-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs.press_hole_env import PressHoleEnv, load_spec, scripted_press_down
from inverse_skills.operators.hole_planner import spec_target
from inverse_skills.operators.literals import ROBUST_FALSE

# SAC's small MLPs thrash across this machine's 20 cores: one thread is much faster.
torch.set_num_threads(1)

TRAIN_SEEDS = tuple(range(7000, 7032))
VALIDATION_SEEDS = tuple(range(7100, 7120))
TEST_SEEDS = tuple(range(7200, 7250))
SAC_SETTINGS = {"learning_starts": 1_000, "batch_size": 256, "train_freq": 1, "gradient_steps": 1}
REWARDS = {"with_fences": True, "fence_free": False}      # the value of PressHoleEnv's fence_reward
SPEC = Path("artifacts/press_stage12_20261216/hole_spec.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -- one episode, and how it is judged ------------------------------------------------------------


def episode(env: PressHoleEnv, seed: int, policy) -> dict:
    """The policy for the whole horizon from the fresh handoff of this scene. Index 0 is the handoff."""
    obs, start = env.reset(seed=seed)
    scores, measures = [start["scores"]], [start["physics"]]
    done = False
    while not done:
        obs, _reward, terminated, truncated, info = env.step(policy(obs))
        scores.append(info["scores"])
        measures.append(info["physics"])
        done = terminated or truncated
    row = {"seed": seed, "scene": seed + (start["prefix_attempts"] - 1) * 10_000,
           "handoff_valid": bool(start["handoff_valid"])}
    return {**row, **judge(scores, measures, env.target, env.fences)}


def judge(scores: list[dict], measures: list[dict], target, fences) -> dict:
    """The contract where the executive stops, and what happened to the fences on the way there."""
    stop = next((t for t, s in enumerate(scores) if target.robustly_holds(s[target.atom])), None)
    end = stop if stop is not None else len(scores) - 1
    executed = range(1, end + 1)                         # the control steps the executive would run
    at_stop = scores[end]
    broken = {str(f): sum(f.complement().robustly_holds(scores[t][f.atom]) for t in executed) for f in sorted(fences)}
    not_held = {str(f): sum(not f.robustly_holds(scores[t][f.atom]) for t in executed) for f in sorted(fences)}
    return {
        "stop_step": stop,
        "steps_executed": end,
        "contract_at_stop": stop is not None and all(f.robustly_holds(at_stop[f.atom]) for f in fences),
        "contract_at_40": all(l.robustly_holds(scores[-1][l.atom]) for l in (target, *fences)),
        "fences_broken_at_stop": [str(f) for f in sorted(fences) if f.complement().robustly_holds(at_stop[f.atom])],
        "fences_not_held_at_stop": [str(f) for f in sorted(fences) if not f.robustly_holds(at_stop[f.atom])],
        "socket_shift_at_stop_mm": measures[end]["socket_shift_mm"],
        "fence_broken_steps": broken,                    # robustly broken (score <= 0.2 for p)
        "fence_not_held_steps": not_held,                # not robustly held (score < 0.8 for p)
        "peg_left_socket": any(scores[t][pdm.PEG_IN] <= ROBUST_FALSE for t in executed),
        "max_socket_shift_mm": max((measures[t]["socket_shift_mm"] for t in executed), default=0.0),
        "max_socket_rise_mm": max((measures[t]["socket_rise_mm"] for t in executed), default=0.0),
        "press_force_at_stop_n": measures[end]["press_force_n"],
        "hand_offset_at_stop_mm": measures[end]["hand_offset_mm"],
        "target_score_at_stop": at_stop[target.atom],
        "scores_at_stop": {l.atom: at_stop[l.atom] for l in (target, *sorted(fences))},
    }


def summarize(episodes: list[dict], fences) -> dict:
    n = len(episodes)
    reached = [e for e in episodes if e["stop_step"] is not None]
    return {
        "contract_rate_at_stop": sum(e["contract_at_stop"] for e in episodes) / n,      # C_exec
        "reached_rate": len(reached) / n,
        "contract_rate_at_40": sum(e["contract_at_40"] for e in episodes) / n,
        "mean_steps": float(np.mean([e["steps_executed"] for e in episodes])),
        "episodes_with_a_fence_broken_at_stop": sum(bool(e["fences_broken_at_stop"]) for e in episodes),
        "episodes_with_a_fence_not_held_at_stop": sum(bool(e["fences_not_held_at_stop"]) for e in episodes),
        "median_socket_shift_at_stop_mm": float(np.median([e["socket_shift_at_stop_mm"] for e in episodes])),
        "episodes_with_a_fence_broken_during": sum(any(e["fence_broken_steps"].values()) for e in episodes),
        "fence_broken_steps": {str(f): sum(e["fence_broken_steps"][str(f)] for e in episodes) for f in sorted(fences)},
        "fence_not_held_steps": {str(f): sum(e["fence_not_held_steps"][str(f)] for e in episodes) for f in sorted(fences)},
        "episodes_peg_left_socket": sum(e["peg_left_socket"] for e in episodes),
        "max_socket_shift_mm": max(e["max_socket_shift_mm"] for e in episodes),
        "max_socket_rise_mm": max(e["max_socket_rise_mm"] for e in episodes),
        "median_press_force_at_stop_n": float(np.median([e["press_force_at_stop_n"] for e in reached])) if reached else None,
        "max_hand_offset_at_stop_mm": max((e["hand_offset_at_stop_mm"] for e in reached), default=None),
        "handoffs_valid": sum(e["handoff_valid"] for e in episodes),
        "episodes": episodes,
    }


def rollout(env: PressHoleEnv, seeds, policy) -> dict:
    return summarize([episode(env, seed, policy) for seed in seeds], env.fences)


def sac_policy(model):
    return lambda obs: model.predict(obs, deterministic=True)[0]


def select(history: list[dict]) -> dict:
    """The selected validation: the highest C_exec, the earliest among equals."""
    return max(history, key=lambda h: (h["contract_rate_at_stop"], -h["timesteps"]))


class Validate(BaseCallback):
    """Every `every` interactions: validate, keep the checkpoint, and keep the selected one."""

    def __init__(self, env: PressHoleEnv, every: int, run_dir: Path):
        super().__init__()
        self.env = env
        self.every = every
        self.run_dir = run_dir
        self.history: list[dict] = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every:
            return True
        stats = rollout(self.env, VALIDATION_SEEDS, sac_policy(self.model))
        stats["timesteps"] = self.num_timesteps
        self.model.save(self.run_dir / f"ckpt_{self.num_timesteps}")
        self.history.append(stats)
        if select(self.history) is stats:
            self.model.save(self.run_dir / "sac_hole_best")
            stats["saved"] = True
        print(f"  {self.num_timesteps:>6} interactions: C_exec {stats['contract_rate_at_stop']:.0%}, reached "
              f"{stats['reached_rate']:.0%}, steps {stats['mean_steps']:.1f}, fence broken during "
              f"{stats['episodes_with_a_fence_broken_during']}/{len(VALIDATION_SEEDS)}, largest socket shift "
              f"{stats['max_socket_shift_mm']:.1f} mm{'  <- selected so far' if stats.get('saved') else ''}", flush=True)
        return True


def same_measures(a: dict, b: dict) -> bool:
    keys = ("seed", "scene", "stop_step", "contract_at_stop", "contract_at_40", "target_score_at_stop")
    return [[e[k] for k in keys] for e in a["episodes"]] == [[e[k] for k in keys] for e in b["episodes"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reward", choices=sorted(REWARDS), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--timesteps", type=int, default=60_000)
    ap.add_argument("--eval-every", type=int, default=2_500)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--spec", type=Path, default=SPEC)
    args = ap.parse_args()
    spec = load_spec(args.spec)
    target = spec_target(spec)
    print(f"hole: target {target}, fences {spec['preserve']} {spec['preserve_absent']}, reward {args.reward}")

    run_dir = args.out_dir / f"{args.reward}_seed{args.seed}_{int(time.time())}"
    run_dir.mkdir(parents=True)              # fails, rather than share a folder with another run
    (run_dir / "config.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "seed": args.seed, "reward": args.reward,
        "fence_reward": REWARDS[args.reward], "timesteps": args.timesteps, "eval_every": args.eval_every,
        "device": args.device, "spec": str(args.spec), "spec_sha256": sha256(args.spec), "target": target.to_dict(),
        "sac": SAC_SETTINGS,
        "seeds": {"train": list(TRAIN_SEEDS), "validation": list(VALIDATION_SEEDS), "test": list(TEST_SEEDS)},
        "handoff": "training: cached handoffs; validation and test: fresh handoffs (exact_handoff)",
        "selection": "the highest contract_rate_at_stop (C_exec), the earliest checkpoint among equals",
        "pass": "the selected checkpoint's contract_rate_at_stop >= 0.9",
    }, indent=2))

    train_env = PressHoleEnv(spec, seed_pool=TRAIN_SEEDS, fence_reward=REWARDS[args.reward])
    exact_env = PressHoleEnv(spec, exact_handoff=True, fence_reward=REWARDS[args.reward])

    print("reference on the validation scenes: the scripted straight-down press")
    reference = rollout(exact_env, VALIDATION_SEEDS, scripted_press_down)
    print(f"  C_exec {reference['contract_rate_at_stop']:.0%}, reached {reference['reached_rate']:.0%}, "
          f"steps {reference['mean_steps']:.1f}", flush=True)

    model = SAC("MlpPolicy", train_env, verbose=0, seed=args.seed, device=args.device, **SAC_SETTINGS)
    validator = Validate(exact_env, args.eval_every, run_dir)
    print(f"training SAC for {args.timesteps} interactions ({args.device})", flush=True)
    started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=validator)
    minutes = (time.perf_counter() - started) / 60.0
    model.save(run_dir / "sac_hole_final")

    selected = select(validator.history)
    best = SAC.load(run_dir / "sac_hole_best", device=args.device)
    print(f"\nselected: {selected['timesteps']} interactions, C_exec {selected['contract_rate_at_stop']:.0%}")
    best_again = rollout(exact_env, VALIDATION_SEEDS, sac_policy(best))
    reproduces = same_measures(selected, best_again)
    print(f"  the saved checkpoint, run again on the validation scenes, reproduces its record: {reproduces}")

    # The selection is final; the test scenes are used from here on only.
    test = rollout(exact_env, TEST_SEEDS, sac_policy(best))
    print(f"\ntest scenes {TEST_SEEDS[0]}-{TEST_SEEDS[-1]}: C_exec {test['contract_rate_at_stop']:.0%}, reached "
          f"{test['reached_rate']:.0%}, fence broken at the stop {test['episodes_with_a_fence_broken_at_stop']}, "
          f"during {test['episodes_with_a_fence_broken_during']}, handoffs valid {test['handoffs_valid']}/{len(TEST_SEEDS)}")
    train_episodes = train_env.episodes
    train_env.close()
    exact_env.close()

    passed = selected["contract_rate_at_stop"] >= 0.9
    first_90 = next((h["timesteps"] for h in validator.history if h["contract_rate_at_stop"] >= 0.9), None)
    print(f"\ntrained in {minutes:.1f} min; first validation at >= 90%: {first_90}")
    print("STAGE 3:", "PASS" if passed else "FAIL")
    checkpoints = sorted(run_dir.glob("*.zip"))
    (run_dir / "summary.json").write_text(json.dumps({
        "reward": args.reward,
        "seed": args.seed,
        "minutes": minutes,
        "spec": spec,
        "target": target.to_dict(),
        "checkpoints": {p.stem: {"path": str(p), "sha256": sha256(p)} for p in checkpoints},
        "reference_scripted": reference,
        "selected": {k: selected[k] for k in ("timesteps", "contract_rate_at_stop", "reached_rate",
                                              "contract_rate_at_40", "mean_steps")},
        "first_validation_at_90": first_90,
        "best": best_again,
        "best_reproduces_its_record": reproduces,
        "test": test,
        "history": validator.history,
        "training_episodes": train_episodes,
        "passed": passed,
    }, indent=2))
    print(f"wrote {run_dir}/summary.json")


if __name__ == "__main__":
    main()
