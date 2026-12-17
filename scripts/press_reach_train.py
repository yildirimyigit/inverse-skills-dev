"""SocketPress with a reaching handoff, Stage 3: learn HOLE[pressing(socket,left)] with plain SAC (option A).

The protocol is artifacts/press_reach_train_20261217/PROTOCOL.md. What it takes from SocketPress Stage 3
(press_stage3_train.py, imported, so these are identical): one validation or test episode and how it is
judged (C_exec: at the executive's stop, the first decision at which the target robustly holds, every
fence robustly holds; a target never reached fails), the summaries, and the selection rule (the highest
C_exec, the earliest checkpoint among equals).

What is new:
  environment  press_reach_env.PressReachEnv: the waiting pose outside the plate, tcp_near at 20 cm, one
               step = one decision (the action held 5 control steps), 40 decisions per episode
  SAC          learning starts at 10,000 decisions; batch 256; one gradient step per decision; buffer
               1,000,000; other settings default (gamma 0.99, automatic entropy coefficient)
  scenes       training 9000-9031 (cached handoffs); validation 9100-9119 and test 9200-9249 (fresh)
  validation   every 25,000 decisions; the checkpoint and the replay buffer are saved each time
  stopping     success: 3 consecutive validations with C_exec >= 0.95
               futility: at 300,000 decisions, if no training episode has yet reached the target with
               every fence robustly held at that moment ("never discovered")
               budget: 1,000,000 decisions
  recorded     at every validation, the training episodes since the previous one: how many reached the
               target, how many with the contract held, their mean return, the fence-penalty and
               fence-broken episodes, the socket's largest shift

`--reward fence_free` is the ablation: the same environment and protocol, and `hole_reward` without the
fence terms. Selection uses the contract in both conditions.

Resuming: `--resume <run dir>` continues an interrupted run from its last validation (the checkpoint, the
replay buffer, the validation history and the training records saved there). The decisions after that
validation are lost and redone, and so is the transition of the validation's own decision (SB3 stores
it after the callback); the random streams are reseeded with seed + decisions, so a resumed run
is not bitwise the run that was interrupted. Every resume is recorded.

Outputs under <out-dir>/<reward>_seed<k>_<start time>/: config.json; ckpt_<n>.zip at every validation;
replay_buffer.pkl (the last validation's); progress.json (rewritten at every validation); at the end
sac_hole_final.zip, training_episodes.json (one record per training episode) and summary.json. Kept local:
the checkpoints, the replay buffer, progress.json and training_episodes.json (their SHA-256 are in
summary.json, apart from the replay buffer and progress.json, which only serve resuming).

Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_train.py --seed 0 --reward with_fences --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

import press_stage3_train as s3          # validation episodes, judging, summaries and selection, unchanged
from inverse_skills.envs.press_hole_env import load_spec
from inverse_skills.envs.press_reach_env import PressReachEnv, scripted_stand_in
from inverse_skills.operators.hole_planner import spec_target

TRAIN_SEEDS = tuple(range(9000, 9032))
VALIDATION_SEEDS = tuple(range(9100, 9120))
TEST_SEEDS = tuple(range(9200, 9250))
SAC_SETTINGS = {"learning_starts": 10_000, "batch_size": 256, "train_freq": 1, "gradient_steps": 1,
                "buffer_size": 1_000_000}
BUDGET = 1_000_000
EVAL_EVERY = 25_000
FUTILITY_AT = 300_000
SUCCESS_LEVEL = 0.95
SUCCESS_RUN = 3
REWARDS = s3.REWARDS                     # with_fences: fence_reward True; fence_free: False
SPEC = Path("artifacts/press_reach_20261217/stage12/hole_spec.json")

# The smoke run: the whole pipeline on debugging scenes, briefly. No training, validation or test scene.
SMOKE = {"train": (8000, 8001), "validation": (8002, 8003), "test": (8004,), "budget": 2_000, "eval_every": 500,
         "futility_at": 1_000, "learning_starts": 200}


def write_json(path: Path, data) -> None:
    """Write, then rename: an interruption never leaves half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def training_window(episodes: list[dict]) -> dict:
    """The training episodes since the previous validation."""
    n = len(episodes)
    reached = [e for e in episodes if e["first_satisfied_step"] is not None]
    return {
        "episodes": n,
        "reached_target": len(reached),
        "contract_valid": sum(e["contract_at_first_target"] is True for e in episodes),
        "mean_return": float(np.mean([e["return"] for e in episodes])) if n else None,
        "episodes_with_fence_penalty": sum(e["fence_penalty_steps"] > 0 for e in episodes),
        "episodes_with_a_fence_broken": sum(e["fence_broken_steps"] > 0 for e in episodes),
        "max_socket_shift_mm": max((e["max_socket_shift_mm"] for e in episodes), default=None),
    }


class Validate(BaseCallback):
    """Every `every` decisions: validate on fresh handoffs, save the checkpoint, the replay buffer and the
    records, and apply the stopping rules."""

    def __init__(self, exact_env: PressReachEnv, train_env: PressReachEnv, run_dir: Path, plan: dict,
                 progress: dict):
        super().__init__()
        self.exact_env, self.train_env = exact_env, train_env
        self.run_dir, self.plan, self.progress = run_dir, plan, progress
        self.minutes_before = progress["minutes"]          # the time of earlier sessions, up to their last validation
        self.started = time.perf_counter()

    def minutes(self) -> float:
        return self.minutes_before + (time.perf_counter() - self.started) / 60.0

    def _on_step(self) -> bool:
        t = self.num_timesteps
        if t % self.plan["eval_every"]:
            return True
        horizon = self.train_env.max_steps
        done = t // horizon                       # every episode is `horizon` decisions long: these are complete
        counted = self.progress["episodes_counted"]
        window = training_window(self.train_env.episodes[counted:done])
        if self.progress["discovered_at"] is None:
            first = next((i for i in range(counted, done) if self.train_env.episodes[i]["contract_at_first_target"]), None)
            if first is not None:
                self.progress["discovered_at"] = (first + 1) * horizon
        stats = s3.rollout(self.exact_env, self.plan["validation"], s3.sac_policy(self.model))
        stats["timesteps"] = t
        stats["training"] = window
        stats["minutes"] = self.minutes()
        history = self.progress["history"]
        history.append(stats)

        rates = [h["contract_rate_at_stop"] for h in history[-SUCCESS_RUN:]]
        if len(rates) == SUCCESS_RUN and min(rates) >= SUCCESS_LEVEL:
            self.progress["stop"] = "success"
        elif t >= self.plan["futility_at"] and self.progress["discovered_at"] is None:
            self.progress["stop"] = "never discovered"

        self.model.save(self.run_dir / f"ckpt_{t}")
        self.model.save_replay_buffer(self.run_dir / "replay_buffer.tmp.pkl")
        os.replace(self.run_dir / "replay_buffer.tmp.pkl", self.run_dir / "replay_buffer.pkl")
        self.progress["episodes_counted"] = done
        self.progress["training_episodes"] = self.train_env.episodes[:done]
        self.progress["minutes"] = stats["minutes"]
        write_json(self.run_dir / "progress.json", self.progress)

        print(f"  {t:>8} decisions ({stats['minutes']:.0f} min) | validation: C_exec {stats['contract_rate_at_stop']:.0%}, "
              f"reached {stats['reached_rate']:.0%}, fence broken during {stats['episodes_with_a_fence_broken_during']}"
              f"/{len(self.plan['validation'])} | training: {window['episodes']} episodes, target {window['reached_target']}, "
              f"with contract {window['contract_valid']}, mean return {window['mean_return']:.2f}"
              + (f" | STOP: {self.progress['stop']}" if self.progress["stop"] else ""), flush=True)
        return self.progress["stop"] is None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--reward", choices=sorted(REWARDS))
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--resume", type=Path, help="an interrupted run's folder")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="debugging scenes, a tiny budget: checks the pipeline only")
    args = ap.parse_args()

    if args.resume:
        run_dir = args.resume
        config = json.loads((run_dir / "config.json").read_text())
        progress = json.loads((run_dir / "progress.json").read_text())
    else:
        if args.seed is None or args.reward is None or args.out_dir is None:
            ap.error("--seed, --reward and --out-dir are needed for a new run")
        plan = {"train": TRAIN_SEEDS, "validation": VALIDATION_SEEDS, "test": TEST_SEEDS, "budget": BUDGET,
                "eval_every": EVAL_EVERY, "futility_at": FUTILITY_AT, "learning_starts": SAC_SETTINGS["learning_starts"]}
        if args.smoke:
            plan = dict(SMOKE)
        run_dir = args.out_dir / f"{args.reward}_seed{args.seed}_{int(time.time())}"
        run_dir.mkdir(parents=True)              # fails, rather than share a folder with another run
        config = {
            "command": " ".join(sys.argv), "seed": args.seed, "reward": args.reward,
            "fence_reward": REWARDS[args.reward], "device": args.device, "smoke": args.smoke,
            "spec": str(SPEC), "spec_sha256": s3.sha256(SPEC),
            "sac": {**SAC_SETTINGS, "learning_starts": plan["learning_starts"]},
            "plan": {k: list(v) if isinstance(v, tuple) else v for k, v in plan.items()},
            "stopping": {"success": f"{SUCCESS_RUN} consecutive validations with C_exec >= {SUCCESS_LEVEL}",
                         "futility": "at futility_at decisions, if no training episode has reached the target with "
                                     "every fence robustly held at that moment",
                         "budget": "budget decisions"},
            "handoff": "training: cached handoffs; validation and test: fresh handoffs (exact_handoff)",
            "selection": "the highest contract_rate_at_stop (C_exec), the earliest checkpoint among equals",
            "pass": "the selected checkpoint's contract_rate_at_stop >= 0.9",
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        progress = {"history": [], "episodes_counted": 0, "training_episodes": [], "discovered_at": None,
                    "stop": None, "resumes": [], "minutes": 0.0, "reference_scripted": None}

    plan = config["plan"]
    spec = load_spec(config["spec"])
    assert s3.sha256(config["spec"]) == config["spec_sha256"], "the hole spec changed"
    target = spec_target(spec)
    fence_reward = config["fence_reward"]
    print(f"hole: target {target}, fences {spec['preserve']} {spec['preserve_absent']}, reward {config['reward']}, "
          f"seed {config['seed']}, run {run_dir}", flush=True)

    train_env = PressReachEnv(spec, seed_pool=tuple(plan["train"]), fence_reward=fence_reward)
    exact_env = PressReachEnv(spec, exact_handoff=True, fence_reward=fence_reward)

    if progress["reference_scripted"] is None:
        print("reference on the validation scenes: the scripted stand-in (slide, then press)", flush=True)
        reference = s3.rollout(exact_env, plan["validation"], scripted_stand_in)
        progress["reference_scripted"] = reference
        print(f"  C_exec {reference['contract_rate_at_stop']:.0%}, reached {reference['reached_rate']:.0%}, "
              f"decisions {reference['mean_steps']:.1f}", flush=True)

    if args.resume and progress["history"]:
        t = progress["history"][-1]["timesteps"]
        model = SAC.load(run_dir / f"ckpt_{t}", env=train_env, device=config["device"])
        model.load_replay_buffer(run_dir / "replay_buffer.pkl")
        # SB3 calls the callback before it stores that decision's transition: the buffer holds t - 1
        assert model.num_timesteps == t and model.replay_buffer.size() == min(t - 1, SAC_SETTINGS["buffer_size"])
        model.set_random_seed(config["seed"] + t)
        train_env.episodes = list(progress["training_episodes"])
        progress["resumes"].append({"at": t, "time": time.time()})
        print(f"resumed at {t} decisions", flush=True)
    else:
        if args.resume:
            progress["resumes"].append({"at": 0, "time": time.time()})
            print("resumed before the first validation: starting over", flush=True)
        model = SAC("MlpPolicy", train_env, verbose=0, seed=config["seed"], device=config["device"], **config["sac"])

    validator = Validate(exact_env, train_env, run_dir, plan, progress)
    if progress["stop"] is None and model.num_timesteps < plan["budget"]:
        print(f"training SAC up to {plan['budget']} decisions ({config['device']})", flush=True)
        model.learn(total_timesteps=plan["budget"] - model.num_timesteps, reset_num_timesteps=False,
                    callback=validator)
    progress["minutes"] = validator.minutes()
    if progress["stop"] is None:
        progress["stop"] = "budget"
    model.save(run_dir / "sac_hole_final")

    history = progress["history"]
    selected = s3.select(history)
    best = SAC.load(run_dir / f"ckpt_{selected['timesteps']}", device=config["device"])
    print(f"\nstopped: {progress['stop']} at {model.num_timesteps} decisions; selected: {selected['timesteps']}, "
          f"C_exec {selected['contract_rate_at_stop']:.0%}", flush=True)
    best_again = s3.rollout(exact_env, plan["validation"], s3.sac_policy(best))
    reproduces = s3.same_measures(selected, best_again)
    print(f"  the selected checkpoint, run again on the validation scenes, reproduces its record: {reproduces}")

    # The selection is final; the test scenes are used from here on only.
    test = s3.rollout(exact_env, plan["test"], s3.sac_policy(best))
    print(f"\ntest scenes {plan['test'][0]}-{plan['test'][-1]}: C_exec {test['contract_rate_at_stop']:.0%}, reached "
          f"{test['reached_rate']:.0%}, fence broken at the stop {test['episodes_with_a_fence_broken_at_stop']}, "
          f"during {test['episodes_with_a_fence_broken_during']}, handoffs valid {test['handoffs_valid']}/{len(plan['test'])}")
    train_env.close()
    exact_env.close()

    passed = selected["contract_rate_at_stop"] >= 0.9
    first_90 = next((h["timesteps"] for h in history if h["contract_rate_at_stop"] >= 0.9), None)
    print(f"\ntrained for {progress['minutes']:.0f} min; first validation at >= 90%: {first_90}")
    print("STAGE 3:", "PASS" if passed else "FAIL")
    write_json(run_dir / "training_episodes.json", progress["training_episodes"])
    checkpoints = sorted(run_dir.glob("*.zip"))
    write_json(run_dir / "summary.json", {
        "reward": config["reward"],
        "seed": config["seed"],
        "smoke": config["smoke"],
        "stop": progress["stop"],
        "decisions": int(model.num_timesteps),
        "minutes": progress["minutes"],
        "discovered_at": progress["discovered_at"],
        "resumes": progress["resumes"],
        "spec": spec,
        "target": target.to_dict(),
        "checkpoints": {p.stem: {"path": str(p), "sha256": s3.sha256(p)} for p in checkpoints},
        "reference_scripted": progress["reference_scripted"],
        "selected": {k: selected[k] for k in ("timesteps", "contract_rate_at_stop", "reached_rate",
                                              "contract_rate_at_40", "mean_steps")},
        "first_validation_at_90": first_90,
        "best": best_again,
        "best_reproduces_its_record": reproduces,
        "test": test,
        "history": history,
        "training_episodes": {"path": str(run_dir / "training_episodes.json"),
                              "sha256": s3.sha256(run_dir / "training_episodes.json"),
                              "count": len(progress["training_episodes"])},
        "passed": passed,
    })
    print(f"wrote {run_dir}/summary.json")


if __name__ == "__main__":
    main()
