"""SocketPress with a reaching handoff, option B: SAC with the training-only waiting-distance curriculum.

The protocol is artifacts/press_reach_train_20261217/PROTOCOL_B.md. Everything is option A's
(press_reach_train.py, whose settings and pieces are imported, so they are identical), apart from:

  curriculum   training episodes only (press_reach_curriculum.PressReachCurriculumEnv): after the cached
               handoff the left hand slides toward the hover point and starts at u along the segment from
               the hover point (u = 0) to the waiting pose (u = 1), u uniform in [0, p], with
               p = min(1, decisions / 200,000)
  futility     at the 500,000-decision validation (200,000 to reach the full range, then A's 300,000), stop
               if no validation so far has had C_exec > 0. Validation always starts from the full handoff;
               training episodes start nearer, so A's rule (any training episode) would not test discovery
               from the handoff
  recorded     also, for the training episodes since the previous validation: p, the mean u, the fallbacks,
               and the target and the contract reached from starts with u >= 0.9

Validation, the test and Stage 4 start from the full, outside-plate handoff (`exact_handoff`), as in A.

Outputs and resuming as press_reach_train.py.
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_train_curriculum.py --seed 0 --reward with_fences --out-dir <dir>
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

import press_reach_train as a            # option A: scenes, SAC settings, budget, success stop, records
import press_stage3_train as s3          # validation episodes, judging, summaries and selection
from inverse_skills.envs.press_hole_env import load_spec
from inverse_skills.envs.press_reach_curriculum import PressReachCurriculumEnv
from inverse_skills.envs.press_reach_env import PressReachEnv, scripted_stand_in
from inverse_skills.operators.hole_planner import spec_target

RAMP = 200_000
FUTILITY_AT = 500_000
NEAR_HANDOFF_U = 0.9

SMOKE = {**a.SMOKE, "ramp": 1_000, "futility_at": 1_500}


def curriculum_window(episodes: list[dict]) -> dict:
    """Option A's training record, and the curriculum's."""
    near = [e for e in episodes if e["curriculum_u"] >= NEAR_HANDOFF_U]
    return {
        **a.training_window(episodes),
        "progress": episodes[-1]["progress"] if episodes else None,
        "mean_u": float(np.mean([e["curriculum_u"] for e in episodes])) if episodes else None,
        "fallbacks": sum(not e["curriculum_start_valid"] for e in episodes),
        "episodes_near_handoff": len(near),
        "reached_target_near_handoff": sum(e["first_satisfied_step"] is not None for e in near),
        "contract_valid_near_handoff": sum(e["contract_at_first_target"] is True for e in near),
    }


class Curriculum(BaseCallback):
    """p = min(1, decisions / ramp), set after every decision (the next reset draws u from [0, p])."""

    def __init__(self, env: PressReachCurriculumEnv, ramp: int):
        super().__init__()
        self.env, self.ramp = env, ramp

    def _on_step(self) -> bool:
        self.env.set_curriculum(min(1.0, self.num_timesteps / self.ramp))
        return True


class Validate(BaseCallback):
    """As press_reach_train.Validate, with the curriculum's records and option B's futility rule."""

    def __init__(self, exact_env: PressReachEnv, train_env: PressReachCurriculumEnv, run_dir: Path, plan: dict,
                 progress: dict):
        super().__init__()
        self.exact_env, self.train_env = exact_env, train_env
        self.run_dir, self.plan, self.progress = run_dir, plan, progress
        self.minutes_before = progress["minutes"]
        self.started = time.perf_counter()

    def minutes(self) -> float:
        return self.minutes_before + (time.perf_counter() - self.started) / 60.0

    def _on_step(self) -> bool:
        t = self.num_timesteps
        if t % self.plan["eval_every"]:
            return True
        horizon = self.train_env.max_steps
        done = t // horizon
        counted = self.progress["episodes_counted"]
        window = curriculum_window(self.train_env.episodes[counted:done])
        if self.progress["discovered_at"] is None:           # in training, from any start (recorded only)
            first = next((i for i in range(counted, done) if self.train_env.episodes[i]["contract_at_first_target"]), None)
            if first is not None:
                self.progress["discovered_at"] = (first + 1) * horizon
        stats = s3.rollout(self.exact_env, self.plan["validation"], s3.sac_policy(self.model))
        stats["timesteps"] = t
        stats["training"] = window
        stats["minutes"] = self.minutes()
        history = self.progress["history"]
        history.append(stats)
        if self.progress["validation_discovered_at"] is None and stats["contract_rate_at_stop"] > 0:
            self.progress["validation_discovered_at"] = t

        rates = [h["contract_rate_at_stop"] for h in history[-a.SUCCESS_RUN:]]
        if len(rates) == a.SUCCESS_RUN and min(rates) >= a.SUCCESS_LEVEL:
            self.progress["stop"] = "success"
        elif t >= self.plan["futility_at"] and self.progress["validation_discovered_at"] is None:
            self.progress["stop"] = "never discovered from the handoff"

        self.model.save(self.run_dir / f"ckpt_{t}")
        self.model.save_replay_buffer(self.run_dir / "replay_buffer.tmp.pkl")
        os.replace(self.run_dir / "replay_buffer.tmp.pkl", self.run_dir / "replay_buffer.pkl")
        self.progress["episodes_counted"] = done
        self.progress["training_episodes"] = self.train_env.episodes[:done]
        self.progress["minutes"] = stats["minutes"]
        a.write_json(self.run_dir / "progress.json", self.progress)

        print(f"  {t:>8} decisions ({stats['minutes']:.0f} min) | validation: C_exec {stats['contract_rate_at_stop']:.0%}, "
              f"reached {stats['reached_rate']:.0%}, fence broken during {stats['episodes_with_a_fence_broken_during']}"
              f"/{len(self.plan['validation'])} | training: p {window['progress']:.2f}, mean u {window['mean_u']:.2f}, "
              f"{window['episodes']} episodes, target {window['reached_target']}, with contract {window['contract_valid']} "
              f"(from u >= {NEAR_HANDOFF_U}: {window['contract_valid_near_handoff']}/{window['episodes_near_handoff']}), "
              f"fallbacks {window['fallbacks']}, mean return {window['mean_return']:.2f}"
              + (f" | STOP: {self.progress['stop']}" if self.progress["stop"] else ""), flush=True)
        return self.progress["stop"] is None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--reward", choices=sorted(a.REWARDS))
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
        plan = {"train": a.TRAIN_SEEDS, "validation": a.VALIDATION_SEEDS, "test": a.TEST_SEEDS, "budget": a.BUDGET,
                "eval_every": a.EVAL_EVERY, "futility_at": FUTILITY_AT, "ramp": RAMP,
                "learning_starts": a.SAC_SETTINGS["learning_starts"]}
        if args.smoke:
            plan = dict(SMOKE)
        run_dir = args.out_dir / f"{args.reward}_seed{args.seed}_{int(time.time())}"
        run_dir.mkdir(parents=True)
        config = {
            "command": " ".join(sys.argv), "option": "B", "seed": args.seed, "reward": args.reward,
            "fence_reward": a.REWARDS[args.reward], "device": args.device, "smoke": args.smoke,
            "spec": str(a.SPEC), "spec_sha256": s3.sha256(a.SPEC),
            "sac": {**a.SAC_SETTINGS, "learning_starts": plan["learning_starts"]},
            "plan": {k: list(v) if isinstance(v, tuple) else v for k, v in plan.items()},
            "curriculum": "training only: u ~ U[0, p], p = min(1, decisions / ramp); the start is hover + u (waiting "
                          "pose - hover); a start failing a handoff condition falls back to the handoff",
            "stopping": {"success": f"{a.SUCCESS_RUN} consecutive validations with C_exec >= {a.SUCCESS_LEVEL}",
                         "futility": "at futility_at decisions, if no validation so far has had C_exec > 0",
                         "budget": "budget decisions"},
            "handoff": "training: cached handoffs, then the curriculum's start; validation and test: fresh, full "
                       "handoffs (exact_handoff)",
            "selection": "the highest contract_rate_at_stop (C_exec), the earliest checkpoint among equals",
            "pass": "the selected checkpoint's contract_rate_at_stop >= 0.9",
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        progress = {"history": [], "episodes_counted": 0, "training_episodes": [], "discovered_at": None,
                    "validation_discovered_at": None, "stop": None, "resumes": [], "minutes": 0.0,
                    "reference_scripted": None}

    plan = config["plan"]
    spec = load_spec(config["spec"])
    assert s3.sha256(config["spec"]) == config["spec_sha256"], "the hole spec changed"
    target = spec_target(spec)
    fence_reward = config["fence_reward"]
    print(f"hole: target {target}, fences {spec['preserve']} {spec['preserve_absent']}, reward {config['reward']}, "
          f"seed {config['seed']}, option B (curriculum over {plan['ramp']} decisions), run {run_dir}", flush=True)

    train_env = PressReachCurriculumEnv(spec, seed_pool=tuple(plan["train"]), fence_reward=fence_reward)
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
        assert model.num_timesteps == t and model.replay_buffer.size() == min(t - 1, a.SAC_SETTINGS["buffer_size"])
        model.set_random_seed(config["seed"] + t)
        train_env.episodes = list(progress["training_episodes"])
        progress["resumes"].append({"at": t, "time": time.time()})
        print(f"resumed at {t} decisions", flush=True)
    else:
        if args.resume:
            progress["resumes"].append({"at": 0, "time": time.time()})
            print("resumed before the first validation: starting over", flush=True)
        model = SAC("MlpPolicy", train_env, verbose=0, seed=config["seed"], device=config["device"], **config["sac"])
    train_env.set_curriculum(min(1.0, model.num_timesteps / plan["ramp"]))      # the first reset's p

    validator = Validate(exact_env, train_env, run_dir, plan, progress)
    if progress["stop"] is None and model.num_timesteps < plan["budget"]:
        print(f"training SAC up to {plan['budget']} decisions ({config['device']})", flush=True)
        model.learn(total_timesteps=plan["budget"] - model.num_timesteps, reset_num_timesteps=False,
                    callback=[Curriculum(train_env, plan["ramp"]), validator])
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
    a.write_json(run_dir / "training_episodes.json", progress["training_episodes"])
    checkpoints = sorted(run_dir.glob("*.zip"))
    a.write_json(run_dir / "summary.json", {
        "option": "B",
        "reward": config["reward"],
        "seed": config["seed"],
        "smoke": config["smoke"],
        "stop": progress["stop"],
        "decisions": int(model.num_timesteps),
        "minutes": progress["minutes"],
        "discovered_at": progress["discovered_at"],
        "validation_discovered_at": progress["validation_discovered_at"],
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
