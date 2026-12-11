"""Stage 3 test for SocketPeg's second attempt (artifacts/socketpeg_20261211/v2_curriculum/PROTOCOL_V2.md):
the budget rule, then one run's selected checkpoint on the new test scenes, once.

The budget rule, the same for both reward conditions: the primary budget is 60,000 interactions. If
fewer than 3 of the 4 main ("with_fences") runs reach validation C_exec >= 0.9 at some checkpoint up
to 60,000, the budget is 150,000. Selection, unchanged from the first attempt (the highest C_exec, the
earliest checkpoint among equals), uses the checkpoints within the budget.

For the run given: its selected checkpoint, after checking its SHA-256, runs again on the validation
scenes and must reproduce its record; then it runs once on the test scenes 4000-4049, which nothing
SocketPeg has used before. Measured as in validation (socket_stage3_train.judge).

Writes <out-dir>/test_<reward>_seed<k>.json (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python scripts/socket_stage3_test.py <run dir> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import SAC

import socket_stage3_train as v1           # the first attempt's script, beside this one

from inverse_skills.envs.socket_hole_env import SocketHoleEnv, load_spec

torch.set_num_threads(1)

TEST_SEEDS = tuple(range(4000, 4050))
PRIMARY, EXTENDED = 60_000, 150_000


def budget(runs_dir: Path) -> dict:
    """The budget rule, from the four main runs' validation histories."""
    passed = {}
    for path in sorted(runs_dir.glob("with_fences_seed*/summary.json")):
        summary = json.loads(path.read_text())
        passed[summary["seed"]] = any(h["contract_rate_at_stop"] >= 0.9 for h in summary["history"]
                                      if h["timesteps"] <= PRIMARY)
    if len(passed) != 4:
        raise SystemExit(f"the budget rule needs the 4 main runs; found {len(passed)}")
    chosen = PRIMARY if sum(passed.values()) >= 3 else EXTENDED
    return {"budget": chosen, "main_runs_at_90_by_60000": passed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    out = args.out_dir / f"test_{summary['reward']}_seed{summary['seed']}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")

    rule = budget(args.run.parent)
    selected = summary["selections"][str(rule["budget"])]
    name = selected["checkpoint"]
    path = args.run / f"{name}.zip"
    if v1.sha256(path) != summary["checkpoints"][name]["sha256"]:
        raise SystemExit(f"{path} is not the recorded checkpoint")
    print(f"budget {rule['budget']} ({rule['main_runs_at_90_by_60000']}); selected {name}, "
          f"validation C_exec {selected['contract_rate_at_stop']:.0%}")

    config = json.loads((args.run / "config.json").read_text())
    if v1.sha256(Path(config["spec"])) != config["spec_sha256"]:
        raise SystemExit("the hole spec differs from the one the run was trained on")
    env = SocketHoleEnv(load_spec(config["spec"]), exact_handoff=True, fence_reward=v1.REWARDS[summary["reward"]])
    model = SAC.load(path, device="cuda")
    recorded = next(h for h in summary["history"] if h["timesteps"] == selected["timesteps"])
    again = v1.rollout(env, v1.VALIDATION_SEEDS, v1.sac_policy(model))
    reproduces = v1.same_measures(recorded, again)
    print(f"  run again on the validation scenes, it reproduces its record: {reproduces}")

    test = v1.rollout(env, TEST_SEEDS, v1.sac_policy(model))
    env.close()
    print(f"test scenes {TEST_SEEDS[0]}-{TEST_SEEDS[-1]}: target {test['reached_rate']:.0%}, C_exec "
          f"{test['contract_rate_at_stop']:.0%}, a fence not held at the stop {test['episodes_with_a_fence_not_held_at_stop']},"
          f" broken during {test['episodes_with_a_fence_broken_during']}, handoffs valid {test['handoffs_valid']}/{len(TEST_SEEDS)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": str(args.run), **rule, "selected": selected,
                               "checkpoint_sha256": summary["checkpoints"][name]["sha256"],
                               "reproduces_its_validation_record": reproduces, "test_seeds": list(TEST_SEEDS),
                               "test": test}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
