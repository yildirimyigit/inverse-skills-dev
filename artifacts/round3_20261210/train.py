"""Round 3 training (PLAN.md §3): 8 Stow runs, at most 4 at once.

Each run has its own output folder, R1_training/<hole>/seed<k>/<start time>/, and its own log in
logs/. Refuses to start a run whose folder already holds a summary.

Run from the repository root:  PYTHONNOUSERSITE=1 python artifacts/round3_20261210/train.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
SPECS = {
    "chosen": Path("artifacts/signed_literals_20261111/E2_stage2/stow_hole_spec.json"),
    "refused": Path("artifacts/feasibility_20261209/stow/refused_hole_spec.json"),
}
RUNS = [(hole, seed) for seed in range(4) for hole in ("chosen", "refused")]
AT_ONCE = 4


def command(hole: str, seed: int) -> list[str]:
    return [sys.executable, "scripts/stow_stage3_train.py", "--timesteps", "120000", "--eval-every", "4000",
            "--curriculum-steps", "60000", "--seed", str(seed), "--spec", str(SPECS[hole]),
            "--out-dir", str(HERE / "R1_training" / hole / f"seed{seed}"), "--keep-checkpoints"]


def main() -> None:
    (HERE / "logs").mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    pending, running = list(RUNS), []
    for hole, seed in RUNS:
        folder = HERE / "R1_training" / hole / f"seed{seed}"
        if any(folder.glob("*/summary.json")):
            raise SystemExit(f"{folder} already has a finished run; results are never overwritten")
    while pending or running:
        while pending and len(running) < AT_ONCE:
            hole, seed = pending.pop(0)
            log = open(HERE / "logs" / f"train_{hole}_seed{seed}.log", "w")
            running.append(((hole, seed), subprocess.Popen(command(hole, seed), stdout=log, stderr=subprocess.STDOUT, env=env), log))
            print(f"started {hole} seed {seed}", flush=True)
            time.sleep(2)           # distinct start times, so distinct run folders
        for item in list(running):
            (hole, seed), proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                print(f"finished {hole} seed {seed}: exit {proc.returncode}", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    main()
