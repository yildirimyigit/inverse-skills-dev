"""Round 3 evaluation runner (PLAN.md §3–4), after all 8 training runs have finished.

1. Reproduction: the retrained chosen seed 0 must equal Round 2's selected and final policy tensors.
   If not, stop (PLAN §6).
2. Test: every selected policy, the complete inverse on 5000–5049 (`evaluate.py`).
3. Validation curves: every saved checkpoint of every run, the complete inverse on 4000–4019.
At most 4 processes at once. Outputs go to R2_eval/; nothing is overwritten.

Run from the repository root:  PYTHONNOUSERSITE=1 python artifacts/round3_20261210/evaluate_all.py
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
TRAIN = HERE / "R1_training"
OUT = HERE / "R2_eval"
ROUND2 = {"sac_hole_best.zip": "7743f8142b76dac4d53e84a3ff4f3bce3588b404610a80a24bacf20eb805f85f",
          "sac_hole_final.zip": "afdfb6ae35cf32ca97684b7b4aaac5e7fca2602ee9405e04a4794277d12b7542"}
AT_ONCE = 4


def run_dir(hole: str, seed: int) -> Path:
    found = [p.parent for p in (TRAIN / hole / f"seed{seed}").glob("*/summary.json")]
    if len(found) != 1:
        raise SystemExit(f"{hole} seed {seed}: expected one finished run, found {len(found)}")
    return found[0]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    runs = {(hole, seed): run_dir(hole, seed) for hole in ("chosen", "refused") for seed in range(4)}
    # Reproduction is judged on the policy tensors, as Round 2's weights_check.py does: a zip's sha256
    # also covers wall-clock data, so identical runs differ in it (PLAN.md, correction 2).
    import torch
    from stable_baselines3 import SAC
    chosen0 = runs[("chosen", 0)]
    round2_dir = Path("artifacts/round2_20261112/R1_training/stow/1794476593")
    reproduction = {}
    for name, digest in ROUND2.items():
        a = SAC.load(chosen0 / name, device="cpu").policy.state_dict()
        b = SAC.load(round2_dir / name, device="cpu").policy.state_dict()
        same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        reproduction[name] = {"round2_sha256": digest, "round3_sha256": sha(chosen0 / name),
                              "policy_tensors": len(a), "same": same}
    (OUT / "reproduction_chosen_seed0.json").write_text(json.dumps(reproduction, indent=2))
    print("reproduction of Round 2's weights:", {k: v["same"] for k, v in reproduction.items()}, flush=True)
    if not all(v["same"] for v in reproduction.values()):
        raise SystemExit("the retrained chosen seed 0 does not reproduce Round 2's weights: stop and report (PLAN §6)")

    jobs = []
    for hole in ("chosen", "refused"):
        policies = [str(runs[(hole, s)] / "sac_hole_best.zip") for s in range(4)]
        jobs.append((f"test_{hole}", ["--hole", hole, "--scenes", "test", "--policies", *policies,
                                      "--out", str(OUT / f"test_{hole}.json")]))
    for (hole, seed), folder in runs.items():
        ckpts = sorted(folder.glob("ckpt_*.zip"), key=lambda p: int(p.stem.split("_")[1]))
        jobs.append((f"validation_{hole}_seed{seed}", ["--hole", hole, "--scenes", "validation",
                                                       "--policies", *map(str, ckpts),
                                                       "--out", str(OUT / f"validation_{hole}_seed{seed}.json")]))
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    pending, running = list(jobs), []
    while pending or running:
        while pending and len(running) < AT_ONCE:
            name, args = pending.pop(0)
            if (OUT / f"{name}.json").exists():
                print(f"skip {name}: output exists", flush=True)
                continue
            log = open(HERE / "logs" / f"eval_{name}.log", "w")
            running.append((name, subprocess.Popen([sys.executable, str(HERE / "evaluate.py"), *args],
                                                   stdout=log, stderr=subprocess.STDOUT, env=env), log))
            print(f"started {name}", flush=True)
        for item in list(running):
            name, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                print(f"finished {name}: exit {proc.returncode}", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    main()
