"""Are main seeds 2 and 3, trained again after the reboot, the same runs as the interrupted ones?

The machine rebooted while run_v2.sh was training (resume_v2.sh). Main seeds 2 and 3 had saved their
checkpoints up to 145,000 interactions but not their summaries. They were trained again from the start
with the same SAC seeds. This compares, for each:
  * every checkpoint both have (5,000 to 145,000): are the policy's tensors identical? A zip's SHA-256
    differs between identical runs (it stores wall-clock data), so the tensors are what count;
  * every validation both recorded: the interrupted run's console line against the new record, at
    the precision the line printed.

Writes rerun_check.json beside this script (refuses to overwrite).
Run: PYTHONNOUSERSITE=1 python artifacts/socketpeg_20261211/v2_curriculum/rerun_check.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from stable_baselines3 import SAC

HERE = Path(__file__).resolve().parent
OUT = HERE / "rerun_check.json"
LINE = re.compile(r"^\s*(\d+) \|.*validation: target (\d+)%, C_exec (\d+)%, a fence not held at the stop (\d+)/20, "
                  r"socket shift at the stop \(median\) ([\d.]+) mm")


def weights(path: Path) -> dict:
    return SAC.load(path, device="cpu").policy.state_dict()


def printed(history_row: dict) -> tuple:
    """A validation record as its console line printed it."""
    return (round(100 * history_row["reached_rate"]), round(100 * history_row["contract_rate_at_stop"]),
            history_row["episodes_with_a_fence_not_held_at_stop"], f"{history_row['median_socket_shift_at_stop_mm']:.1f}")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; results are never overwritten")
    torch.set_num_threads(1)
    result = {}
    for seed in (2, 3):
        old = next((HERE / "T_interrupted").glob(f"with_fences_seed{seed}_*"))
        new = next((HERE / "T_training").glob(f"with_fences_seed{seed}_*"))
        common = sorted((p.name for p in old.glob("ckpt_*.zip") if (new / p.name).exists()),
                        key=lambda n: int(re.sub(r"\D", "", n)))
        same_weights = {}
        for name in common:
            a, b = weights(old / name), weights(new / name)
            same_weights[name] = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        history = {h["timesteps"]: h for h in json.loads((new / "summary.json").read_text())["history"]}
        lines = {}
        for line in (old / "validation_lines.txt").read_text().splitlines():
            m = LINE.match(line)
            if m:
                lines[int(m[1])] = (int(m[2]), int(m[3]), int(m[4]), m[5])
        same_validation = {k: printed(history[k]) == v for k, v in sorted(lines.items()) if k in history}
        result[f"seed{seed}"] = {
            "interrupted": str(old.relative_to(HERE)), "rerun": str(new.relative_to(HERE)),
            "checkpoints_compared": len(common), "weights_identical": all(same_weights.values()),
            "weights_differ_at": [n for n, same in same_weights.items() if not same],
            "validations_compared": len(same_validation), "validation_identical": all(same_validation.values()),
            "validation_differs_at": [k for k, same in same_validation.items() if not same],
        }
        print(f"seed {seed}: {len(common)} checkpoints, weights identical {result[f'seed{seed}']['weights_identical']}; "
              f"{len(same_validation)} validations, identical {result[f'seed{seed}']['validation_identical']}")
    OUT.write_text(json.dumps(result, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
