"""Stage 0b diagnostic, after the evaluation, on calibration scenes only: what would let random
exploration find the target with a valid contract? K5's measurement under other settings.

  --lead   the interface's lead (m); the frozen value is D_ref = 0.008
  --hover  how far above the press point approach(socket,left) leaves the hand (m); the library's is 0.03
  --lateral  the lateral step (m per unit action); the vertical step stays 0.025

Nothing here changes a frozen value: the settings are patched in this process only. Reports the
contract rate, the contact rate, the press force where the episode stopped, and both outcomes of
the extraction from there.

Run:  PYTHONNOUSERSITE=1 python artifacts/press_stage0b_20261216/diagnostics/exploration_remedies.py \
          --lead 0.012 --hover 0.03 --lateral 0.005 --seeds 6000-6014
Writes exploration_lead<mm>_hover<mm>_lateral<mm>_<seeds>.json next to this script (never overwritten).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import press_stage0b_common as c  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402
from inverse_skills.envs import press_skill_io as skill_io  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--lead", type=float, required=True)
parser.add_argument("--hover", type=float, required=True)
parser.add_argument("--lateral", type=float, required=True)
parser.add_argument("--seeds", required=True)
args = parser.parse_args()
first, last = map(int, args.seeds.split("-"))
seeds = [s for s in range(first, last + 1) if s in c.CALIBRATION]
if len(seeds) != last - first + 1:
    raise SystemExit("calibration scenes only")
out = Path(__file__).parent / (f"exploration_lead{args.lead * 1000:g}_hover{args.hover * 1000:g}"
                               f"_lateral{args.lateral * 1000:g}_{first}-{last}.json")
if out.exists():
    raise SystemExit(f"{out} exists: results are never overwritten")

skill_io.LEAD = args.lead
prim.HOVER = args.hover
env = c.make()
rows = []
for seed in seeds:
    _, _, result, spec = c.planned(env, seed)
    rows.append({"seed": seed, "lead_m": args.lead, "hover_m": args.hover,
                 "episodes": c.explore(env, seed, (args.lateral, args.lateral, skill_io.VERTICAL_STEP), spec)})
    print(f"seed {seed} done", flush=True)
env.close()
out.write_text(json.dumps(rows, indent=1))
