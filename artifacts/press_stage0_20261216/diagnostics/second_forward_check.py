"""Why does the forward skill, run again after the inverse sequence, leave in_socket uncertain?
(diagnostic, calibration scenes only)

E2's sequence on calibration scenes: reset -> forward -> grasp -> approach -> press (depth) ->
extract -> withdraw -> forward. After each forward: the tip's offset from the socket's axis (x, y),
the peg's tilt in the hand and its direction, the socket's shift from home, and in_socket's score.
Writes second_forward_<depth>mm_<first>-<last>.json next to this file (refuses to overwrite).
Usage: python second_forward_check.py <depth_mm> <first_seed> <last_seed>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import press_stage0_common as c  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402


def snapshot(obs):
    ax = prim.peg_axis(obs)
    ax = ax / np.linalg.norm(ax)
    tip = (prim.peg_bottom(obs)[:2] - prim.socket_pos(obs)[:2]) * 1000
    return {"tip_offset_xy_mm": np.round(tip, 2).tolist(),
            "tilt_deg": round(float(np.degrees(np.arccos(abs(ax[2])))), 2),
            "axis_xy": np.round(ax[:2] * np.sign(ax[2] or 1.0), 3).tolist(),
            "shift_mm": c.shift_mm(obs), "in_socket": round(c.scores(obs)["in_socket(peg)"], 3)}


def main(depth_mm, seeds):
    out = Path(__file__).with_name(f"second_forward_{depth_mm}mm_{seeds[0]}-{seeds[-1]}.json")
    if out.exists():
        raise SystemExit(f"{out} exists")
    env = c.make()
    rows = []
    for seed in seeds:
        obs = prim.reset(env, seed)
        obs = prim.forward(env, obs)
        first = snapshot(obs)
        obs = prim.grasp(env, obs)
        obs = prim.approach(env, obs)
        obs, _ = prim.press(env, obs, depth_mm / 1000)
        obs = prim.extract(env, obs)
        held = snapshot(obs)
        obs = prim.withdraw(env, obs)
        obs = prim.forward(env, obs)
        rows.append({"seed": seed, "first_forward": first, "held_after_extract": held, "second_forward": snapshot(obs)})
        print(depth_mm, rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=1))
    env.close()


if __name__ == "__main__":
    main(int(sys.argv[1]), list(range(int(sys.argv[2]), int(sys.argv[3]) + 1)))
