"""Does the forward skill's push-down insert the peg cleanly, as a function of its speed?
(diagnostic, calibration scenes only)

The forward skill as in press_primitives, except that _press_down's speed scale is the argument
(0.5 = the current value: the set-point leads the hand by at most 50 mm). Per scene: the largest
horizontal offset of the peg's tip from the hole's axis during the push-down, the tip's final
height above the floor, the peg's tilt, the push-down's step count, and the robust state after the
forward (in_socket and home must be true).
Writes forward_descent_scale<scale>.json next to this file (refuses to overwrite).
Usage: python forward_descent_check.py <scale> <first_seed> <last_seed>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import press_stage0_common as c  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402


def main(scale, seeds):
    out = Path(__file__).with_name(f"forward_descent_scale{scale}_{seeds[0]}-{seeds[-1]}.json")
    if out.exists():
        raise SystemExit(f"{out} exists")
    record = {}

    def press_down(env, obs, floor_z, max_steps=120):        # prim._press_down with `scale`
        goal = prim.tcp(obs, "right").copy()
        goal[2] -= (prim.peg_bottom(obs)[2] - floor_z) + 0.03
        n = 0
        for n in range(1, max_steps + 1):
            obs = prim.step(env, obs, {"right": (goal, scale)})
            off = np.linalg.norm(prim.peg_bottom(obs)[:2] - prim.socket_pos(obs)[:2]) * 1000
            record["max_tip_offset_mm"] = max(record.get("max_tip_offset_mm", 0.0), float(off))
            if prim.peg_bottom(obs)[2] < floor_z + 0.003:
                break
        record["steps"] = n
        env.unwrapped.setpoint["right"] = prim.tcp(obs, "right")
        return prim.hold(env, obs, 5)

    prim._press_down = press_down
    env = c.make()
    rows = []
    for seed in seeds:
        record.clear()
        obs = prim.reset(env, seed)
        obs = prim.forward(env, obs)
        ax = prim.peg_axis(obs)
        s = c.scores(obs)
        rows.append({"seed": seed, **{k: round(v, 1) if isinstance(v, float) else v for k, v in record.items()},
                     "tip_above_floor_mm": round(float(prim.peg_bottom(obs)[2] - prim.socket_pos(obs)[2] - 0.01) * 1000, 1),
                     "tilt_deg": round(float(np.degrees(np.arccos(abs(ax[2]) / np.linalg.norm(ax)))), 1),
                     "in_socket": round(s["in_socket(peg)"], 3), "home": round(s["in_region(socket,home)"], 3)})
        print(scale, rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=1))
    env.close()


if __name__ == "__main__":
    main(float(sys.argv[1]), list(range(int(sys.argv[2]), int(sys.argv[3]) + 1)))
