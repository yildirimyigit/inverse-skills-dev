"""Why does the left hand's press force drop during the extraction? (diagnostic, calibration scenes only)

Handoff (reset -> forward -> grasp -> approach), press at the given depth, then extract, printing per
control step: the step-mean and end-of-step press force, the left TCP, its controller target, the
socket's shift from home, its tilt, the peg's tip height above the floor, and the right TCP height.
Prints only; writes nothing.  Usage: python lift_force_trace.py <seed> <depth_mm>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import press_stage0_common as c  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402

seed, depth = int(sys.argv[1]), float(sys.argv[2]) / 1000
env = c.make()
obs = c.handoff(env, seed)
obs, _ = prim.press(env, obs, depth)
original = prim.step
rows = []


def step(env_, obs_, moving=None):
    obs_ = original(env_, obs_, moving)
    rows.append(obs_)
    return obs_


def show(tag, o):
    left = prim.tcp(o, "left") * 1000
    target = prim.controller_target(env, "left") * 1000
    tip = (prim.peg_bottom(o)[2] - prim.socket_pos(o)[2] - 0.01) * 1000
    print(f"{tag:>5} mean {prim.press_history(o)[-1]:5.1f} end {prim.press_end(o):5.1f} | left tcp {np.round(left, 1)} "
          f"target-tcp {np.round(target - left, 1)} | shift {c.shift_mm(o)} tilt {prim.socket_tilt_deg(o):.2f} | "
          f"tip {tip:5.1f} right z {prim.tcp(o, 'right')[2] * 1000:5.1f}")


show("hand", obs)
prim.step = step
obs = prim.extract(env, obs)
prim.step = original
for i, o in enumerate(rows):
    show(str(i), o)
env.close()
