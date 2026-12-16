"""Where are the wrists when the left hand presses? (diagnostic, calibration scenes only)

Runs reset -> forward -> grasp -> approach -> press (12 mm) and prints the world positions of the
upper links of both arms, plus the left arm's joint angles. Prints only; writes nothing.
Usage: python wrist_geometry.py 6004 6000
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import press_stage0_common as c  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402

NAMES = ("link4", "link5", "link6", "link7", "hand")


def show(env, label):
    u = env.unwrapped
    for side, agent in (("left", u.left_agent), ("right", u.right_agent)):
        links = {link.name.split("_", 2)[-1]: link for link in agent.robot.links}
        row = "  ".join(f"{n}={np.round(links[n].pose.p[0].cpu().numpy(), 3)}" for n in NAMES)
        print(f"  {label} {side}: {row}")
    print(f"  {label} left q = {np.round(u.left_agent.robot.get_qpos()[0, :7].cpu().numpy(), 2)}")
    print(f"  {label} right q = {np.round(u.right_agent.robot.get_qpos()[0, :7].cpu().numpy(), 2)}")


env = c.make()
for seed in [int(s) for s in sys.argv[1:]]:
    print(seed)
    obs = prim.reset(env, seed)
    show(env, "rest ")
    for motion in (prim.forward, prim.grasp, prim.approach):
        obs = motion(env, obs)
    show(env, "near ")
    obs, _ = prim.press(env, obs, 0.012)
    show(env, "press")
env.close()
