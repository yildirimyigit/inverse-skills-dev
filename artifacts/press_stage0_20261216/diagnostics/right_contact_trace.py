"""Where and when does the left arm touch the right arm in K1? (diagnostic, calibration scenes only)

Runs the K1 sequence on the given seeds and prints, per control step with any left-right contact,
the phase, the contacting link pair and force, and both TCP positions.
Usage: python right_contact_trace.py 6022 6004            (the press point 90 mm from the peg)
       python right_contact_trace.py --offset-mm 120 6022  (another press point; own output file)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import press_stage0_common as c  # noqa: E402
from inverse_skills.envs import press_env  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402

OUT = Path(__file__).with_name("right_contact_trace.json")


def pairs(env):
    u = env.unwrapped
    left = {link._bodies[0].entity: link.name for link in u.left_agent.robot.links}
    right = {link._bodies[0].entity: link.name for link in u.right_agent.robot.links}
    found = []
    for contact in u.scene.px.get_contacts():
        a, b = contact.bodies[0].entity, contact.bodies[1].entity
        if a in right:
            a, b = b, a
        if a in left and b in right and contact.points:
            force = float(np.linalg.norm(sum(p.impulse for p in contact.points))) / u.scene.px.timestep
            if force > 0.01:
                found.append((left[a].split("_", 2)[-1], right[b].split("_", 2)[-1], round(force, 1)))
    return found


def main(seeds):
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    env = c.make()
    original = prim.step
    result = {}
    for seed in seeds:
        rows, phase = [], ["reset"]

        def step(env_, obs, moving=None):
            obs = original(env_, obs, moving)
            found = pairs(env_)
            if found:
                rows.append({"phase": phase[0], "pairs": found,
                             "left_tcp": np.round(prim.tcp(obs, "left"), 4).tolist(),
                             "right_tcp": np.round(prim.tcp(obs, "right"), 4).tolist(),
                             "shift_mm": c.shift_mm(obs)})
            return obs

        prim.step = step
        obs = prim.reset(env, seed)
        for name, motion in (("forward", prim.forward), ("grasp", prim.grasp), ("approach", prim.approach)):
            phase[0] = name
            obs = motion(env, obs)
        phase[0] = "press"
        obs, _ = prim.press(env, obs, 0.012)
        phase[0] = "extract"
        obs = prim.extract(env, obs)
        phase[0] = "withdraw"
        obs = prim.withdraw(env, obs)
        prim.step = original
        result[str(seed)] = rows
        print(seed, len(rows), "steps with contact")
        for r in rows[:3] + rows[-3:]:
            print("  ", r)
    OUT.write_text(json.dumps(result, indent=1))
    env.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "--offset-mm":
        offset_mm = int(args[1])
        press_env.PRESS_OFFSET = np.array([0.0, -offset_mm / 1000, press_env.FLOOR_TOP + 0.01])
        OUT = Path(__file__).with_name(f"right_contact_trace_{offset_mm}mm.json")
        args = args[2:]
    main([int(s) for s in args])
