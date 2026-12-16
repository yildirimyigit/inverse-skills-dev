"""How much clearance does the left arm have from the right arm and the peg, as a function of the
press point's distance from the peg's axis? (diagnostic, calibration scenes only)

For each scene: reset -> forward -> grasp -> approach -> press (12 mm) -> extract -> withdraw, with
PRESS_OFFSET's y set to -offset_mm. PhysX reports shape pairs closer than about 20 mm (the contact
offset), so the smallest reported separation between a left-arm link and a right-arm link (or the
peg) is the gap, when it is under about 20 mm; "none" means no pair came that close.
Writes press_offset_sweep_<offset_mm>mm.json next to this file (refuses to overwrite).
Usage: python press_offset_sweep.py <offset_mm> <first_seed> <last_seed>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import press_stage0_common as c  # noqa: E402
from inverse_skills.envs import press_env  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402


def gaps(env):
    """(smallest separation to the right arm, to the peg) in m, and (force on right arm, on peg) in N."""
    u = env.unwrapped
    left = {link._bodies[0].entity for link in u.left_agent.robot.links}
    right = {link._bodies[0].entity for link in u.right_agent.robot.links}
    peg = u.peg._bodies[0].entity
    sep = {"right": np.inf, "peg": np.inf}
    force = {"right": 0.0, "peg": 0.0}
    for contact in u.scene.px.get_contacts():
        a, b = contact.bodies[0].entity, contact.bodies[1].entity
        if b in left:
            a, b = b, a
        if a not in left or not contact.points:
            continue
        key = "peg" if b is peg else "right" if b in right else None
        if key is None:
            continue
        sep[key] = min(sep[key], min(p.separation for p in contact.points))
        force[key] += float(np.linalg.norm(sum(p.impulse for p in contact.points))) / u.scene.px.timestep
    return sep, force


def main(offset_mm, seeds):
    out = Path(__file__).with_name(f"press_offset_sweep_{offset_mm}mm_{seeds[0]}-{seeds[-1]}.json")
    if out.exists():
        raise SystemExit(f"{out} exists")
    press_env.PRESS_OFFSET = np.array([0.0, -offset_mm / 1000, press_env.FLOOR_TOP + 0.01])
    env = c.make()
    original = prim.step
    rows = []
    for seed in seeds:
        worst = {"sep_right": np.inf, "sep_peg": np.inf, "f_right": 0.0, "f_peg": 0.0}

        def step(env_, obs, moving=None):
            obs = original(env_, obs, moving)
            sep, force = gaps(env_)
            worst["sep_right"] = min(worst["sep_right"], sep["right"])
            worst["sep_peg"] = min(worst["sep_peg"], sep["peg"])
            worst["f_right"] = max(worst["f_right"], force["right"])
            worst["f_peg"] = max(worst["f_peg"], force["peg"])
            return obs

        prim.step = step
        obs = prim.reset(env, seed)
        for motion in (prim.forward, prim.grasp, prim.approach):
            obs = motion(env, obs)
        obs, touched = prim.press(env, obs, 0.012)
        pressed = float(c.sustained(obs, 1))
        obs = prim.extract(env, obs)
        s = c.scores(obs)
        ok = s["in_socket(peg)"] <= 0.2 and s["in_region(socket,home)"] >= 0.8 and s["grasped(peg,right)"] >= 0.8
        obs = prim.withdraw(env, obs)
        prim.step = original
        row = {"seed": seed, "touched": touched, "sustained_n": round(pressed, 1), "extracted": bool(ok),
               "shift_mm": c.shift_mm(obs),
               **{k: (None if np.isinf(v) else round(float(v) * (1000 if k.startswith("sep") else 1), 1))
                  for k, v in worst.items()}}
        rows.append(row)
        print(offset_mm, row, flush=True)
    out.write_text(json.dumps(rows, indent=1))
    env.close()


if __name__ == "__main__":
    main(int(sys.argv[1]), list(range(int(sys.argv[2]), int(sys.argv[3]) + 1)))
