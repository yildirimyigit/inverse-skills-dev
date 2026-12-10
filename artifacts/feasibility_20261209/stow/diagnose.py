"""Diagnostics for physical.py (2026-12-09): (1) where B leaves src_b in the refused plan,
step by step; (2) how deep the A-only forward push seats A. Prints only; writes nothing."""
import sys
sys.path.insert(0, "scripts"); sys.path.insert(0, "artifacts/feasibility_20261209/stow")
import numpy as np
import physical as ph
import stow_stage4_execute as s4
from inverse_skills.envs import stow_cube as geo, stow_domain as sd, stow_executive as exe, stow_primitives as prim

def part1(seeds):
    goal = sd.goal_from_operator(ph.OPERATOR)
    import json
    start = frozenset(json.loads(ph.STAGE2.read_text())["seeds"][0]["state"])
    forward = s4.forward_effects(ph.OPERATOR)
    steps, specs, _ = ph.plans(sd.domain(), start, *goal)
    env = prim.make_env()
    for seed in seeds:
        obs, regions, _ = s4.stowed(env, seed, start, forward)
        line = []
        for step in steps["refused"]:
            obs, rep = exe.execute_plan(env, obs, [step], regions=regions,
                                        learned={ph.REFUSED: ph.CONTROLLERS["stage0"]})
            a, b, srcb = prim.cube_pos(obs, "cube_a"), prim.cube_pos(obs, "cube_b"), prim.src_pos(obs, "cube_b")
            line.append(f"{step.name.split('(')[0][:8]}: A=({a[0]*1e3:.0f},{a[1]*1e3:.0f}) B-src_b=({(b[0]-srcb[0])*1e3:.0f},{(b[1]-srcb[1])*1e3:.0f})mm"
                        + ("" if rep.steps and rep.steps[-1].ok else " FAIL"))
        print(seed, " | ".join(line))
    env.close()

def part2(seeds, extra):
    env = prim.make_env()
    for dx in extra:
        xs = []
        for seed in seeds:
            obs = prim.reset(env, seed)
            obs = prim._push_along_x(env, obs, "cube_a", geo.POCKET_A_XY[0] + dx, n_steps=40)
            obs = prim.step_in_place(env, obs, 8, gripper_cmd=1.0)
            xs.append(prim.cube_pos(obs, "cube_a")[0] * 1e3)
        xs = np.array(xs)
        print(f"push target +{dx*1e3:.0f}mm: A x mean {xs.mean():.1f} min {xs.min():.1f} max {xs.max():.1f} mm; "
              f"x>=126mm (pocket robust needs ~|dx|<=6mm of 130): {(xs >= 124).sum()}/{len(xs)}")
    env.close()

if __name__ == "__main__":
    part1([9203, 9204, 9200])
    part2(list(range(9100, 9120)), [0.0, 0.01, 0.02])


def part3(seeds):
    """A-only push variants: more steps; a second pass."""
    env = prim.make_env()
    for label in ("n_steps=80", "two passes"):
        xs = []
        for seed in seeds:
            obs = prim.reset(env, seed)
            if label == "n_steps=80":
                obs = prim._push_along_x(env, obs, "cube_a", geo.POCKET_A_XY[0], n_steps=80)
            else:
                obs = prim._push_along_x(env, obs, "cube_a", geo.POCKET_A_XY[0], n_steps=40)
                obs = prim._push_along_x(env, obs, "cube_a", geo.POCKET_A_XY[0], n_steps=40)
            obs = prim.step_in_place(env, obs, 8, gripper_cmd=1.0)
            xs.append(prim.cube_pos(obs, "cube_a")[0] * 1e3)
        xs = np.array(xs)
        print(f"{label}: A x mean {xs.mean():.1f} min {xs.min():.1f}; seated (>=124mm) {(xs >= 124).sum()}/{len(xs)}")
    env.close()
