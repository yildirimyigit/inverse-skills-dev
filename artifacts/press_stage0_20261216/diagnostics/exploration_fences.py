"""Which fence breaks in random exploration, and how close does the press get? (diagnostic,
calibration scenes only)

E7's episodes (same interface, same random-action scheme, same 40 steps, no stop) on calibration
scenes. Per episode: each fence's first robust break (step), whether the hand touched the socket,
the largest sustained force (W = PRESS_WINDOW) and the hand's horizontal distance from the press
point when it was largest, the largest downward lead of the set-point below the TCP, and the
socket's largest horizontal shift.
Writes exploration_fences_<first>-<last>.json next to this file (refuses to overwrite).
Usage: python exploration_fences.py <first_seed> <last_seed>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import press_stage0_common as c  # noqa: E402
import press_stage0_evaluate as ev  # noqa: E402
from inverse_skills.envs import press_predicates as ppr  # noqa: E402
from inverse_skills.envs import press_primitives as prim  # noqa: E402
from inverse_skills.envs import press_skill_io as skill_io  # noqa: E402
from inverse_skills.operators import hole_planner as hp  # noqa: E402


def main(seeds):
    out = Path(__file__).with_name(f"exploration_fences_{seeds[0]}-{seeds[-1]}.json")
    if out.exists():
        raise SystemExit(f"{out} exists")
    env = c.make()
    rows = []
    for seed in seeds:
        _, spec = ev.hole_problem(env, seed)
        fences = hp.spec_fences(spec)
        for step_size in skill_io.STEPS:
            for episode in range(ev.EXPLORATION_EPISODES):
                rng = np.random.default_rng([seed, episode, int(step_size * 1000)])
                obs = c.handoff(env, seed)
                broke, contact, best, lead_down, shift = {}, False, (0.0, None), 0.0, 0.0
                for t in range(ev.EXPLORATION_STEPS):
                    obs = skill_io.act(env, obs, rng.uniform(-1.0, 1.0, 3), step_size)
                    s = c.scores(obs)
                    for f in fences:
                        if f.complement().robustly_holds(s[f.atom]) and str(f) not in broke:
                            broke[str(f)] = t
                    contact |= prim.press_history(obs)[-1] > 0.5
                    force = c.sustained(obs, ppr.PRESS_WINDOW)
                    if force > best[0]:
                        dist = np.linalg.norm(prim.tcp(obs, "left")[:2] - prim.press_point(obs)[:2]) * 1000
                        best = (force, round(float(dist), 1))
                    lead_down = max(lead_down, float(prim.tcp(obs, "left")[2] - env.unwrapped.setpoint["left"][2]) * 1000)
                    shift = max(shift, float(np.linalg.norm(c.shift_mm(obs)[:2])))
                rows.append({"seed": seed, "step_size": step_size, "episode": episode, "fences_broken_at": broke,
                             "contact": bool(contact), "max_sustained_n": round(best[0], 1), "dist_at_max_mm": best[1],
                             "max_lead_down_mm": round(lead_down, 1), "max_shift_mm": round(shift, 1)})
                print(rows[-1], flush=True)
    out.write_text(json.dumps(rows, indent=1))
    env.close()


if __name__ == "__main__":
    main(list(range(int(sys.argv[1]), int(sys.argv[2]) + 1)))
