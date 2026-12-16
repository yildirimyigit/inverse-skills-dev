"""Stage 4 videos (artifacts/press_stage34_20261216/PROTOCOL.md §6), on test scene 7200, chosen before any
result. Each frame says whether what it shows is LEARNED (a trained SAC policy) or SCRIPTED.

  1. learned_forward_inverse_seed<scene>.mp4: from the reset (the peg already in the right hand), the
     forward skill, then the planned inverse run by the press executive, with the main run's learned
     press in the hole (SAC seed 0, its selected checkpoint), then the forward skill again.
  2. comparison_seed<scene>.mp4, a 2 x 2 grid, from the handoff (after grasp and approach) through
     extract(peg,right):
       SCRIPTED  unsupported extraction: no left hand
       SCRIPTED  Stage 0's scripted 8 mm press
       LEARNED   the press of the main run (with fences), SAC seed 0
       LEARNED   the press of the fence-free run, SAC seed 0
     Each panel shows its press, then the lift at half speed; the lifts start together.

Every frame (press_stage0c_video.Recorder): the title, which arm acts and what the other does, the six
predicate scores (green once robustly true), the press force as `pressing` reads it, and the socket's
rise now, its largest rise in the current step, its sideways shift and its tilt.
Each run is compared with the Stage 4 record of the same scene, when given.

Outputs in artifacts/press_stage34_20261216/video/ (never overwritten): the two videos and a still sheet
for each (*_sheet.png: one still per step; for the comparison, each panel at its largest rise).
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_stage4_video.py --main <run> --fence-free <run>
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

import press_stage0b_common as c
import press_stage4_execute as s4
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs.press_hole_env import load_spec, policy_for
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import spec_target
from inverse_skills.operators.literals import robustly_unmet
from press_stage0c_video import HOLD, make

OUT = s4.FOLDER / "video"
SCENE = 7200
STEP_TEXT = {
    "grasp(peg,right)": ("grasp(peg,right) - library, scripted", "ACTING: RIGHT arm (regrasp) | left arm: at rest"),
    "approach(socket,left)": ("approach(socket,left) - library, scripted",
                              "ACTING: LEFT arm (to 5 mm above the plate) | right arm: holds the peg"),
    "extract(peg,right)": ("extract(peg,right) - library, scripted",
                           "ACTING: RIGHT arm (lift 150 mm) | left arm: keeps its set-point"),
    "withdraw(left)": ("withdraw(left) - library, scripted", "ACTING: LEFT arm (up, then to rest) | right arm: holds the peg"),
}


@contextmanager
def captioned(env, label: str, plan: list[str], rises: dict):
    """Caption each step the executive runs (numbered by its place in the plan, so a retry keeps its
    number); watch extract for the socket's rise."""
    originals = dict(pex.PRIMITIVES)
    run_learned = pex.run_learned
    place = {name: k + 1 for k, name in enumerate(plan)}
    count = len(plan)

    def wrap(name, primitive):
        def run(env_, obs):
            title, acting = STEP_TEXT[name]
            env.show(f"{label} | INVERSE {place[name]}/{count}: {title}", acting)
            if name == s4.EXTRACT:
                with c.watching(env_) as log:
                    obs = primitive(env_, obs)
                rises.setdefault("extract", []).append(max(r["shift"][2] for r in log))
            else:
                obs = primitive(env_, obs)
            env.still()
            return obs
        return run

    def learned(env_, obs, policy, target, steps=pex.LEARNED_STEPS, on_step=None):
        env.show(f"{label} | INVERSE {place[f'HOLE[{target}]']}/{count}: LEARNED press fills HOLE[{target}] (SAC, with fences, seed 0)",
                 "ACTING: LEFT arm (learned policy, stops at the first robust target) | right arm: holds the peg")
        obs = run_learned(env_, obs, policy, target, steps, on_step)
        env.still()
        return obs

    pex.PRIMITIVES.update({name: wrap(name, p) for name, p in originals.items()})
    pex.run_learned = learned
    try:
        yield
    finally:
        pex.PRIMITIVES.clear()
        pex.PRIMITIVES.update(originals)
        pex.run_learned = run_learned


def learned_run(model, spec: dict, start, forward, goal) -> tuple[list, list, dict]:
    target = spec_target(spec)
    env = make()
    env.show(f"LEARNED press | scene {SCENE}: the start, the peg already in the right hand", "no arm moves")
    obs = prim.reset(env, SCENE)
    env.still()
    env.show("SCRIPTED | FORWARD skill (demonstrated): insert, open, rise", "ACTING: RIGHT arm | left arm: at rest")
    obs = prim.forward(env, obs)
    if s4.not_inserted(pex.scores(obs), start, forward):
        raise SystemExit(f"scene {SCENE}: the forward skill did not give the planned start; film its re-roll instead")
    env.still()
    domain = pdm.domain()
    result = hp.plan(domain, hp.symbolic_state(pex.scores(obs)), *goal)
    env.hold(f"PLAN: {' -> '.join(result.actions)}")
    rises: dict = {}
    with captioned(env, "LEARNED press", list(result.actions), rises):
        obs, report = pex.execute_plan(env, obs, list(result.steps), goal=goal, domain=domain,
                                       learned={target: policy_for(model, target)})
    met = s4.judged(goal, report.final_scores)["met"]
    rise = rises["extract"][0] if rises.get("extract") else None
    stabilized = rise is not None and c.stabilized(rise)
    env.hold(f"{'complete goal met' if met else 'complete goal NOT met'}; "
             + (f"max rise during extract {rise:.1f} mm, {'stabilized' if stabilized else 'NOT stabilized'}"
                if rise is not None else "no extraction"))
    again = None
    if met:
        env.show("SCRIPTED | FORWARD skill again, from the restored state", "ACTING: RIGHT arm | left arm: at rest")
        obs = prim.forward(env, obs)
        env.still()
        again = not robustly_unmet(forward, pex.scores(obs))
        env.hold("the forward skill works again" if again else "the forward skill did NOT work again")
    env.close()
    return env.frames, env.stills, {"complete_goal_met": met, "rise_mm": None if rise is None else round(rise, 2),
                                    "stabilized": stabilized, "forward_again": again, "plan": list(result.actions)}


PANELS = (
    ("unsupported", "SCRIPTED | unsupported extraction: no left hand", "left arm: at rest, far away"),
    ("scripted", "SCRIPTED | Stage 0's scripted 8 mm press", "left arm: set-point 8 mm below the touch"),
    ("main", "LEARNED | press of the main run (with fences), SAC seed 0", "left arm: learned policy"),
    ("fence_free", "LEARNED | press of the fence-free run, SAC seed 0", "left arm: learned policy"),
)


def panel(env, name: str, label: str, left: str, policy, target) -> tuple[list, list, np.ndarray, float, bool]:
    """From the handoff: the press (none for the unsupported panel), then the lift."""
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, SCENE)))
    if name != "unsupported":
        obs = prim.approach(env, obs)
    env.frames.clear()
    env.show(label, f"ACTING: LEFT arm (press) | right arm: holds the peg" if name != "unsupported" else
             f"no press | {left}")
    env.hold(env.title, env.acting)
    if name == "scripted":
        obs = s4.scripted_press(env, obs)
    elif name in ("main", "fence_free"):
        obs = pex.run_learned(env, obs, policy, target)
    press = list(env.frames)
    env.frames.clear()
    env.show(label, f"ACTING: RIGHT arm (extract) | {left}")
    env.rises.clear()
    with c.watching(env) as log:
        obs = prim.extract(env, obs)
    lift = list(env.frames)
    peak = lift[int(np.argmax(env.rises))]
    rise = max(r["shift"][2] for r in log)
    restored = c.restored(c.scores(obs))
    env.frames.clear()
    env.hold(f"{label}: {'restored' if restored else 'NOT restored'}, "
             f"{'stabilized' if c.stabilized(rise) else 'NOT stabilized'} (max rise {rise:.1f} mm)", f"no arm moves | {left}")
    return press, [f for f in lift for _ in range(2)] + list(env.frames), peak, round(rise, 2), restored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, required=True, help="the main run (with fences), SAC seed 0")
    ap.add_argument("--fence-free", type=Path, required=True, help="the fence-free run, SAC seed 0")
    ap.add_argument("--records", type=Path, nargs="*", default=[], help="Stage 4 records to compare with")
    args = ap.parse_args()
    s4.check_frozen()
    paths = {k: OUT / f"{k}_seed{SCENE}" for k in ("learned_forward_inverse", "comparison")}
    for stem in paths.values():
        for suffix in (".mp4", "_sheet.png"):
            if Path(f"{stem}{suffix}").exists():
                raise SystemExit(f"{stem}{suffix} exists; outputs are never overwritten")
    OUT.mkdir(parents=True, exist_ok=True)

    stage12 = s4.STAGE12
    spec = load_spec(stage12 / "hole_spec.json")
    target = spec_target(spec)
    goal = s4.goal_from_operator(stage12 / "stage1_operator.json")
    forward = s4.forward_effects(stage12 / "stage1_operator.json")
    start = next(iter({frozenset(r["state"]) for r in json.loads((stage12 / "stage2_plan.json").read_text())["seeds"]}))
    models = {"main": s4.checked_model(args.main, "sac_hole_best")[0],
              "fence_free": s4.checked_model(args.fence_free, "sac_hole_best")[0]}

    frames, stills, outcome = learned_run(models["main"], spec, start, forward, goal)
    imageio.mimsave(f"{paths['learned_forward_inverse']}.mp4", frames, fps=20)
    rows = [stills[i:i + 4] for i in range(0, len(stills), 4)]
    rows[-1] = rows[-1] + [np.zeros_like(stills[0])] * (4 - len(rows[-1]))
    imageio.imwrite(f"{paths['learned_forward_inverse']}_sheet.png",
                    np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0))
    print(f"video 1 (main run, seed 0, scene {SCENE}): {outcome}")

    env = make()
    presses, lifts, peaks, rises = [], [], [], {}
    for name, label, left in PANELS:
        policy = policy_for(models[name], target) if name in models else None
        press, lift, peak, rises[name], _ = panel(env, name, label, left, policy, target)
        presses.append(press)
        lifts.append(lift)
        peaks.append(peak)
    env.close()
    longest = max(len(p) for p in presses)                     # the lifts start together
    panels = [[p[0]] * (longest - len(p)) + p + l for p, l in zip(presses, lifts)]
    length = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (length - len(p)) for p in panels]
    grid = [np.concatenate([np.concatenate(fs[:2], axis=1), np.concatenate(fs[2:], axis=1)], axis=0) for fs in zip(*panels)]
    imageio.mimsave(f"{paths['comparison']}.mp4", grid, fps=20)
    imageio.imwrite(f"{paths['comparison']}_sheet.png",
                    np.concatenate([np.concatenate(peaks[:2], axis=1), np.concatenate(peaks[2:], axis=1)], axis=0))
    print(f"video 2 rises (mm): {rises}")

    for path in args.records:                                  # the same scene in the Stage 4 records
        record = json.loads(path.read_text())
        for condition, result in record["conditions"].items():
            row = next((r for r in result["rows"] if r["seed"] == SCENE), None)
            if row is not None and row["first_extraction"] is not None:
                print(f"record {path.name} {condition}: rise {row['first_extraction']['max_rise_mm']} mm, "
                      f"complete goal {row['complete_goal']['met']}, forward re-rolls {row['forward_rerolls']}")
    print("wrote", *[f"{p}.mp4" for p in paths.values()])


if __name__ == "__main__":
    main()
