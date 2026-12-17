"""SocketPress with a reaching handoff: the learned skill's videos (artifacts/press_reach_train_20261217/
PROTOCOL.md §8), on test scene 9200, chosen before any result. Each frame says whether what it shows is
LEARNED (a trained SAC policy) or SCRIPTED.

  1. learned_forward_inverse_seed<scene>.mp4: from the reset (the peg already in the right hand), the
     forward skill, then the planned inverse run by the press executive (press_reach.bound(): approach to
     the waiting pose outside the plate, 40 decisions per attempt), with the main run's learned skill in
     the hole (SAC seed 0, its selected checkpoint), then, if the complete goal holds, the forward skill
     again.
  2. comparison_seed<scene>.mp4, a 2 x 3 grid, from the handoff (after grasp) through extract(peg,right):
       SCRIPTED  unsupported extraction: the left hand at rest
       SCRIPTED  the left hand at the waiting pose, no skill
       SCRIPTED  the scripted slide and 8 mm press from the waiting pose
       LEARNED   the skill of the main run (with fences), SAC seed 0, from the waiting pose
       LEARNED   the skill of the fence-free run, SAC seed 0, from the waiting pose
     Each panel shows its skill (one attempt, at most 40 decisions), then the lift at half speed; the
     lifts start together. The sixth cell is blank.

Every frame (press_reach_video.Recorder): the title, which arm acts and what the other does, the six
predicate scores (green once robustly true; tcp_near is the 20 cm vicinity), the press force as
`pressing` reads it, the left arm-socket contact force, the socket's rise (and its largest in the current
step), sideways shift and tilt, and the left arm's clearance from the plate's footprint.

Outputs in <out-dir> (never overwritten): the two videos and a still sheet for each.
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_learned_video.py --main <run> --fence-free <run> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

import press_reach_stage4 as r4
import press_stage0b_common as c
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs.press_hole_env import load_spec, policy_for
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import spec_target
from inverse_skills.operators.literals import robustly_unmet
from press_reach_video import make

SCENE = 9200
STEP_TEXT = {
    "grasp(peg,right)": ("grasp(peg,right) - library, scripted", "ACTING: RIGHT arm (regrasp) | left arm: at rest"),
    "approach(socket,left)": ("approach(socket,left) - library, scripted",
                              "ACTING: LEFT arm (to the waiting pose, outside the plate) | right arm: holds the peg"),
    "extract(peg,right)": ("extract(peg,right) - library, scripted",
                           "ACTING: RIGHT arm (lift 150 mm) | left arm: keeps its set-point"),
    "withdraw(left)": ("withdraw(left) - library, scripted", "ACTING: LEFT arm (up, then to rest) | right arm: holds the peg"),
}


def selected(run_dir: Path):
    """The run's selected checkpoint, checked against its summary (as press_reach_stage4)."""
    model, name, _digest = r4.selected_model(run_dir)
    return model, name


@contextmanager
def captioned(env, label: str, run_label: str, plan: list[str], rises: dict):
    """Inside press_reach.bound(): caption each step the executive runs; watch extract for the rise."""
    originals = dict(pex.PRIMITIVES)
    run_learned = pex.run_learned
    place = {name: k + 1 for k, name in enumerate(plan)}
    count = len(plan)

    def wrap(name, primitive):
        def run(env_, obs):
            title, acting = STEP_TEXT[name]
            env.show(f"{label} | INVERSE {place[name]}/{count}: {title}", acting)
            if name == r4.EXTRACT:
                with c.watching(env_) as log:
                    obs = primitive(env_, obs)
                rises.setdefault("extract", []).append(max(r["shift"][2] for r in log))
            else:
                obs = primitive(env_, obs)
            env.still()
            return obs
        return run

    def learned(env_, obs, policy, target, on_step=None):
        env.show(f"{label} | INVERSE {place[f'HOLE[{target}]']}/{count}: LEARNED skill fills HOLE[{target}] ({run_label})",
                 "ACTING: LEFT arm (learned policy: reach over the plate and press; stops at the first robust target)"
                 " | right arm: holds the peg")
        obs = run_learned(env_, obs, policy, target, on_step=on_step)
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


def learned_run(model, run_label: str, spec: dict, start, forward, goal) -> tuple[list, list, dict]:
    target = spec_target(spec)
    env = make()
    env.show(f"LEARNED skill | scene {SCENE}: the start, the peg already in the right hand", "no arm moves")
    obs = prim.reset(env, SCENE)
    env.still()
    env.show("SCRIPTED | FORWARD skill (demonstrated): insert, open, rise", "ACTING: RIGHT arm | left arm: at rest")
    obs = prim.forward(env, obs)
    if r4.s4.not_inserted(pex.scores(obs), start, forward):
        raise SystemExit(f"scene {SCENE}: the forward skill did not give the planned start; film its re-roll instead")
    env.still()
    domain = pdm.domain()
    result = hp.plan(domain, hp.symbolic_state(pex.scores(obs)), *goal)
    env.hold(f"PLAN: {' -> '.join(result.actions)}")
    rises: dict = {}
    with captioned(env, "LEARNED skill", run_label, list(result.actions), rises):
        obs, report = pex.execute_plan(env, obs, list(result.steps), goal=goal, domain=domain,
                                       learned={target: policy_for(model, target)})
    met = r4.s4.judged(goal, report.final_scores)["met"]
    rise = rises["extract"][0] if rises.get("extract") else None
    stabilized = rise is not None and c.stabilized(rise)
    failed = next((s for s in report.steps if not s.ok), None)
    env.hold(f"{'complete goal met' if met else 'complete goal NOT met'}; "
             + (f"max rise during extract {rise:.1f} mm, {'stabilized' if stabilized else 'NOT stabilized'}"
                if rise is not None else f"stopped at {failed.action if failed else 'the plan'}: no extraction"))
    again = None
    if met:
        env.show("SCRIPTED | FORWARD skill again, from the restored state", "ACTING: RIGHT arm | left arm: at rest")
        obs = prim.forward(env, obs)
        env.still()
        again = not robustly_unmet(forward, pex.scores(obs))
        env.hold("the forward skill works again" if again else "the forward skill did NOT work again")
    env.close()
    return env.frames, env.stills, {"complete_goal_met": met, "rise_mm": None if rise is None else round(rise, 2),
                                    "stabilized": stabilized, "forward_again": again, "plan": list(result.actions),
                                    "stopped_at": failed.action if failed else None}


def panels_for(label_main: str, label_free: str):
    return (
        ("unsupported", "SCRIPTED | unsupported extraction: left hand at rest", "left arm: at rest, far away"),
        ("waiting", "SCRIPTED | waiting pose outside the plate, no skill", "left arm: keeps its set-point at the waiting pose"),
        ("scripted", "SCRIPTED | scripted slide and 8 mm press", "left arm: keeps its set-point 8 mm below the touch"),
        ("main", f"LEARNED | {label_main}", "left arm: keeps the learned skill's last set-point"),
        ("fence_free", f"LEARNED | {label_free}", "left arm: keeps the learned skill's last set-point"),
    )


def panel(env, name: str, label: str, left: str, policy, target) -> tuple[list, list, np.ndarray, float, bool]:
    """From the handoff: the skill (none for the first two panels), then the lift."""
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, SCENE)))
    if name != "unsupported":
        obs = pr.approach(env, obs)
    env.frames.clear()
    acting = {"unsupported": f"no skill | {left}", "waiting": f"no skill | {left}"}.get(
        name, "ACTING: LEFT arm (reach over the plate and press) | right arm: holds the peg")
    env.show(label, acting)
    env.hold(env.title, env.acting)
    if name == "scripted":
        obs = r4.scripted_press(env, obs)
    elif name in ("main", "fence_free"):
        obs = pex.run_learned(env, obs, policy, target)          # one attempt, at most 40 decisions (bound)
    press = list(env.frames)
    env.frames.clear()
    env.show(label, f"ACTING: RIGHT arm (extract) | {left}")
    env.rises.clear()
    with c.watching(env) as log:
        obs = prim.extract(env, obs)
    lift = list(env.frames)
    peak = lift[int(np.argmax(env.rises))]
    rise = max(r["shift"][2] for r in log)
    restored = c.restored(pr.scores(obs))
    env.frames.clear()
    env.hold(f"{label.split(' | ')[0]}: {'restored' if restored else 'NOT restored'}, "
             f"{'stabilized' if c.stabilized(rise) else 'NOT stabilized'} (max rise {rise:.1f} mm)", f"no arm moves | {left}")
    return press, [f for f in lift for _ in range(2)] + list(env.frames), peak, round(rise, 2), restored


def main() -> None:
    global SCENE
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, required=True, help="the main run (with fences), SAC seed 0")
    ap.add_argument("--fence-free", type=Path, required=True, help="the fence-free run, SAC seed 0")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--option", default="A", help="the training option, for the captions")
    ap.add_argument("--scene", type=int, default=SCENE, help="for a smoke test only")
    ap.add_argument("--records", type=Path, nargs="*", default=[], help="Stage 4 records to compare with")
    args = ap.parse_args()
    SCENE = args.scene
    r4.check_frozen()
    paths = {k: args.out_dir / f"{k}_seed{SCENE}" for k in ("learned_forward_inverse", "comparison")}
    for stem in paths.values():
        for suffix in (".mp4", "_sheet.png"):
            if Path(f"{stem}{suffix}").exists():
                raise SystemExit(f"{stem}{suffix} exists; outputs are never overwritten")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stage12 = r4.STAGE12
    spec = load_spec(stage12 / "hole_spec.json")
    target = spec_target(spec)
    goal = r4.s4.goal_from_operator(stage12 / "stage1_operator.json")
    forward = r4.s4.forward_effects(stage12 / "stage1_operator.json")
    start = next(iter({frozenset(r["state"]) for r in json.loads((stage12 / "stage2_plan.json").read_text())["seeds"]}))
    models, names = {}, {}
    for key, run in (("main", args.main), ("fence_free", args.fence_free)):
        models[key], names[key] = selected(run)
    label_main = f"option {args.option}, with fences, SAC seed 0, {names['main']}"
    label_free = f"option {args.option}, fence-free, SAC seed 0, {names['fence_free']}"

    with pr.bound():
        frames, stills, outcome = learned_run(models["main"], label_main, spec, start, forward, goal)
        imageio.mimsave(f"{paths['learned_forward_inverse']}.mp4", frames, fps=20)
        rows = [stills[i:i + 4] for i in range(0, len(stills), 4)]
        rows[-1] = rows[-1] + [np.zeros_like(stills[0])] * (4 - len(rows[-1]))
        imageio.imwrite(f"{paths['learned_forward_inverse']}_sheet.png",
                        np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0))
        print(f"video 1 (main run, seed 0, scene {SCENE}): {outcome}")

        env = make()
        presses, lifts, peaks, rises = [], [], [], {}
        for name, label, left in panels_for(label_main, label_free):
            policy = policy_for(models[name], target) if name in models else None
            press, lift, peak, rises[name], _ = panel(env, name, label, left, policy, target)
            presses.append(press)
            lifts.append(lift)
            peaks.append(peak)
        env.close()
    blank = np.zeros_like(peaks[0])
    longest = max(len(p) for p in presses)                     # the lifts start together
    cells = [[p[0]] * (longest - len(p)) + p + l for p, l in zip(presses, lifts)]
    length = max(len(p) for p in cells)
    cells = [p + [p[-1]] * (length - len(p)) for p in cells] + [[blank] * length]
    grid = [np.concatenate([np.concatenate(fs[:3], axis=1), np.concatenate(fs[3:], axis=1)], axis=0) for fs in zip(*cells)]
    imageio.mimsave(f"{paths['comparison']}.mp4", grid, fps=20)
    peaks.append(blank)
    imageio.imwrite(f"{paths['comparison']}_sheet.png",
                    np.concatenate([np.concatenate(peaks[:3], axis=1), np.concatenate(peaks[3:], axis=1)], axis=0))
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
