"""SocketPress audit (2026-12-16): unsupported extraction, passive support and an active press, side by side.

Everything here is SCRIPTED. No learned skill exists yet. One scene, three conditions, each from the
same state (the forward skill, then grasp(peg,right)); only what the left hand does differs:

  A  no support      the left hand stays at rest (Stage 0b's E3 i)
  B  passive support approach, then the scripted press at depth 0: the hand descends until it touches
                     the plate and its set-point stays at the touch (E4 at 0 mm, E3 ii)
  C  active press    approach, then the scripted press at 8 mm, the reference press D_ref (E4 at 8 mm, E2)

Then extract(peg,right) runs, the same library primitive in all three. The numbers are compared with
Stage 0b's records of the same scene. Nothing in the Method or the environment is changed.

Outputs (never overwritten): video/support_comparison_seed<seed>.mp4 (three panels, side by side),
video/support_comparison_seed<seed>_sheet.png (each panel at the end of the lift), and
support_comparison_seed<seed>.json.
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python artifacts/press_audit_20261216/support_comparison.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

import press_stage0b_common as c
from press_stage0b_video import FrameRecorder  # noqa: F401  (also registers SocketPressRender-v1)
from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_primitives as prim

HERE = Path(__file__).parent
CONDITIONS = (
    ("A", "A  SCRIPTED - no support: left hand at rest", None),
    ("B", "B  SCRIPTED - passive support: hand rests on the plate (0 mm)", 0.0),
    ("C", "C  SCRIPTED - active press: set-point 8 mm below the plate", 0.008),
)


def run(env: FrameRecorder, seed: int, depth) -> dict:
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
    if depth is not None:
        obs = prim.approach(env, obs)
        obs, _ = prim.press(env, obs, depth)
    env.frames.clear()                            # the panels start at the handoff
    at_handoff = {"pressing": round(c.scores(obs)[pdm.PRESSING], 4), "force": c.handoff_forces(obs)}
    env.hold(env.title)
    obs, lift = c.extraction(env, obs)
    sheet = env.frames[-1]
    verdict = ("restored" if lift["restored"] else "NOT restored") + ", " + \
              ("stabilized" if lift["stabilized"] else "NOT stabilized") + \
              f": rise {lift['max_rise_mm']:.1f} mm, tilt {lift['max_tilt_deg']:.1f} deg"
    env.hold(env.title.split(":")[0] + " -> " + verdict)
    return {"at_handoff": at_handoff, "lift": {k: lift[k] for k in (
        "restored", "stabilized", "max_rise_mm", "max_tilt_deg", "pressing_after", "pressing_after_robust",
        "final_shift_mm")}, "frames": list(env.frames), "sheet": sheet}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6300)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()
    stem = HERE / "video" / f"support_comparison_seed{args.seed}"
    record = HERE / f"support_comparison_seed{args.seed}.json"
    if Path(f"{stem}.mp4").exists() or record.exists():
        raise SystemExit(f"{stem}.mp4 or {record} exists; outputs are never overwritten")

    env = FrameRecorder(gym.make("SocketPressRender-v1", obs_mode="state_dict", control_mode=prim.CONTROL_MODE,
                                 sim_backend="cpu", render_mode="rgb_array"))
    runs = {}
    for name, title, depth in CONDITIONS:
        env.frames.clear()
        env.title = title
        runs[name] = run(env, args.seed, depth)
    env.close()

    length = max(len(r["frames"]) for r in runs.values())
    panels = [r["frames"] + [r["frames"][-1]] * (length - len(r["frames"])) for r in runs.values()]
    stem.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(f"{stem}.mp4", [np.concatenate(frames, axis=1) for frames in zip(*panels)], fps=args.fps)
    imageio.imwrite(f"{stem}_sheet.png", np.concatenate([r["sheet"] for r in runs.values()], axis=1))

    out = {"seed": args.seed, "scripted_only": True,
           "conditions": {name: {"title": title, "press_depth_mm": None if depth is None else depth * 1000,
                                 **{k: runs[name][k] for k in ("at_handoff", "lift")}}
                          for name, title, depth in CONDITIONS}}
    e3 = next(r for r in json.loads((c.OUT / "evaluation" / "E3.json").read_text()) if r["seed"] == args.seed)
    e4 = [r for p in sorted((c.OUT / "evaluation").glob("E4_*.json")) for r in json.loads(p.read_text())
          if r["seed"] == args.seed]
    stage0b = {"A": e3, "B": next(r for r in e4 if r["depth_mm"] == 0.0), "C": next(r for r in e4 if r["depth_mm"] == 8.0)}
    out["same_as_stage0b_records"] = {name: {"rise_here": out["conditions"][name]["lift"]["max_rise_mm"],
                                             "rise_recorded": stage0b[name]["max_rise_mm"]} for name in stage0b}
    record.write_text(json.dumps(out, indent=2))
    for name in runs:
        print(name, out["conditions"][name]["at_handoff"]["pressing"], out["conditions"][name]["lift"])
    print(json.dumps(out["same_as_stage0b_records"]))
    print(f"wrote {stem}.mp4 ({length} frames), {stem}_sheet.png, {record}")


if __name__ == "__main__":
    main()
