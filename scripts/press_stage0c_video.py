"""Stage 0c videos (artifacts/press_stage0c_20261216/PROTOCOL.md §4), in the final Stage 0c configuration
(the 5 mm hover). Everything filmed is SCRIPTED: no learned skill exists yet.

  1. socketpress_scripted_seed<seed>.mp4: from the reset (the peg already in the right hand), the
     forward skill, then grasp -> approach (5 mm) -> the scripted 8 mm press -> extract -> withdraw,
     then the forward skill again. E12's sequence.
  2. support_comparison_seed<seed>.mp4: S's four conditions in a 2 x 2 grid, from the handoff through
     extract(peg,right): no support, the 5 mm hover, resting on the plate, the 8 mm press. The lift
     is shown at half speed.

Every frame: what is filmed (SCRIPTED), which arm is acting and what the other arm does, the six
predicate scores (green once robustly true), the press force (as `pressing` reads it), and the
socket's rise now, its largest rise in the current step, its sideways shift and its tilt.
Each run is compared with the evaluation's record of the same scene.

Outputs in artifacts/press_stage0c_20261216/video/ (never overwritten): the two videos and a still
sheet for each (*_sheet.png: one still per step; for the comparison, each panel at its largest rise).
Run: PYTHONNOUSERSITE=1 python scripts/press_stage0c_video.py --seed 6500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

import press_stage0b_common as c
import press_stage0b_video  # noqa: F401  (registers SocketPressRender-v1: SocketPress-v1 with a camera)
import press_stage0c_evaluate as ev
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.operators.literals import ROBUST_TRUE

OUT = ev.OUT / "video"
HOLD = 30
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WHITE, _GREEN, _GREY, _ORANGE = (245, 245, 245), (120, 220, 130), (175, 175, 180), (255, 190, 90)
_BOX = 116


class Recorder(gym.Wrapper):
    """One captioned frame per control step."""

    def __init__(self, env):
        super().__init__(env)
        self.title, self.acting = "", ""
        self.frames: list[np.ndarray] = []
        self.rises: list[float] = []
        self.stills: list[np.ndarray] = []
        self.max_rise = 0.0
        self._raw = self._obs = None

    def show(self, title: str, acting: str):
        """Name what runs next; the largest rise is counted from here."""
        self.title, self.acting, self.max_rise = title, acting, 0.0

    def _grab(self, obs):
        self._raw = np.asarray(self.env.render().squeeze(0).cpu().numpy())
        self._obs = obs
        rise = float((prim.socket_pos(obs) - prim.home(obs))[2] * 1000)
        self.max_rise = max(self.max_rise, rise)
        self.frames.append(self.captioned())
        self.rises.append(rise)

    def captioned(self) -> np.ndarray:
        out = self._raw.copy()
        box = out.copy()
        top = out.shape[0] - _BOX
        cv2.rectangle(box, (0, top), (out.shape[1], out.shape[0]), (12, 12, 12), -1)
        cv2.addWeighted(box, 0.66, out, 0.34, 0, out)
        cv2.putText(out, self.title, (10, top + 18), _FONT, 0.46, _WHITE, 1, cv2.LINE_AA)
        cv2.putText(out, self.acting, (10, top + 38), _FONT, 0.40, _ORANGE, 1, cv2.LINE_AA)
        items = sorted(c.scores(self._obs).items())
        for row, chunk in enumerate((items[:3], items[3:])):
            x = 10
            for key, value in chunk:
                text = f"{key} {value:.2f}"
                cv2.putText(out, text, (x, top + 58 + 17 * row), _FONT, 0.37,
                            _GREEN if value >= ROBUST_TRUE else _GREY, 1, cv2.LINE_AA)
                x += cv2.getTextSize(text, _FONT, 0.37, 1)[0][0] + 12
        shift = (prim.socket_pos(self._obs) - prim.home(self._obs)) * 1000
        force = c.sustained(self._obs, ppr.PRESS_WINDOW)
        cv2.putText(out, f"left press force {force:.0f} N | socket rise {shift[2]:.1f} mm (max {self.max_rise:.1f}), "
                         f"sideways {np.hypot(shift[0], shift[1]):.1f} mm, tilt {prim.socket_tilt_deg(self._obs):.1f} deg",
                    (10, top + 104), _FONT, 0.37, _WHITE, 1, cv2.LINE_AA)
        return out

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._grab(obs)
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self._grab(out[0])
        return out

    def hold(self, title: str, acting: str = "no arm moves"):
        self.title, self.acting = title, acting
        self.frames.extend([self.captioned()] * HOLD)

    def still(self):
        self.stills.append(self.frames[-1])


def make() -> Recorder:
    return Recorder(gym.make("SocketPressRender-v1", obs_mode="state_dict", control_mode=prim.CONTROL_MODE,
                             sim_backend="cpu", render_mode="rgb_array"))


def scripted_run(seed: int, depth: float) -> tuple[list, list, dict]:
    env = make()
    env.show(f"SCRIPTED | scene {seed}: the start, the peg already in the right hand", "no arm moves")
    obs = prim.reset(env, seed)
    env.still()
    env.show("SCRIPTED | FORWARD skill (demonstrated): insert, open, rise",
             "ACTING: RIGHT arm | left arm: at rest")
    obs = prim.forward(env, obs)
    env.still()
    env.hold("SCRIPTED | INVERSE: the library, with the scripted 8 mm press in the hole")
    rise = {}
    sequence = (
        ("SCRIPTED | INVERSE 1/5: grasp(peg,right) - library", "ACTING: RIGHT arm (regrasp) | left arm: at rest", prim.grasp),
        ("SCRIPTED | INVERSE 2/5: approach(socket,left) - library", "ACTING: LEFT arm (to 5 mm above the plate) | right arm: holds the peg",
         prim.approach),
        ("SCRIPTED | INVERSE 3/5: the scripted 8 mm press (stands in for the learned skill)",
         "ACTING: LEFT arm (down until touching, set-point 8 mm below) | right arm: holds the peg",
         lambda e, o: prim.press(e, o, depth)[0]),
        ("SCRIPTED | INVERSE 4/5: extract(peg,right) - library", "ACTING: RIGHT arm (lift 150 mm) | left arm: keeps its set-point, still pressing",
         "extract"),
        ("SCRIPTED | INVERSE 5/5: withdraw(left) - library", "ACTING: LEFT arm (up, then to rest) | right arm: holds the peg",
         prim.withdraw))
    for title, acting, motion in sequence:
        env.show(title, acting)
        if motion == "extract":
            with c.watching(env) as log:
                obs = prim.extract(env, obs)
            rise["extract"] = max(r["shift"][2] for r in log)
        else:
            obs = motion(env, obs)
        env.still()
    final = c.scores(obs)
    restored = ev.matches(final, c.GOAL_POSITIVE)
    env.hold(("SCRIPTED | restored: peg held above the socket, socket home, left hand away" if restored
              else "SCRIPTED | NOT restored") + f"; max rise during extract {rise['extract']:.1f} mm")
    env.show("SCRIPTED | FORWARD skill again, from the restored state", "ACTING: RIGHT arm | left arm: at rest")
    obs = prim.forward(env, obs)
    env.still()
    again = ev.matches(c.scores(obs), c.AFTER_FORWARD_TRUE)
    env.hold("SCRIPTED | the forward skill works again" if again else "SCRIPTED | the forward skill did NOT work again")
    env.close()
    return env.frames, env.stills, {"restored": restored, "rise_mm": round(rise["extract"], 2), "forward_again": again}


SUPPORT_TEXT = {
    "S0_no_support": ("S0 no support: left hand at rest", "left arm: at rest, far away"),
    "S1_hover": ("S1 5 mm hover, no press", "left arm: keeps its set-point 5 mm above the plate"),
    "S2_rest": ("S2 passive contact: resting on the plate", "left arm: set-point at the touch (0 mm)"),
    "S3_press": ("S3 active press: set-point 8 mm below", "left arm: keeps its set-point 8 mm below the plate"),
}


def support_run(env: Recorder, seed: int, name: str, approach: bool, depth) -> tuple[list, np.ndarray, float]:
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
    if approach:
        obs = prim.approach(env, obs)
    if depth is not None:
        obs, _ = prim.press(env, obs, depth)
    label, left = SUPPORT_TEXT[name]
    env.frames.clear()
    env.show(f"SCRIPTED | {label}", f"next: RIGHT arm lifts the peg | {left}")
    env.hold(env.title, env.acting)
    env.show(f"SCRIPTED | {label}", f"ACTING: RIGHT arm (extract) | {left}")
    before = len(env.frames)
    env.rises.clear()                                       # from here, one rise per lift frame
    with c.watching(env) as log:
        obs = prim.extract(env, obs)
    lift = env.frames[before:]
    peak = lift[int(np.argmax(env.rises))]
    rise = max(r["shift"][2] for r in log)
    verdict = "restored" if c.restored(c.scores(obs)) else "NOT restored"
    stabilized = "stabilized" if c.stabilized(rise) else "NOT stabilized"
    env.hold(f"SCRIPTED | {label}: {verdict}, {stabilized} (max rise {rise:.1f} mm)", f"no arm moves | {left}")
    frames = env.frames[:before] + [f for f in lift for _ in range(2)] + env.frames[-HOLD:]   # the lift at half speed
    return frames, peak, round(rise, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6500)
    args = ap.parse_args()
    ev.check_frozen()
    depth = ev.d_ref()
    paths = {k: OUT / f"{k}_seed{args.seed}" for k in ("socketpress_scripted", "support_comparison")}
    for stem in paths.values():
        for suffix in (".mp4", "_sheet.png"):
            if Path(f"{stem}{suffix}").exists():
                raise SystemExit(f"{stem}{suffix} exists; outputs are never overwritten")
    OUT.mkdir(parents=True, exist_ok=True)

    frames, stills, outcome = scripted_run(args.seed, depth)
    imageio.mimsave(f"{paths['socketpress_scripted']}.mp4", frames, fps=20)
    imageio.imwrite(f"{paths['socketpress_scripted']}_sheet.png",
                    np.concatenate([np.concatenate(stills[i:i + 4], axis=1) for i in (0, 4)], axis=0))
    record = next(r for r in ev.load("E12") if r["seed"] == args.seed)
    print(f"video 1: {outcome}; E12 record: restored {ev.matches(record['final'], c.GOAL_POSITIVE)}, "
          f"rise {record['lift']['max_rise_mm']} mm, forward again {ev.matches(record['forward_again'], c.AFTER_FORWARD_TRUE)}")

    env = make()
    panels, peaks, rises = [], [], {}
    for name, approach, d in ev.SUPPORTS:
        f, peak, rises[name] = support_run(env, args.seed, name, approach, depth if d == "D_ref" else d)
        panels.append(f)
        peaks.append(peak)
    env.close()
    length = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (length - len(p)) for p in panels]
    grid = [np.concatenate([np.concatenate(fs[:2], axis=1), np.concatenate(fs[2:], axis=1)], axis=0) for fs in zip(*panels)]
    imageio.mimsave(f"{paths['support_comparison']}.mp4", grid, fps=20)
    imageio.imwrite(f"{paths['support_comparison']}_sheet.png",
                    np.concatenate([np.concatenate(peaks[:2], axis=1), np.concatenate(peaks[2:], axis=1)], axis=0))
    recorded = {r["condition"]: r["max_rise_mm"] for r in ev.load("S") if r["seed"] == args.seed}
    print(f"video 2 rises: {rises}; S record: {recorded}")
    print("wrote", *[f"{p}.mp4" for p in paths.values()])


if __name__ == "__main__":
    main()
