"""Stage 0b video for SocketPress-v1: the complete scripted forward and inverse, on one scene.

The sequence of Stage 0b's E2 (press_stage0b_evaluate.py): the forward skill (insert, open, rise);
the inverse from the library, with the scripted reference press (D_ref) in place of the missing
skill: grasp(peg,right), approach(socket,left), press, extract(peg,right), withdraw(left); then the
forward skill again from the restored state.

The first caption line names what is running. The next two show the six predicate scores, green
once robustly true (>= 0.8). The last shows the left hand's press force (as `pressing` reads it),
and the socket's rise and sideways shift from home.

SocketPress-v1 has no render camera, so this script renders a subclass with one added camera and
nothing else. If the scene is one of E2's, the outcome is compared with E2's record.

Outputs: <out-dir>/socketpress_scripted_seed<seed>.mp4 and *_sheet.png (never overwritten)
Run: PYTHONNOUSERSITE=1 python scripts/press_stage0b_video.py --seed 6300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env

import press_stage0b_common as c
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs.press_env import SocketPressEnv
from inverse_skills.operators.literals import ROBUST_TRUE

HOLD = 30   # frames a title card stays up
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_HOLDS = (120, 220, 130)
_DOES_NOT = (175, 175, 180)


@register_env("SocketPressRender-v1", max_episode_steps=100000)
class SocketPressRender(SocketPressEnv):
    """SocketPress-v1 with a render camera, beside the two arms, looking at the socket and the plate."""

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.62, -0.05, 0.42], [0.0, -0.03, 0.08])
        return CameraConfig("render_camera", pose=pose, width=640, height=480, fov=1.0, near=0.01, far=100)


class FrameRecorder(gym.Wrapper):
    """One captioned frame per control step; `title` sets the first caption line."""

    def __init__(self, env):
        super().__init__(env)
        self.title = ""
        self.frames: list[np.ndarray] = []
        self.stills: list[np.ndarray] = []
        self._raw = None
        self._obs = None

    def _grab(self, obs):
        self._raw = np.asarray(self.env.render().squeeze(0).cpu().numpy())
        self._obs = obs
        self.frames.append(self.captioned())

    def captioned(self) -> np.ndarray:
        out = self._raw.copy()
        box = out.copy()
        top = out.shape[0] - 92
        cv2.rectangle(box, (0, top), (out.shape[1], out.shape[0]), (12, 12, 12), -1)
        cv2.addWeighted(box, 0.62, out, 0.38, 0, out)
        cv2.putText(out, self.title, (10, top + 20), _FONT, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
        items = sorted(c.scores(self._obs).items())
        for row, chunk in enumerate((items[:3], items[3:])):
            x = 10
            for key, value in chunk:
                text = f"{key} {value:.2f}"
                cv2.putText(out, text, (x, top + 40 + 18 * row), _FONT, 0.38,
                            _HOLDS if value >= ROBUST_TRUE else _DOES_NOT, 1, cv2.LINE_AA)
                x += cv2.getTextSize(text, _FONT, 0.38, 1)[0][0] + 12
        shift = (prim.socket_pos(self._obs) - prim.home(self._obs)) * 1000
        force = c.sustained(self._obs, ppr.PRESS_WINDOW)
        cv2.putText(out, f"left press force {force:.0f} N   socket rise {shift[2]:.1f} mm, "
                         f"sideways {np.hypot(shift[0], shift[1]):.1f} mm",
                    (10, top + 82), _FONT, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
        return out

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._grab(obs)
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self._grab(out[0])
        return out

    def hold(self, title: str):
        """A title card: the current frame, held, with `title` as its caption."""
        self.title = title
        self.frames.extend([self.captioned()] * HOLD)

    def still(self):
        self.stills.append(self.frames[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6300)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out-dir", type=Path, default=c.OUT / "video")
    args = ap.parse_args()
    values = json.loads((c.OUT / "calibration" / "values.json").read_text())
    depth = values["D_ref_mm"] / 1000
    stem = args.out_dir / f"socketpress_scripted_seed{args.seed}"
    if Path(f"{stem}.mp4").exists():
        raise SystemExit(f"{stem}.mp4 exists; outputs are never overwritten")

    env = FrameRecorder(gym.make("SocketPressRender-v1", obs_mode="state_dict", control_mode=prim.CONTROL_MODE,
                                 sim_backend="cpu", render_mode="rgb_array"))
    rises = {}
    env.title = f"scene {args.seed}: the start, the peg in the right hand above the socket"
    obs = prim.reset(env, args.seed)
    env.still()
    env.title = "FORWARD (demonstrated): insert the peg, open, rise"
    obs = prim.forward(env, obs)
    env.still()
    env.hold("INVERSE, scripted: the library, with the reference press in place of the missing skill")
    sequence = (("INVERSE 1/5: grasp(peg,right) - library", prim.grasp),
                ("INVERSE 2/5: approach(socket,left) - library", prim.approach),
                (f"INVERSE 3/5: the scripted press, {values['D_ref_mm']:g} mm (stands in for the hole)",
                 lambda e, o: prim.press(e, o, depth)[0]),
                ("INVERSE 4/5: extract(peg,right) - library; the left hand keeps pressing", "extract"),
                ("INVERSE 5/5: withdraw(left) - library", prim.withdraw))
    for title, motion in sequence:
        env.title = title
        if motion == "extract":
            with c.watching(env) as log:
                obs = prim.extract(env, obs)
            rises["extract"] = max(r["shift"][2] for r in log)
        else:
            obs = motion(env, obs)
        env.still()
    final = c.robust(c.scores(obs))           # E2's test: every literal robust, the true ones exactly the goal
    restored = not final["uncertain"] and set(final["true"]) == set(c.GOAL_POSITIVE)
    env.hold(("restored: the peg out and held above the socket, the socket home, the left hand away"
              if restored else "NOT restored") + f"; the socket rose {rises['extract']:.1f} mm during extract")
    env.title = "FORWARD again, from the restored state"
    obs = prim.forward(env, obs)
    env.still()
    again = c.robust(c.scores(obs))
    again_ok = not again["uncertain"] and set(again["true"]) == c.AFTER_FORWARD_TRUE
    env.hold("the forward skill works again" if again_ok else "the forward skill did NOT work again")
    env.close()

    line = f"video: restored {restored}, rise during extract {rises['extract']:.2f} mm, forward again {again_ok}"
    record = c.OUT / "evaluation"
    rows = [r for p in sorted(record.glob("E12*.json")) for r in json.loads(p.read_text())]
    row = next((r for r in rows if r["seed"] == args.seed), None)
    if row is not None:
        same = (row["restored"] == restored and row["forward_again_ok"] == again_ok
                and abs(row["lift"]["max_rise_mm"] - round(rises["extract"], 2)) < 0.01)
        line += f"\nE2 record of scene {args.seed}: restored {row['restored']}, rise {row['lift']['max_rise_mm']} mm, " \
                f"forward again {row['forward_again_ok']}; the same outcome and rise: {same}"
    print(line)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(f"{stem}.mp4", env.frames, fps=args.fps)
    imageio.imwrite(f"{stem}_sheet.png", np.concatenate(env.stills[:8], axis=1))
    print(f"wrote {stem}.mp4 ({len(env.frames)} frames) and {stem}_sheet.png")


if __name__ == "__main__":
    main()
