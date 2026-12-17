"""SocketPress with a reaching handoff: the two videos (artifacts/press_reach_20261217/PROTOCOL.md §6).
Everything filmed is SCRIPTED: no learned skill exists.

  1. scripted_forward_inverse_seed<S>.mp4: from the reset (the peg already in the right hand), the forward
     skill; then grasp, approach (to the waiting pose outside the plate), the scripted slide and 8 mm press
     (standing in for the missing skill), extract, withdraw; then the forward skill again. Part E's sequence.
  2. unsupported_comparison_seed<S>.mp4: four panels, from the handoff through extract(peg,right):
       A. the left hand at rest: no support;
       B. the left hand at the new waiting pose, and nothing else: the new handoff, extracted without the
          missing skill;
       C. the left hand at SocketPress's old 5 mm hover, and nothing else: the old handoff, for comparison;
       D. the scripted slide and 8 mm press from the waiting pose.
     The lift is shown at half speed.

Every frame shows: SCRIPTED; which arm acts and what the other does; the six predicate scores (green once
robustly true; tcp_near is the widened one); the press force as `pressing` reads it; the contact force
between the left arm and the socket at the end of the step; the socket's rise (and its largest so far),
sideways shift and tilt; and the left arm's clearance from the plate's footprint (negative = over it).
Each run is compared with the evaluation's record of the same scene.

Outputs in artifacts/press_reach_20261217/video/ (never overwritten): the two videos and a still sheet for
each (*_sheet.png: one still per step; for the comparison, each panel at its largest rise).
Run: PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_video.py --seed 8100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env

import press_reach_feasibility as ev
import press_stage0b_common as c
import press_stage0c_video as v0c
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs.press_env import SocketPressEnv
from inverse_skills.operators.literals import ROBUST_TRUE

OUT = ev.OUT / "video"
HOLD = v0c.HOLD
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WHITE, _GREEN, _GREY, _ORANGE = (245, 245, 245), (120, 220, 130), (175, 175, 180), (255, 190, 90)
_BOX = 134


@register_env("SocketPressReachRender-v1", max_episode_steps=100000)
class SocketPressReachRender(SocketPressEnv):
    """SocketPress-v1 with a render camera beside the arms, aimed between the waiting pose and the socket."""

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.62, -0.12, 0.40], [0.0, -0.11, 0.06])
        return CameraConfig("render_camera", pose=pose, width=640, height=480, fov=1.0, near=0.01, far=100)


def left_on_socket_n(env) -> float:
    """The contact force between any left-arm link and the socket at the end of the last substep."""
    u = env.unwrapped
    left = {link._bodies[0].entity for link in u.left_agent.robot.links}
    socket = {link._bodies[0].entity for link in u.socket.links}
    total = 0.0
    for contact in u.scene.px.get_contacts():
        a, b = contact.bodies[0].entity, contact.bodies[1].entity
        if contact.points and ((a in left and b in socket) or (b in left and a in socket)):
            total += float(np.linalg.norm(sum(p.impulse for p in contact.points))) / u.scene.px.timestep
    return total


class Recorder(v0c.Recorder):
    """Stage 0c's recorder, with press_reach's predicates and two more readings in the caption."""

    def captioned(self) -> np.ndarray:
        out = self._raw.copy()
        box = out.copy()
        top = out.shape[0] - _BOX
        cv2.rectangle(box, (0, top), (out.shape[1], out.shape[0]), (12, 12, 12), -1)
        cv2.addWeighted(box, 0.66, out, 0.34, 0, out)
        cv2.putText(out, self.title, (10, top + 18), _FONT, 0.46, _WHITE, 1, cv2.LINE_AA)
        cv2.putText(out, self.acting, (10, top + 38), _FONT, 0.40, _ORANGE, 1, cv2.LINE_AA)
        items = sorted(pr.scores(self._obs).items())
        for row, chunk in enumerate((items[:3], items[3:])):
            x = 10
            for key, value in chunk:
                text = f"{key} {value:.2f}"
                cv2.putText(out, text, (x, top + 58 + 17 * row), _FONT, 0.37,
                            _GREEN if value >= ROBUST_TRUE else _GREY, 1, cv2.LINE_AA)
                x += cv2.getTextSize(text, _FONT, 0.37, 1)[0][0] + 12
        shift = (prim.socket_pos(self._obs) - prim.home(self._obs)) * 1000
        force = c.sustained(self._obs, ppr.PRESS_WINDOW)
        gap, _ = ev.footprint_gap(self.env)
        cv2.putText(out, f"socket rise {shift[2]:.1f} mm (max {self.max_rise:.1f}), sideways {np.hypot(shift[0], shift[1]):.1f} mm, "
                         f"tilt {prim.socket_tilt_deg(self._obs):.1f} deg",
                    (10, top + 104), _FONT, 0.37, _WHITE, 1, cv2.LINE_AA)
        cv2.putText(out, f"left press force {force:.0f} N | left arm-socket contact {left_on_socket_n(self.env):.1f} N | "
                         f"left arm clearance from the plate {gap * 1000:.0f} mm",
                    (10, top + 122), _FONT, 0.37, _WHITE, 1, cv2.LINE_AA)
        return out


def make() -> Recorder:
    return Recorder(gym.make("SocketPressReachRender-v1", obs_mode="state_dict", control_mode=prim.CONTROL_MODE,
                             sim_backend="cpu", render_mode="rgb_array"))


def scripted_run(seed: int) -> tuple[list, list, dict]:
    env = make()
    env.show(f"SCRIPTED | scene {seed}: the start, the peg already in the right hand", "no arm moves")
    obs = prim.reset(env, seed)
    env.still()
    env.show("SCRIPTED | FORWARD skill (demonstrated): insert, open, rise", "ACTING: RIGHT arm | left arm: at rest")
    obs = prim.forward(env, obs)
    env.still()
    env.hold("SCRIPTED | INVERSE: the library, with the scripted slide and 8 mm press in the hole")
    rise = {}
    sequence = (
        ("SCRIPTED | INVERSE 1/5: grasp(peg,right) - library", "ACTING: RIGHT arm (regrasp) | left arm: at rest",
         prim.grasp),
        ("SCRIPTED | INVERSE 2/5: approach(socket,left) - library",
         "ACTING: LEFT arm (to the waiting pose, outside the plate) | right arm: holds the peg", pr.approach),
        ("SCRIPTED | INVERSE 3/5: slide over the plate and press 8 mm (stands in for the missing skill)",
         "ACTING: LEFT arm (slide, down until touching, set-point 8 mm below) | right arm: holds the peg",
         lambda e, o: pr.scripted_press(e, o, ev.D_REF)[0]),
        ("SCRIPTED | INVERSE 4/5: extract(peg,right) - library",
         "ACTING: RIGHT arm (lift 150 mm) | left arm: keeps its set-point, still pressing", "extract"),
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
    final = pr.scores(obs)
    restored = ev.goal_met(final)
    env.hold(("SCRIPTED | restored: the complete goal holds" if restored else "SCRIPTED | NOT restored")
             + f"; max rise during extract {rise['extract']:.1f} mm")
    env.show("SCRIPTED | FORWARD skill again, from the restored state", "ACTING: RIGHT arm | left arm: at rest")
    obs = prim.forward(env, obs)
    env.still()
    again = ev.matches(pr.scores(obs), c.AFTER_FORWARD_TRUE)
    env.hold("SCRIPTED | the forward skill works again" if again else "SCRIPTED | the forward skill did NOT work again")
    env.close()
    return env.frames, env.stills, {"restored": restored, "rise_mm": round(rise["extract"], 2), "forward_again": again}


PANELS = (
    ("A_rest", "A. left hand at rest: no support", "left arm: at rest, far away"),
    ("B_waiting", "B. NEW handoff: waiting pose outside the plate, no skill", "left arm: keeps its set-point at the waiting pose"),
    ("C_old_hover", "C. OLD handoff: 5 mm above the press point, no skill", "left arm: keeps its set-point 5 mm above the plate"),
    ("D_press", "D. from the waiting pose: scripted slide and 8 mm press", "left arm: keeps its set-point 8 mm below the plate"),
)


def panel_run(env: Recorder, seed: int, name: str, label: str, left: str) -> tuple[list, np.ndarray, float]:
    obs = prim.grasp(env, prim.forward(env, prim.reset(env, seed)))
    if name == "B_waiting":
        obs = pr.approach(env, obs)
    elif name == "C_old_hover":
        obs = prim.approach(env, obs)
    elif name == "D_press":
        obs, _ = pr.scripted_press(env, pr.approach(env, obs), ev.D_REF)
    env.frames.clear()
    env.show(f"SCRIPTED | {label}", f"next: RIGHT arm lifts the peg | {left}")
    env.hold(env.title, env.acting)
    env.show(f"SCRIPTED | {label}", f"ACTING: RIGHT arm (extract) | {left}")
    before = len(env.frames)
    env.rises.clear()
    with c.watching(env) as log:
        obs = prim.extract(env, obs)
    lift = env.frames[before:]
    peak = lift[int(np.argmax(env.rises))]
    rise = max(r["shift"][2] for r in log)
    verdict = "peg out, socket home" if c.restored(pr.scores(obs)) else "socket NOT home / peg NOT out"
    held = "held down" if c.stabilized(rise) else "NOT held down"
    env.hold(f"SCRIPTED | {label[:2]} {verdict}, {held} (max rise {rise:.1f} mm)", f"no arm moves | {left}")
    frames = env.frames[:before] + [f for f in lift for _ in range(2)] + env.frames[-HOLD:]
    return frames, peak, round(rise, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=8100)
    args = ap.parse_args()
    ev.check_frozen()
    paths = {k: OUT / f"{k}_seed{args.seed}" for k in ("scripted_forward_inverse", "unsupported_comparison")}
    for stem in paths.values():
        for suffix in (".mp4", "_sheet.png"):
            if Path(f"{stem}{suffix}").exists():
                raise SystemExit(f"{stem}{suffix} exists; outputs are never overwritten")
    OUT.mkdir(parents=True, exist_ok=True)

    frames, stills, outcome = scripted_run(args.seed)
    imageio.mimsave(f"{paths['scripted_forward_inverse']}.mp4", frames, fps=20)
    imageio.imwrite(f"{paths['scripted_forward_inverse']}_sheet.png",
                    np.concatenate([np.concatenate(stills[i:i + 4], axis=1) for i in (0, 4)], axis=0))
    record = next(r for r in ev.load("E") if r["seed"] == args.seed)
    print(f"video 1: {outcome}; E record: restored {record['goal_met']}, rise {record['lift']['max_rise_mm']} mm, "
          f"forward again {ev.matches(record['forward_again'], c.AFTER_FORWARD_TRUE)}")

    env = make()
    panels, peaks, rises = [], [], {}
    for name, label, left in PANELS:
        f, peak, rises[name] = panel_run(env, args.seed, name, label, left)
        panels.append(f)
        peaks.append(peak)
    env.close()
    length = max(len(p) for p in panels)
    panels = [p + [p[-1]] * (length - len(p)) for p in panels]
    grid = [np.concatenate([np.concatenate(fs[:2], axis=1), np.concatenate(fs[2:], axis=1)], axis=0) for fs in zip(*panels)]
    imageio.mimsave(f"{paths['unsupported_comparison']}.mp4", grid, fps=20)
    imageio.imwrite(f"{paths['unsupported_comparison']}_sheet.png",
                    np.concatenate([np.concatenate(peaks[:2], axis=1), np.concatenate(peaks[2:], axis=1)], axis=0))
    w = next(r for r in ev.load("W") if r["seed"] == args.seed)
    print(f"video 2 rises: {rises}; W record: at rest {w['at_rest']['max_rise_mm']} mm, "
          f"waiting {w['unsupported']['max_rise_mm']} mm; E record (press) {record['lift']['max_rise_mm']} mm")
    print("wrote", *[f"{p}.mp4" for p in paths.values()])


if __name__ == "__main__":
    main()
