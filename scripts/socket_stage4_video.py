"""Stage 4 video for SocketPeg-v1: one forward-and-inverse sequence through the pipeline.

The steps of socket_stage4_execute.py for one test scene: the forward insertion, the measured
symbolic state, the goal from the extracted operator, the plan, and its execution by the socket
executive. The first caption line names what is running; the next two show the predicate scores,
green once a predicate holds (>= 0.8); the last the socket's shift from home and the left
fingers' pinch forces.

Conditions:
  full       the hole filled by a trained run's selected securing skill (--run)
  scripted   the scripted securing grasp in the library (the reference)
  unsecured  why the hole exists: after the forward skill, the library's extract with the left hand
             at rest (Stage 0, part B). The clip's friction lifts the socket with the peg.

SocketPeg-v1 has no render camera, and its source is frozen, so this script renders a subclass with
one added camera and nothing else. For "full" and "scripted" the outcome is compared with the
evaluation's record of the same scene (--evaluation), to show the filmed episode is the evaluated one.

Outputs: <out-dir>/socketpeg_<condition>_seed<seed>.mp4 and *_sheet.png
Run: PYTHONNOUSERSITE=1 python scripts/socket_stage4_video.py full --run <run dir> --seed 1000
"""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import cv2
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from stable_baselines3 import SAC

import inverse_skills.envs  # noqa: F401  (registers SocketPeg-v1)
from inverse_skills.envs import socket_domain as sdm
from inverse_skills.envs import socket_executive as ex
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.envs.socket_env import SocketPegEnv
from inverse_skills.envs.socket_hole_env import load_spec
from inverse_skills.operators import hole_planner as hp
from inverse_skills.operators.hole_planner import spec_target
from inverse_skills.operators.literals import ROBUST_TRUE

torch.set_num_threads(1)

HOLD = 40   # frames a title card stays up
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_HOLDS = (120, 220, 130)
_DOES_NOT = (175, 175, 180)


@register_env("SocketPegRender-v1", max_episode_steps=100000)
class SocketPegRender(SocketPegEnv):
    """SocketPeg-v1 with a render camera, beside the two arms, looking at the socket and the rack."""

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.50, 0.08, 0.36], [0.0, 0.09, 0.14])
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
        top = out.shape[0] - 92                    # the caption sits at the bottom, over the table
        cv2.rectangle(box, (0, top), (out.shape[1], out.shape[0]), (12, 12, 12), -1)
        cv2.addWeighted(box, 0.62, out, 0.38, 0, out)
        cv2.putText(out, self.title, (10, top + 20), _FONT, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
        items = sorted(ex.scores(self._obs).items())
        for row, chunk in enumerate((items[:4], items[4:])):
            x = 10
            for key, value in chunk:
                text = f"{key} {value:.2f}"
                cv2.putText(out, text, (x, top + 40 + 18 * row), _FONT, 0.38, _HOLDS if value >= ROBUST_TRUE else _DOES_NOT,
                            1, cv2.LINE_AA)
                x += cv2.getTextSize(text, _FONT, 0.38, 1)[0][0] + 12
        shift = np.abs(prim.socket_pos(self._obs) - prim.home(self._obs)).max() * 1000
        pinch = prim.pinch(self._obs, "left")
        cv2.putText(out, f"socket shift from home {shift:.0f} mm   left pinch {pinch[0]:.1f} / {pinch[1]:.1f} N",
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


@contextmanager
def titled(env: FrameRecorder, steps, skill: str):
    """Caption each plan step while the executive runs it; what runs is unchanged."""
    names = [s.name for s in steps]
    titles = {s.name: f"INVERSE {i}/{len(steps)}: {s.name}" + (f" - {skill}" if (s.hole_for or s.learned_for) else
                                                                " - library")
              for i, s in enumerate(steps, 1)}
    primitives, run_learned = dict(ex.PRIMITIVES), ex.run_learned

    def wrap(name, motion):
        def run(e, obs):
            env.title = titles.get(name, name)
            obs = motion(e, obs)
            env.still()
            return obs
        return run

    def learned(e, obs, policy, target, steps=ex.LEARNED_STEPS, on_step=None):
        env.title = next(titles[n] for n in names if f"[{target}]" in n)
        obs = run_learned(e, obs, policy, target, steps, on_step)
        env.still()
        return obs

    for name, motion in primitives.items():
        ex.PRIMITIVES[name] = wrap(name, motion)
    ex.run_learned = learned
    try:
        yield
    finally:
        ex.PRIMITIVES.update(primitives)
        ex.run_learned = run_learned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("condition", choices=("full", "scripted", "unsecured"))
    ap.add_argument("--run", type=Path, help="a training run's folder (condition full)")
    ap.add_argument("--checkpoint", default="sac_hole_best", help="the run's selected checkpoint (condition full)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--operator", type=Path, default=Path("artifacts/socket/stage1_operator.json"))
    ap.add_argument("--spec", type=Path, default=Path("artifacts/socket/hole_spec.json"))
    ap.add_argument("--evaluation", type=Path, help="the Stage 4 record of this run (or of the references)")
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/socketpeg_20261211/videos"))
    args = ap.parse_args()
    stem = args.out_dir / f"socketpeg_{args.condition}_seed{args.seed}"
    if Path(f"{stem}.mp4").exists():
        raise SystemExit(f"{stem}.mp4 exists; outputs are never overwritten")

    env = FrameRecorder(gym.make("SocketPegRender-v1", obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                                 sim_backend="cpu", render_mode="rgb_array"))
    env.title = f"scene {args.seed}: the start"
    obs = prim.reset(env, args.seed)
    env.still()
    env.title = "FORWARD, the demonstrated skill: insert(peg) with the right arm"
    obs = prim.forward_insert(env, obs)
    env.still()

    if args.condition == "unsecured":
        env.hold("the library's extract(peg,right) without securing the socket")
        env.title = "extract(peg,right), the left hand at rest"
        obs = prim.extract(env, obs)
        env.still()
        shift = np.abs(prim.socket_pos(obs) - prim.home(obs)).max() * 1000
        env.hold(f"the clip's friction lifted the socket: {shift:.0f} mm from home")
        report_line = f"unsecured extraction: socket {shift:.0f} mm from home"
    else:
        state = hp.symbolic_state(ex.scores(obs))
        env.hold("measured after the forward skill: " + ", ".join(sorted(state)))
        goal = sdm.goal_from_operator(args.operator)
        env.hold(f"goal, the inverted operator: {', '.join(sorted(goal[0]))}")
        env.hold(f"   and not {', '.join(sorted(goal[1]))}")
        if args.condition == "full":
            spec = load_spec(args.spec)
            sac_seed = json.loads((args.run / "config.json").read_text())["seed"]
            policy = SAC.load(args.run / args.checkpoint, device="cuda")   # as socket_stage4_execute.py
            domain, learned, skill = sdm.domain(), {spec_target(spec): policy}, f"learned SAC policy (seed {sac_seed})"
            result = hp.plan(domain, state, *goal)
        else:
            domain, learned, skill = sdm.domain(extra_actions=[sdm.scripted_secure()]), {}, "scripted reference"
            result = hp.plan(domain, state, *goal, max_delegated=0)
        if not result:
            raise SystemExit(f"no plan from {sorted(state)}")
        env.hold("plan: " + " -> ".join(result.actions))
        with titled(env, list(result.steps), skill):
            obs, report = ex.execute_plan(env, obs, list(result.steps), goal=goal, domain=domain, learned=learned)
        failed = next((s for s in report.steps if not s.ok), None)
        env.hold("complete goal met, measured: the peg in its rack, the socket home, both hands open and away"
                 if report.goal_met else f"NOT restored: {failed.action}: {failed.detail}" if failed
                 else "NOT restored: " + ", ".join(report.goal_unmet))
        report_line = f"video: complete goal {'met' if report.goal_met else 'NOT met'}, plan {' -> '.join(result.actions)}"
        if args.evaluation is not None:
            record = json.loads(args.evaluation.read_text())["conditions"][args.condition]["rows"]
            row = next((r for r in record if r["seed"] == args.seed), None)
            if row is not None:
                # The video films the first forward attempt; a re-rolled scene would not be the evaluated one.
                same = (row["forward_rerolls"] == 0
                        and row["complete_goal"]["met"] == bool(report.goal_met) and row["plan"] == list(result.actions)
                        and [(s["action"], s["ok"], s["attempts"]) for s in row["steps"]]
                        == [(s.action, s.ok, s.attempts) for s in report.steps])
                report_line += (f"\nevaluation record: complete goal {'met' if row['complete_goal']['met'] else 'NOT met'};"
                                f" no forward re-roll, and the same plan, steps, outcomes and attempts: {same}")
    env.close()
    print(report_line)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(f"{stem}.mp4", env.frames, fps=args.fps)
    imageio.imwrite(f"{stem}_sheet.png", np.concatenate(env.stills[:8], axis=1))
    print(f"wrote {stem}.mp4 ({len(env.frames)} frames) and {stem}_sheet.png")


if __name__ == "__main__":
    main()
