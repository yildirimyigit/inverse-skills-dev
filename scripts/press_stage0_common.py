"""Shared pieces of SocketPress Stage 0 (artifacts/press_stage0_20261216/PROTOCOL.md).

Every episode starts fresh from its seed: an episode takes about 5 s, so nothing is cached or
restored from a saved state.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

import inverse_skills.envs  # noqa: F401  (registers SocketPress-v1)
from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_primitives as prim
from inverse_skills.operators.literals import ROBUST_FALSE, ROBUST_TRUE

CALIBRATION = tuple(range(6000, 6030))
EVALUATION = tuple(range(6100, 6150))
EXPLORATION = tuple(range(6200, 6250))
OUT = Path("artifacts/press_stage0_20261216")

PRESS_DEPTHS = (0.0, 0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.012, 0.016, 0.020)
MAX_RISE_MM = 1.0                      # an extraction fails if the socket rises more than this (PROTOCOL §5c)
SPIKE_SPEEDS = (0.010, 0.025)          # m per step of the descent before the pattern
SPIKE_PATTERNS = ("at_touch", "rise", "light", "bounce")
PATTERN_STEPS = 12                     # steps logged after the pattern begins
SETTLE_STEPS = 10                      # E6: the settled force is read this many steps after the pattern


def make(**params):
    return gym.make("SocketPress-v1", obs_mode="state_dict", control_mode="pd_ee_target_delta_pos",
                    sim_backend="cpu", params=params or None)


def scores(obs) -> dict[str, float]:
    return {k: float(r.score) for k, r in ppr.registry().evaluate_all(prim.obs_to_scene(obs)).items()}


def robust(scores_: dict[str, float]) -> dict[str, list[str]]:
    return {"true": sorted(k for k, v in scores_.items() if v >= ROBUST_TRUE),
            "false": sorted(k for k, v in scores_.items() if v <= ROBUST_FALSE),
            "uncertain": sorted(k for k, v in scores_.items() if ROBUST_FALSE < v < ROBUST_TRUE)}


def sustained(obs, window: int) -> float:
    """The force pressing would read with this window."""
    return float(min(np.min(prim.press_history(obs)[-window:]), prim.press_end(obs)))


def succeeded(s: dict[str, float], max_rise_mm: float) -> bool:
    """An extraction succeeded: the peg robustly out, the socket robustly home, the peg still held, and
    the socket never rose more than MAX_RISE_MM during the lift (the press held it down throughout)."""
    return (s["in_socket(peg)"] <= ROBUST_FALSE and s["in_region(socket,home)"] >= ROBUST_TRUE
            and s["grasped(peg,right)"] >= ROBUST_TRUE and max_rise_mm <= MAX_RISE_MM)


def shift_mm(obs) -> list[float]:
    return [round(float(v) * 1000, 2) for v in prim.socket_pos(obs) - prim.home(obs)]


def tip_offset_mm(obs) -> float:
    return round(float(np.linalg.norm(prim.peg_bottom(obs)[:2] - prim.socket_pos(obs)[:2])) * 1000, 2)


def left_contacts(env) -> tuple[float, float]:
    """The left arm's contact forces (N) on the peg and on the right arm, at the end of the step."""
    u = env.unwrapped
    left = {link._bodies[0].entity for link in u.left_agent.robot.links}
    right = {link._bodies[0].entity for link in u.right_agent.robot.links}
    peg = u.peg._bodies[0].entity
    on_peg = on_right = 0.0
    for contact in u.scene.px.get_contacts():
        a, b = contact.bodies[0].entity, contact.bodies[1].entity
        if not ({a, b} & left):
            continue
        force = float(np.linalg.norm(sum(p.impulse for p in contact.points))) / u.scene.px.timestep if contact.points else 0.0
        other = b if a in left else a
        if other is peg:
            on_peg += force
        elif other in right:
            on_right += force
    return on_peg, on_right


@contextlib.contextmanager
def watching(env, with_scores: bool = False):
    """Record every control step taken by the primitives (and by press_skill_io) while active."""
    log: list[dict] = []
    original = prim.step

    def step(env_, obs, moving=None):
        obs = original(env_, obs, moving)
        on_peg, on_right = left_contacts(env_)
        row = {"left_on_peg": on_peg, "left_on_right": on_right, "shift": shift_mm(obs),
               "tilt": prim.socket_tilt_deg(obs), "step_mean": float(prim.press_history(obs)[-1]),
               "end": prim.press_end(obs)}
        if with_scores:
            row["scores"] = scores(obs)
        log.append(row)
        return obs

    prim.step = step
    try:
        yield log
    finally:
        prim.step = original


def handoff(env, seed: int):
    """The forward skill, then the library's prefix up to the hole: grasp, approach."""
    obs = prim.reset(env, seed)
    obs = prim.forward(env, obs)
    obs = prim.grasp(env, obs)
    return prim.approach(env, obs)


def offset_press(env, obs, offset, depth: float):
    """The scripted press at the press point moved by `offset` (x, y; metres)."""
    if np.any(offset):
        hover = prim.hover_point(obs) + np.array([offset[0], offset[1], 0.0])
        obs = prim.move(env, obs, "left", hover, steps=60, tol=0.002)
    return prim.press(env, obs, depth)


def spike(env, obs, speed: float, pattern: str) -> tuple[object, list[dict]]:
    """K4/E6: descend at `speed` until touching, then the pattern; log each step from the pattern's
    start (step mean, end-of-step force, the would-be sustained force for each window)."""
    u = env.unwrapped
    target = u.setpoint["left"].copy()
    for _ in range(20):
        target[2] -= speed
        u.setpoint["left"] = target.copy()
        obs = prim.step(env, obs)
        if prim.press_history(obs)[-1] > 0.5:
            break
    touch = prim.tcp(obs, "left").copy()
    rows = []

    def log(obs_):
        rows.append({"step_mean": float(prim.press_history(obs_)[-1]), "end": prim.press_end(obs_),
                     "sustained": {w: sustained(obs_, w) for w in (1, 2, 3, 4)},
                     "pressing_score": scores(obs_)["pressing(socket,left)"]})

    if pattern == "bounce":
        for i in range(10):                              # five down-up bounces of 25 mm
            u.setpoint["left"] = touch + np.array([0.0, 0.0, -0.025 if i % 2 == 0 else 0.025])
            obs = prim.step(env, obs)
            log(obs)
        u.setpoint["left"] = touch + np.array([0.0, 0.0, 0.025])
    else:
        dz = {"at_touch": 0.0, "rise": 0.02, "light": -0.002}[pattern]
        u.setpoint["left"] = touch + np.array([0.0, 0.0, dz])
    while len(rows) < PATTERN_STEPS:
        obs = prim.step(env, obs)
        log(obs)
    for _ in range(SETTLE_STEPS):
        obs = prim.step(env, obs)
    return obs, rows


def write_json(path: Path, data) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists: results are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
