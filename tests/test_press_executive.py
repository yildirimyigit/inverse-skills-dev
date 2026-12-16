"""The press executive and the draft press interface, without the simulator."""

from types import SimpleNamespace

import numpy as np

from inverse_skills.envs import press_domain as pdm
from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_primitives as prim
from inverse_skills.envs import press_skill_io as skill_io


def test_the_press_executive_binds_every_library_action():
    assert {action.name for action in pdm.library()} == set(pex.PRIMITIVES)


def _fake(monkeypatch, hand):
    env = SimpleNamespace(unwrapped=SimpleNamespace(setpoint={"left": np.array(hand, dtype=np.float64)}))
    monkeypatch.setattr(prim, "tcp", lambda obs, arm: np.array(hand, dtype=np.float64))
    monkeypatch.setattr(prim, "step", lambda env_, obs, moving=None: obs)
    return env


def test_each_axis_moves_by_its_own_step(monkeypatch):
    env = _fake(monkeypatch, [0.0, 0.0, 0.0])
    skill_io.act(env, None, [1.0, -1.0, -1.0], step=(0.005, 0.005, 0.025), lead=1.0)
    assert np.allclose(env.unwrapped.setpoint["left"], [0.005, -0.005, -0.025])


def test_the_set_point_stays_within_the_lead_of_the_hand(monkeypatch):
    env = _fake(monkeypatch, [0.1, 0.2, 0.3])
    skill_io.act(env, None, [0.0, 0.0, -1.0], step=(0.005, 0.005, 0.025), lead=0.01)
    assert np.allclose(env.unwrapped.setpoint["left"], [0.1, 0.2, 0.29])
