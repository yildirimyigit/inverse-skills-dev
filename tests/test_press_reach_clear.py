"""The experimental controller variants (press_reach_clear): at extract(peg,right), the left set-point's
horizontal lead is reset (to zero, or to the reference press's) and its vertical target kept; the binding
is restored on leaving."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from inverse_skills.envs import press_executive as pex
from inverse_skills.envs import press_reach as pr
from inverse_skills.envs import press_reach_clear as prc

ROOT = Path(__file__).resolve().parents[1]


def fake_env(left_setpoint):
    return SimpleNamespace(unwrapped=SimpleNamespace(setpoint={"left": np.asarray(left_setpoint, dtype=np.float64),
                                                               "right": np.zeros(3)}))


@pytest.mark.parametrize("lead", [(0.0, 0.0), prc.REFERENCE_LEAD_XY])
def test_reset_keeps_the_vertical_target(monkeypatch, lead):
    hand = np.array([0.10, -0.20, 0.05])
    monkeypatch.setattr(prc.prim, "tcp", lambda obs, arm: hand)
    env = fake_env([0.115, -0.185, 0.042])                      # 15 mm ahead along x and y, 8 mm below
    prc.reset_horizontal_lead(env, obs=None, lead_xy=lead)
    assert np.allclose(env.unwrapped.setpoint["left"], [0.10 + lead[0], -0.20 + lead[1], 0.042])
    assert np.allclose(env.unwrapped.setpoint["right"], 0.0)


def test_reference_lead_is_the_calibration_median():
    rows = [r for shard in sorted((ROOT / "artifacts/press_home_20261218/calibration").glob("shard*.json"))
            for r in json.loads(shard.read_text())["rows"] if r["drag_mm"] == 0]
    assert len(rows) == 20
    median = np.median([r["before_extract"]["lead_mm"][:2] for r in rows], axis=0) / 1000
    assert np.allclose(median, prc.REFERENCE_LEAD_XY, atol=5e-6)


def test_bound_resets_before_extract_and_restores(monkeypatch):
    hand = np.array([0.0, 0.0, 0.05])
    monkeypatch.setattr(prc.prim, "tcp", lambda obs, arm: hand)
    seen = []
    with pr.bound():
        original = pex.PRIMITIVES[prc.EXTRACT]
        pex.PRIMITIVES[prc.EXTRACT] = lambda env, obs: seen.append(env.unwrapped.setpoint["left"].copy()) or obs
        stub = pex.PRIMITIVES[prc.EXTRACT]
        with pytest.raises(RuntimeError):
            with prc.bound():
                env = fake_env([0.02, -0.01, 0.042])
                pex.PRIMITIVES[prc.EXTRACT](env, "obs")
                raise RuntimeError("leave the context by an error")
        assert pex.PRIMITIVES[prc.EXTRACT] is stub
        pex.PRIMITIVES[prc.EXTRACT] = original
    assert len(seen) == 1 and np.allclose(seen[0], [0.0, 0.0, 0.042])
