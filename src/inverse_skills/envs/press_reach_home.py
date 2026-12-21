"""SocketPress with a reaching handoff, with in_region(socket,home) tightened (2026-12-21).

Option A's Stage 4 (artifacts/press_reach_train_20261217/REPORT.md §6) found that a learned press could
meet its contract while the next skills could not work: in_region(socket,home) stayed robustly true up to
13.1 mm from home. The calibration on scenes 9400-9419 (artifacts/press_home_20261218/PROTOCOL.md §3-4,
calibration/values.json) found the smallest displacement at which a skill failed, s_fail = 8.81 mm (the
forward skill, run again after a working extraction). The frozen rule then sets:

  * half-width = s_fail rounded down to 0.5 mm = 8.5 mm (was 20 mm);
  * temperature = half-width / 2 = 4.25 mm (was 10 mm), so the predicate keeps its shape.

It is robustly true up to 5.55 mm and robustly false from 11.45 mm. The goal only gets stricter.

What changes: those two constants, in this module only. The predicate's form (margin = half-width - the
largest per-axis displacement from home), every other predicate, the library, the skills, the press
executive, press_reach and the frozen Method are unchanged. `bound` runs press_reach's bindings with
this registry in place of press_reach.registry, and restores both on leaving.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np

from inverse_skills.envs import press_predicates as ppr
from inverse_skills.envs import press_reach as pr
from inverse_skills.predicates.base import PredicateRegistry, PredicateResult

HOME_HALF = 0.0085        # m; from artifacts/press_home_20261218/calibration/values.json
HOME_TEMP = HOME_HALF / 2


@dataclass(frozen=True)
class TightHomePredicate(ppr.SocketAtHomePredicate):
    """in_region(socket,home), tightened. Margin = HOME_HALF - the largest per-axis displacement from home."""

    def evaluate(self, scene) -> PredicateResult:
        socket = scene.get_object("socket")
        shift = np.asarray(socket.pose.position, dtype=np.float64) - np.asarray(socket.metadata["home"])
        return PredicateResult(self.name, self.args, margin=HOME_HALF - float(np.max(np.abs(shift))),
                               temperature=HOME_TEMP)


def registry() -> PredicateRegistry:
    """press_reach's six predicates, with in_region(socket,home) tightened."""
    return PredicateRegistry([ppr.InSocketPredicate(), ppr.AbovePredicate(), TightHomePredicate(),
                              ppr.GraspedPredicate(), ppr.PressingPredicate(), pr.VicinityPredicate()])


def constants() -> dict[str, float]:
    return {"half_width_m": HOME_HALF, "temperature_m": HOME_TEMP}


@contextlib.contextmanager
def bound():
    """press_reach.bound() with this registry. press_reach.registry is swapped for this module's while
    inside, so press_reach.scores, press_reach.bound and every script that calls press_reach.registry()
    use the tightened predicate. Yields the primitives in use, as press_reach.bound does."""
    saved = pr.registry
    pr.registry = registry
    try:
        with pr.bound() as primitives:
            yield primitives
    finally:
        pr.registry = saved
