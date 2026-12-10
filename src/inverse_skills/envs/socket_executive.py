"""Run a plan on SocketPeg-v1, checking every step against its own model, in signed literals.

The same contract as the Stow executive (`stow_executive.py`):
  before a step   its scored preconditions, of both signs, robustly;
  the step        a scripted primitive, or the learned policy for the signed literal the step owes,
                  run until that literal robustly holds or for LEARNED_STEPS steps; the other arm
                  holds where it was;
  after it        every effect the model says the step has: what it makes true must robustly hold,
                  what it makes false must robustly not; a failed step is retried, up to MAX_RETRIES;
  fences          for a learned step, the literals the plan relies on across it, reported if broken;
  monitor         the predicted Boolean state against the measured one, on scored atoms;
  the goal        every goal literal robustly, and in the Boolean sense.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from inverse_skills.envs import socket_predicates as spr
from inverse_skills.envs import socket_primitives as prim
from inverse_skills.envs import socket_skill_io as skill_io
from inverse_skills.operators.hole_planner import Action, InvalidTransition, derive_fences, symbolic_state
from inverse_skills.operators.literals import Literal, join, robust_value, robustly_unmet

MAX_RETRIES = 3
LEARNED_STEPS = 40

PRIMITIVES = {
    "pick(peg,right)": prim.pick,
    "extract(peg,right)": prim.extract,
    "place(peg,src,right)": prim.place,
    "insert(peg,right)": prim.insert,
    "retreat(right)": prim.retreat_right,
    "approach(socket,left)": prim.approach_left,
    "retreat(left)": prim.retreat_left,
    "release(socket,left)": prim.release_left,
    "grasp(socket,left)": prim.grasp_left,      # the ablation's scripted securing grasp only
}


@dataclass
class StepReport:
    action: str
    attempts: int
    ok: bool
    detail: str = ""
    divergence: list[str] = field(default_factory=list)
    uncertain: list[str] = field(default_factory=list)
    fences_broken: list[str] = field(default_factory=list)


@dataclass
class ExecutionReport:
    steps: list[StepReport] = field(default_factory=list)
    goal_met: bool | None = None
    goal_met_boolean: bool | None = None
    goal_unmet: list[str] = field(default_factory=list)
    final_scores: dict[str, float] = field(default_factory=dict)
    model_stopped: str = ""

    @property
    def ok(self) -> bool:
        return all(step.ok for step in self.steps) and bool(self.goal_met)

    def to_dict(self) -> dict:
        return {"steps": [vars(s) for s in self.steps], "goal_met": self.goal_met,
                "goal_met_boolean": self.goal_met_boolean, "goal_unmet": self.goal_unmet,
                "final_scores": self.final_scores, "model_stopped": self.model_stopped, "ok": self.ok}


def scores(obs) -> dict[str, float]:
    return {k: float(r.score) for k, r in spr.registry().evaluate_all(prim.obs_to_scene(obs)).items()}


def run_learned(env, obs, policy, target: Literal, steps: int = LEARNED_STEPS, on_step: Callable | None = None):
    """Drive a learned skill until the literal it owes robustly holds or the budget runs out."""
    predicate = spr.registry().get(target.atom)
    hold = {arm: prim.tcp(obs, arm) for arm in prim.ARMS}
    for _ in range(steps):
        if target.robustly_holds(predicate.evaluate(prim.obs_to_scene(obs)).score):
            break
        action, _ = policy.predict(skill_io.observe(obs, predicate, target.positive), deterministic=True)
        obs = skill_io.act(env, obs, action, hold)
        if on_step is not None:
            on_step(obs)
    return obs


def _modelled_effects(domain, step: Action):
    return join(domain.closure(step.add), domain.removes(step) - domain.closure(step.add))


def execute_plan(env, obs, steps: list[Action], goal=None, domain=None, learned: dict | None = None,
                 on_step: Callable | None = None) -> tuple[object, ExecutionReport]:
    """Run each planned step, verifying and retrying it; stop at the first step that cannot be made
    to work. `learned` maps the signed literal a learned step owes to its policy."""
    learned = dict(learned or {})
    report = ExecutionReport()
    start = symbolic_state(scores(obs)) if domain is not None else None
    if start is not None and domain.violations(start):
        report.model_stopped = "the measured start breaks the model's constraints: " + "; ".join(domain.violations(start))
        start = None
    predicted = start
    for index, step in enumerate(steps):
        measured = scores(obs)
        unmet = robustly_unmet([l for l in step.precondition_literals if l.atom in measured], measured)
        if unmet:
            report.steps.append(StepReport(step.name, 0, False, "precondition not met: " + ", ".join(
                f"{l} ({measured[l.atom]:.2f})" for l in sorted(unmet))))
            break
        target = step.hole_for or step.learned_for
        attempts, ok, detail = 0, False, ""
        for attempts in range(1, MAX_RETRIES + 1):
            if target is None:
                if step.name not in PRIMITIVES:
                    ok, detail = False, f"no primitive bound for {step.name}"
                    break
                obs = PRIMITIVES[step.name](env, obs)
            elif target not in learned:
                ok, detail = False, f"no policy for {target}"
                break
            else:
                obs = run_learned(env, obs, learned[target], target, on_step=on_step)
            after = scores(obs)
            if target is not None:
                ok, detail = target.robustly_holds(after[target.atom]), f"{target} {after[target.atom]:.2f}"
            else:
                ok, detail = True, ""
            if ok and domain is not None:
                missing = robustly_unmet([l for l in _modelled_effects(domain, step) if l.atom in after], after)
                if missing:
                    ok = False
                    detail += "; effect not measured: " + ", ".join(f"{l} ({after[l.atom]:.2f})" for l in sorted(missing))
            if ok:
                break
        after = scores(obs)
        divergence, fences_broken = [], []
        if predicted is not None:
            if target is not None and goal is not None:
                kept_true, kept_false = derive_fences(domain, start, steps, index, *goal)
                fences_broken = [str(l) for l in robustly_unmet(join(kept_true, kept_false), after)]
            try:
                predicted = domain.apply(predicted, step)
            except InvalidTransition as error:
                report.model_stopped, predicted = f"after {step.name}: {error}", None
        if predicted is not None:
            measured_state = symbolic_state(after)
            divergence = sorted(p for p in domain.scored if (p in predicted) != (p in measured_state))
        uncertain = sorted(k for k, v in after.items() if robust_value(v) == "uncertain")
        report.steps.append(StepReport(step.name, attempts, bool(ok), detail, divergence, uncertain, fences_broken))
        if not ok:
            break
    final = scores(obs)
    report.final_scores = final
    if goal is not None:
        literals = join(*goal)
        report.goal_unmet = [str(l) for l in robustly_unmet(literals, final)]
        report.goal_met = not report.goal_unmet
        report.goal_met_boolean = all(l.boolean_holds(final[l.atom]) for l in literals)
    return obs, report
