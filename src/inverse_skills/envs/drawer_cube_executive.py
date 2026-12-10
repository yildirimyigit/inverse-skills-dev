"""The Drawer executive's contract, bound to SlidingDrawerCube-v1's vocabulary (P3, S2).

drawer_executive.execute_plan measures with the Drawer registry only, so it cannot see the cube. This
is the same procedure, step for step, with the measuring done by the cube registry:
  before a step   its scored preconditions, of both signs, robustly; refused if not met
  the step        a scripted controller, or the learned policy for the literal the step owes, run by
                  drawer_executive.run_learned, unchanged: the policy observes exactly what it did in
                  training (its observation never includes the cube)
  after it        every modelled effect, robustly; retried up to MAX_RETRIES
  fences          for a learned step, the literals the plan relies on across it
  monitor         the predicted Boolean state against the measured one, on every scored atom; this is
                  what checks the frame assumption that the learned step leaves the cube alone
  the goal        every goal literal robustly, and in the Boolean sense
"""

from __future__ import annotations

from collections.abc import Callable

from inverse_skills.envs import drawer_cube_predicates as cp
from inverse_skills.envs import drawer_cube_primitives as cprim
from inverse_skills.envs import drawer_executive as dex
from inverse_skills.envs import drawer_primitives as dprim
from inverse_skills.operators.hole_planner import Action, InvalidTransition, derive_fences, symbolic_state
from inverse_skills.operators.literals import join, robust_value, robustly_unmet

MAX_RETRIES = dex.MAX_RETRIES


def scores(obs) -> dict[str, float]:
    return {k: float(r.score) for k, r in cp.registry().evaluate_all(cprim.obs_to_scene(obs)).items()}


def execute_plan(env, obs, steps: list[Action], domain, goal: tuple[set[str], set[str]],
                 controllers: dict[str, Callable], learned: dict | None = None,
                 on_action: Callable[[str, int], None] | None = None):
    """As drawer_executive.execute_plan, measuring with the cube registry."""
    registry = cp.registry()
    learned = learned or {}
    report = dex.ExecutionReport()
    start = symbolic_state(scores(obs))
    if domain.violations(start):
        report.model_stopped = "the measured start breaks the model's constraints: " + "; ".join(domain.violations(start))
        start = None
    predicted = start
    for index, step in enumerate(steps):
        target = step.hole_for or step.learned_for
        name = step.name.split("(")[0]
        attempts, ok, detail = 0, False, ""
        while attempts < MAX_RETRIES:
            measured = scores(obs)
            unmet = robustly_unmet([l for l in step.precondition_literals if l.atom in measured], measured)
            if unmet:
                refused = "precondition not met: " + ", ".join(f"{l} ({measured[l.atom]:.2f})" for l in unmet)
                ok, detail = False, f"{detail}; retry refused, {refused}" if attempts else refused
                break
            if target is not None and target not in learned:
                ok, detail = False, f"no learned skill for {target}"
                break
            if target is None and name not in controllers:
                ok, detail = False, f"no controller for {step.name}"
                break

            attempts += 1
            if on_action is not None:
                on_action(step.name, attempts)
            if target is not None:
                obs = dex.run_learned(env, obs, learned[target], registry.get(target.atom), positive=target.positive)
            else:
                obs = controllers[name](env, obs)

            measured = scores(obs)
            missing = robustly_unmet([l for l in dex.modelled_effects(domain, step) if l.atom in measured], measured)
            ok = not missing
            detail = "expected effects measured" if ok else "effect not measured: " + ", ".join(
                f"{l} ({measured[l.atom]:.2f})" for l in missing)
            if ok:
                break

        divergence: list[str] = []
        fences_broken: list[str] = []
        after = scores(obs)
        if attempts and predicted is not None:
            if target is not None:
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
        report.steps.append(dex.StepReport(step.name, attempts, ok, detail, divergence,
                                           round(dprim.opening(obs) * 1000, 1), dprim.tilt_deg(obs),
                                           uncertain, fences_broken))
        if not ok:
            break

    final = scores(obs)
    report.final_scores = final
    report.final_opening_mm = round(dprim.opening(obs) * 1000, 1)
    literals = join(*goal)
    report.goal_unmet = [str(l) for l in robustly_unmet(literals, final)]
    report.goal_met = not report.goal_unmet
    report.goal_met_boolean = all(l.boolean_holds(final[l.atom]) for l in literals)
    return obs, report
