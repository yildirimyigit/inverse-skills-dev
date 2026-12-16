"""Stage 0b, symbolic only: would modelling "the peg leaving the socket makes pressing unreliable"
change the planner's plan or the hole spec? Option (B) of the report; the domain is NOT changed.

(A) the current domain: extract leaves pressing as it was (a frame literal).
(B) the same domain plus Disturbance(trigger=in_socket(peg), clobbers={pressing(socket,left)}):
    when in_socket changes, a pressing that held is deleted (no longer relied on).

Run: PYTHONNOUSERSITE=1 python artifacts/press_stage0b_20261216/symbolic/pressing_disturbance_check.py
Writes pressing_disturbance_check.json next to this script (never overwritten).
"""
import dataclasses
import json
from pathlib import Path

from inverse_skills.envs import press_domain as pdm
from inverse_skills.operators import hole_planner as hp

OUT = Path(__file__).with_suffix(".json")
start = frozenset({pdm.PEG_IN, pdm.SOCKET_HOME})          # after the forward skill, as measured in Stage 0
positive = [pdm.GRASPED, pdm.ABOVE, pdm.SOCKET_HOME]
negative = [pdm.PEG_IN, pdm.PRESSING, pdm.LEFT_NEAR]
results = {}
for name, domain in (("A_current", pdm.domain()),
                     ("B_disturbance", dataclasses.replace(pdm.domain(), disturbances=[
                         hp.Disturbance(trigger=pdm.PEG_IN, clobbers=frozenset({pdm.PRESSING}))]))):
    result = hp.plan(domain, start, positive, negative)
    spec = hp.hole_spec(domain, start, result, positive, negative)
    states, state = [], start
    for step in result.steps:
        state = domain.apply(state, step)
        states.append({"after": step.name, "state": sorted(state)})
    results[name] = {"plan": list(result.actions), "delegated": [str(l) for l in result.delegated],
                     "collateral": result.collateral, "cost": spec["cost"], "target": str(hp.spec_target(spec)),
                     "fences": sorted(map(str, hp.spec_fences(spec))), "predicted_states": states}
results["same_plan_and_spec"] = all(results["A_current"][k] == results["B_disturbance"][k]
                                    for k in ("plan", "delegated", "target", "fences"))
print(json.dumps(results, indent=1))
if OUT.exists():
    raise SystemExit(f"{OUT} exists: results are never overwritten")
OUT.write_text(json.dumps(results, indent=1))
