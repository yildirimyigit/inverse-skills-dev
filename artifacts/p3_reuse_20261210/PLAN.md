# P3, skill reuse, S1: the Drawer grasp at translated cabinet positions (plan, 2026-12-10)

Written before any S1 run. Approved scope (2026-12-10): S1 with the existing Drawer policies, no
retraining. The Method, the Drawer code and the policies are unchanged.

## 1. Question

Can a learned skill be reused, without retraining, where it was never trained? Three different
things can make that work or fail, and the evaluation keeps them apart:

1. **Geometric generalization, of the representation.** The predicates, the library and the
   policy's observation are all measured relative to the handle. If they are, a translated cabinet
   looks the same to the planner and to the policy, before the policy does anything.
2. **Closed-loop policy generalization.** The arm is in a different configuration, so the same
   command can move it differently, and the policy must correct with feedback. This is what the
   policy itself contributes.
3. **Symbolic operator reuse.** The planner puts the learned skill into a plan as an ordinary
   action, because the preconditions extracted from its own executions hold. Whether that
   applicability judgement is right is checked against what the policy then does.

## 2. Fixed inputs

- **Policies:** the four Round 2 targeted grasp policies,
  `artifacts/round2_20261112/R1_training/drawer/seed{0..3}_1794476593/sac_hole_best.zip`. Each is
  checked against its SHA-256 in that folder's `checkpoints.json` before loading.
- **Forward operator and goal:** `artifacts/signed_literals_20261111/E1_stage1/drawer_stage1_operator.json`.
- **Hole spec:** `artifacts/signed_literals_20261111/E2_stage2/drawer_hole_spec.json`. Handoff
  conditions: at_handle_standoff holds and handle_grasped does not.
- **Code:** the Drawer environment, primitives, predicates, domain, skill interface and executive,
  and the frozen planner and extractor, all as committed.

## 3. The translation

Each scene is reset as usual: the drawer's opening and the cabinet's ±5 mm placement come from the
seed, as in training. The cabinet (a fixed articulation root) is then moved by (dx, dy). Nothing
else changes: the robot's base and start configuration, the library, the predicates, the policy and
the executive are untouched.

The move is made in the evaluation script. `drawer_env.py` is not changed. A check before any run
confirms that the handle's grasp point moved by exactly (dx, dy) and the opening did not change.

Rotations are not tested. `pull_open` pulls along the world's −x axis, and the policy's observation
uses world axes, so a rotation would break the library itself. That is a limit of this
representation, to be stated, not a reuse result.

## 4. Seeds

Never used for the Drawer before. The seed audit's rule: no recorded Drawer seed is congruent to
any of these modulo 10,000.

| Use | Seeds |
|---|---|
| Calibration (scripted only) | 8000–8004 |
| Extraction of the learned operators, at (0, 0) | 8100–8109 (re-rolls at +10,000) |
| Test | 8200–8219 |

## 5. Procedure

**Step 1, calibration: where does the library itself work?** The grid has dx in {−0.15, −0.10,
−0.05, 0, +0.05, +0.10, +0.15} m and dy in {−0.20, −0.10, 0, +0.10, +0.20} m, 35 offsets. At each
offset, seeds 8000–8004, only scripted parts run:
- the forward push_close;
- the plan, with Stage 0's scripted grasp added to the library (Stage 4's "scripted_grasp"
  condition);
- its execution.

**The workspace** is the set of offsets where all 5 restore the complete goal. Only these offsets are
tested. No learned policy runs in calibration.

**Step 2, the learned operators.** For each policy, at (0, 0), on seeds 8100–8109: the operator is
extracted from the policy's own executions. The procedure is Stow Stage 4's:
- the forward and approach_handle run first;
- the handoff is checked against the hole's conditions;
- the policy runs until handle_grasped robustly holds, at most 40 steps;
- the frozen extractor reads the start and end scenes;
- `hole_planner.learned_action` turns the result into a library action.

Each precondition literal is labelled:
- **required**, if it is among the hole's handoff conditions;
- **incidental** otherwise: true at every execution's start, but not something the plan relies on.
  An example is drawer_closed, which Stage 0 showed is not physically needed.

**Step 3, the test.** For every workspace offset and every test seed, all from the same scene:

| Condition | What runs |
|---|---|
| (a) learned, SAC seed k | forward; plan with the library plus this policy's learned operator and **no holes**; execute the plan with the Drawer executive |
| (b) open-loop replay, SAC seed k | forward, approach_handle, then the actions policy k took at (0, 0) on the same seed, applied without feedback. It stops when handle_grasped robustly holds or the actions run out |
| (c) scripted reference | as in calibration |

- **If the executive refuses the learned step** because its precondition is not met, the same scene
  is run again with the policy run anyway. This only records whether the effect would have been
  achieved, and is never counted as a restoration.
- **At the handoff** (the moment the grasp starts), each run records:
  - the measured state;
  - the policy's 7-D observation;
  - the arm's joint angles;
  - the hand's tilt.

## 6. Measures

1. **Geometric**, per offset:
   - the forward's effects are measured;
   - scripted complete restoration;
   - the measured state at the handoff is the same as at (0, 0);
   - the largest difference in the handoff observation from the same seed at (0, 0), in mm and N;
   - the largest joint-angle difference at the handoff, in degrees.

   For scale: training starts the policy within ±1 cm of the standoff.
2. **Closed-loop**, per offset and policy:
   - the grasp achieved within 40 steps;
   - steps to the grasp;
   - against open-loop replay and the scripted reference.

   **What feedback contributes** = closed-loop successes minus replay successes, on the same scenes.
3. **Symbolic**, per offset and policy:
   - a plan is found with the learned operator and no hole;
   - the 2 × 2 audit: the extracted precondition robust at the handoff × the effect achieved;
   - complete restoration, judged robustly;
   - model-versus-world divergence.

The results are reported as counts, without a pass mark.

## 7. Outputs

These go in `artifacts/p3_reuse_20261210/`, never overwritten:
- `checks.json`
- `calibration.json`
- `learned_operators.json`
- `s1_test_<condition>.json`, one per process
- `s1_summary.json`
- `REPORT.md`

The script is `s1.py`. The file names in this list were fixed after the calibration and extraction
had run, and before the test ran; the procedure did not change.

## 8. S2 (a drawer with an object, a different plan)

S2 comes after S1. The first step is symbolic feasibility only: does the frozen planner, given the
Drawer learned operator extracted in step 2, place it in the new task's inverse plan, and does its
precondition hold there? The extensions S2 would need are listed before any is built.
