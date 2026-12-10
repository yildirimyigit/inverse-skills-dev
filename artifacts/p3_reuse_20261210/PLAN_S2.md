# P3, part 2: the ajar-drawer experiment and S2 (plan, 2026-12-10)

Written before any of these runs. Approved scope (2026-12-10):
- the ajar-drawer experiment, in simulation;
- S2, starting with its physical feasibility checks; if they pass, the build and evaluation, with all
  four existing policies and their extracted operators, without retraining and without changing
  their preconditions.

The Method, the Drawer code, the policies and the operators extracted in S1
(`learned_operators.json`) are unchanged.

## A. The ajar drawer: conservative refusal, or physical infeasibility?

**Question.** The learned operator's precondition includes drawer_closed, which S1 labelled
incidental. When the drawer is ajar, the planner refuses the operator. Is that refusal conservative
(the policy would have succeeded) or justified (it would not have)?

**Scenes.**
- SlidingDrawer-v1, unchanged.
- The drawer starts ajar at 20, 30, 40, 50 or 60 mm, set by the environment's `opening` option. At
  every one of these, drawer_closed is robustly false (it needs 12.8 mm or more) and drawer_open is
  robustly false (it needs 66 mm or less).
- Seeds 8400–8419 at each opening.
- The hand first goes home (`go_home`), where every forward ends.

**Per scene and policy (SAC seeds 0–3):**
1. **Symbolic.** Plan from the measured state with the library plus that policy's extracted operator:
   - with no holes: a refusal is expected;
   - with holes allowed: whatever the planner proposes.
2. **The policy, run anyway:**
   - approach_handle;
   - the policy until handle_grasped robustly holds, at most 40 steps;
   - pull_open, if the grasp holds;
   - recorded: the grasp, the final opening, and the complete goal (robust).
3. **Scripted reference:** approach_handle, Stage 0's scripted grasp, pull_open, the complete goal.

**Classification of each refusal:**

| The policy, run anyway | Scripted reference | The refusal was |
|---|---|---|
| restores the goal | — | **conservative**: symbolic, the policy could do it |
| fails | restores the goal | **justified for this policy**: policy infeasibility |
| fails | fails | **justified for any controller here**: physical infeasibility |

Output: `ajar.json`, never overwritten. Script: `ajar.py`.

## B. S2: the learned grasp in a different plan

### B.1 The new scene and vocabulary (new files only)

- `envs/drawer_cube_env.py`: SlidingDrawerCube-v1, a subclass of SlidingDrawer-v1, adds:
  - a 4 cm cube;
  - its source on the table, beside the cabinet (centre (−0.12, −0.20) m, ±1 cm per episode).
- `envs/drawer_cube_predicates.py`: the Drawer registry unchanged, plus:
  - in_region(cube,src): the cube within 2 cm of its source and resting on the table;
  - in_drawer(cube): the cube inside the drawer box, measured in the drawer's own frame.

    **Change before the gate (2026-12-10).** A smoke test on one scratch scene (seed 9990, nothing
    recorded) showed the cube sliding up to the front panel while the drawer is pushed. The first
    definition, which kept the cube's half-size clear of every wall, then scores 0.5. The definition
    became "the cube's centre is inside the box's interior", so a cube resting against a wall is
    robustly in.
- `envs/drawer_cube_primitives.py`: pick the cube (top-down, wherever it is), place it at its source,
  place it in the drawer (forward only). The forward demonstration is: pick from the source, place in
  the drawer 5 cm behind its front, then the Drawer's own push_close.
- `envs/drawer_cube_domain.py`: the Drawer library plus pick_from_src, pick_from_drawer,
  place_at_src and place_in_drawer. A pick needs a free hand, and taking the cube from the drawer
  needs the drawer open. holding(cube) is unscored bookkeeping.
- `envs/drawer_cube_executive.py`: the Drawer executive's contract bound to this registry. A learned
  step is run by the Drawer executive's own `run_learned`, so a policy observes exactly what it did
  in training.

### B.2 Physical feasibility checks (the gate), seeds 8500–8509, scripted only

| Check | Pass |
|---|---|
| Forward: the cube placed in the drawer, and push_close shuts it with the cube inside: drawer_closed and in_drawer(cube) robust, ¬in_region(cube,src) robust | 10/10 |
| Inverse with the scripted grasp: approach, grasp, pull_open; then pick the cube from inside the open drawer, and place it at its source; the complete goal robust | 10/10 |

**If either check fails,** I stop and report. Redesigning is environment development, which needs
your go.

### B.3 Stage 1 and Stage 2

- **Stage 1** (seeds 8510–8519): the frozen extractor on 10 forward demonstrations gives the goal.
  Expected: drawer_open, ¬drawer_closed, in_region(cube,src), ¬in_drawer(cube),
  ¬at_handle_standoff, ¬handle_grasped.
- **Stage 2:** with each policy's extracted operator, unchanged, and no holes: the plan. Expected:
  approach_handle → LEARNED[handle_grasped] → pull_open → pick_from_drawer → place_at_src.
  Also reported:
  - the library alone with holes allowed (expected HOLE[handle_grasped], with the new fence
    in_drawer(cube));
  - the library alone with no holes (no plan).

### B.4 Stage 4: evaluation, seeds 8600–8649

**Conditions:**
- learned, SAC seed k (k = 0–3): forward, plan with that policy's operator and no holes, execute;
- scripted reference: the scripted grasp in the library;
- library only.

**Measures:**
- **complete restoration**, every goal literal robust;
- **preservation of the cube conditions during execution:** in_drawer(cube) is measured at every
  control step, from the end of the forward until pick_from_drawer starts. It must stay robustly true:
  the cube rides in the drawer through the approach, the grasp and the pull. Reported:
  - the number of episodes in which it ever dropped below 0.8;
  - its lowest score;
  - in_region(cube,src) robust at the end;
- the learned step: its precondition at the handoff (the 2 × 2 audit, as in S1), its effect, and its
  steps;
- **the frame assumption:** the learned operator never mentions the cube, so the planner assumes the
  cube is unchanged across the learned step. The executive's model monitor compares that prediction
  with the measured state after every step.

An inverse exists only after the forward; scenes whose forward fails are reported and excluded, as in
S1.

Outputs (never overwritten):
- `s2_gate.json`
- `s2_stage1_operator.json`
- `s2_stage2_plan.json`
- `s2_stage4.json`
- `REPORT_S2.md`

Script: `s2.py`.
