# P3, part 2: the ajar drawer and S2 (2026-12-10)

**Protocol:** `PLAN_S2.md`, written before these runs. It carries one dated change, made before the
gate (the in_drawer definition, §B.1).

**Code:**
- `ajar.py` and `s2.py`;
- `src/inverse_skills/envs/drawer_cube_{env,predicates,primitives,domain,executive}.py` (new files);
- `tests/test_drawer_cube_domain.py` (5 tests).

**Records:**
- `ajar.json`, `s2_gate.json`, `s2_stage1_operator.json`, `s2_stage2_plan.json`, `s2_stage4.json`;
- the per-condition files `s2_stage4_*.json`.

Nothing was retrained. The four policies and their S1 operators, preconditions included, are used
exactly as extracted. No Drawer file changed.

## A. The ajar drawer: the refusals are conservative

**Setup:** 5 openings (20–60 mm) × 20 scenes (8400–8419). At every one, the drawer is robustly
neither open nor closed, and the hand starts at home.

| | SAC 0 | SAC 1 | SAC 2 | SAC 3 |
|---|---|---|---|---|
| Planner, no holes allowed | refuses 100/100 | 100/100 | 100/100 | 100/100 |
| The precondition literal that blocks it | drawer_closed (incidental), in every scene | same | same | same |
| Planner, holes allowed | approach_handle → **HOLE[drawer_closed]** → LEARNED → pull_open, in every scene | same | same | same |
| **The policy run anyway:** grasp, then pull_open, complete goal | **100/100** | 100/100 | 100/100 | 100/100 |
| Final opening | 146–147 mm | 147–148 mm | 147–148 mm | 147–148 mm |

- **The scripted reference** restores 100/100.
- **Classification (PLAN_S2 §A):** all 400 refusals are **conservative**. In every case the policy
  would have succeeded. None is a policy infeasibility, and none is a physical infeasibility.
- **Why it happens.** The operator's precondition was extracted from executions that always began
  with the drawer shut, so it includes drawer_closed. Nothing in those executions shows the grasp
  needs it, and physically it does not. The refusal is purely symbolic.
- **What the planner does instead:** it asks to learn a new skill, "close the drawer", only to satisfy
  that literal.
- **The 2 × 2 audit.** This fills the row S1 left empty: precondition failed, effect would have been
  achieved, 400/400.
- **Contrast with S1.** In SAC 0's 51 failures the opposite error occurred: the precondition held and
  the effect failed. The extracted operator errs in both directions, and only the second kind is
  unsafe.

## B. S2: the learned grasp in a different task and plan

**The gate** (`s2_gate.json`, scripted only, 8500–8509): **PASS**.
- Forward 10/10: the cube put in the drawer, and the drawer pushed shut with it inside.
- Scripted inverse 10/10: open the drawer, take the cube out of the open drawer, put it back. The
  complete goal holds.
- Both physical risks from the plan cleared: picking from inside the drawer, and closing the drawer
  with the cube inside.

**Stage 1** (`s2_stage1_operator.json`, 10 demonstrations, 8510–8519). The frozen extractor gives
exactly the expected goal, and all of Stage 1's checks pass:

| Goal | Literals |
|---|---|
| Must be true | drawer_open, in_region(cube,src) |
| Must be false | drawer_closed, in_drawer(cube), at_handle_standoff, handle_grasped |

**Stage 2** (`s2_stage2_plan.json`):
- **With each policy's operator and no holes**, for all four: approach_handle → **LEARNED[handle_grasped]**
  → pull_open → pick_from_drawer → place_at_src.
- **The library with holes allowed:** HOLE[handle_grasped] at the same place, with the new fence
  in_drawer(cube).
- **The library alone:** no plan.

**Stage 4** (`s2_stage4.json`, 50 scenes, 8600–8649; every forward succeeded):

| | SAC 0 | SAC 1 | SAC 2 | SAC 3 | Scripted grasp | Library only |
|---|---|---|---|---|---|---|
| Planned with the learned operator | 50 | 50 | 50 | 50 | (scripted) 50 | no plan, 0/50 |
| Precondition robust at the handoff | 50 | 50 | 50 | 50 | 50 | — |
| Grasp, first attempt (steps) | 50 (5–6) | 50 (8) | 50 (8) | 50 (7) | 50 (19) | — |
| **Complete restoration, robust** (Boolean) | **50** (50) | **50** (50) | **50** (50) | **50** (50) | 50 (50) | 0 |
| The cube left the drawer before the pick (any control step below 0.8) | 0 | 0 | 0 | 0 | 0 | — |
| Lowest in_drawer score before the pick | 0.982 | 0.982 | 0.982 | 0.982 | 0.982 | — |
| Model-versus-world differences | 0 | 0 | 0 | 0 | 0 | — |

- **Preservation was measured at every control step,** 41–55 steps per episode, from the forward's
  end until the pick began: the approach, the grasp and the pull.
- **in_region(cube,src) at the end:** every episode scores at least 0.95.
- **The frame assumption held:** the learned operator says nothing about the cube; the executive
  compared the model's prediction with the measured state after every step and found no difference.
- **A footnote on SAC 0.** It failed in S1 only at the translated +y edge. Here, at the training
  position, it succeeds 50/50.

## What A and B support, and the three levels kept apart

- **Symbolic operator reuse:**
  - The operators, extracted in one task with no cube in the scene, are planned unchanged into a
    different task's five-step inverse, where their preconditions hold. They restore it 4 × 50/50.
  - Their incidental preconditions make them refuse a situation (an ajar drawer) in which the
    policies would succeed every time. That is conservative, not unsafe.
- **Closed-loop policy generalization:** not at issue in A or B. The handoff is the one the policies
  were trained on: closed drawer, hand at the standoff. In A the drawer starts ajar, which moves the
  handle, yet all four grasp 100/100. S1 is where policy generalization is tested, and where SAC 0
  fails.
- **Geometric generalization:** the predicates are object-relative, so the cube's position in the
  drawer, the drawer's opening and the source's placement are all measured relative to their
  objects.

**Limit.** The learned step is a sub-step of a longer plan, not part of a reordered one. Drawer allows
nothing else without new skills.
