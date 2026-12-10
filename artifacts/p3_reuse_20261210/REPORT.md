# P3, skill reuse: S1 results and S2's symbolic feasibility (2026-12-10)

**Protocol:** `PLAN.md`, written before any S1 run. Code: `s1.py` and `s2_symbolic.py`.
**Records:**
- `checks.json`, `calibration.json`, `learned_operators.json`, `s1_summary.json`, `s2_symbolic.json`;
- the per-episode files `s1_test_*.json`, which stay local; their checksums are in `manifest.json`.

Nothing was retrained. The Drawer code, the planner, the extractor and the policies are unchanged.

## Checks

| Check | Result |
|---|---|
| Moving the cabinet moves the handle's grasp point by exactly the offset; the opening does not change | exact, at 3 offsets |
| At (0, 0), this script's episodes against Round 2's Drawer Stage 4 (4 policies × seeds 2000–2019) | 80 of 80 rows reproduced (outcome, steps, attempts, final opening, plan) |

## S1: the Drawer grasp policies at translated cabinet positions

**Workspace** (calibration, scripted only, seeds 8000–8004). The scripted pipeline restored 5 of 5
at 23 of the 35 offsets: dx from −0.15 to +0.05 m and dy from −0.20 to +0.20 m, minus two corners.
Every failure in the grid was the forward push, which could not close the drawer at the edge of the
arm's reach. Wherever the forward worked, the scripted inverse worked.

**Test:** 23 offsets × 20 seeds (8200–8219). An inverse exists only after the forward has happened,
which it did in **439 of the 460** scenes; the rest are at the far edge. Every count below is out of
those 439.

### The learned operator (step 2)

All four policies give the same operator, extracted at (0, 0) from 10 executions each:

| Preconditions | Effects |
|---|---|
| at_handle_standoff, ¬handle_grasped (both **required**: the hole's handoff conditions); drawer_closed, ¬drawer_open (both **incidental**: true in every execution, but not relied on by the plan, and not needed physically, as Stage 0 showed) | handle_grasped, ¬at_handle_standoff |

### Results, by level (PLAN §6)

| | SAC 0 | SAC 1 | SAC 2 | SAC 3 | Scripted reference |
|---|---|---|---|---|---|
| **Symbolic:** plan with the learned operator and no hole | 439 | 439 | 439 | 439 | (its own plan) 439 |
| **Symbolic:** precondition robustly met at the handoff | 439 | 439 | 439 | 439 | — |
| **Closed loop:** grasp achieved (first attempt) | **388** | 439 | 439 | 439 | 439 |
| **Closed loop:** open-loop replay of the same policy's actions at (0, 0) | 350 | 438 | 343 | 439 | — |
| **Complete restoration**, judged robustly | **388** | 439 | 439 | 439 | 439 |

**1. Geometric generalization, of the representation. Holds everywhere.**
- At the handoff, the measured symbolic state equals the one at (0, 0) in every scene.
- The policy's starting observation differs from the same scene at (0, 0) by at most 3.0 mm in the
  hand's offset and 0 N in pinch force. Training already starts within ±1 cm.
- The arm itself is in a different configuration: up to 35° in some joint.
- The library and the scripted grasp work wherever the forward did.

So translation is invisible to the planner and to the policy's first observation.

**2. Closed-loop policy generalization: three of four policies, completely.**
- **SAC 1, 2 and 3** grasp in every scene, in 7–9 steps as at (0, 0).
- **SAC 0** fails in 51 scenes, all at the +y edge:
  - dy = +0.20: 0/20, 2/20 and 7/19 at dx = −0.15, −0.10 and −0.05;
  - one scene at (−0.15, +0.10).

  Its first observation matches training, so this is not geometric. During the grasp the hand tips
  over by 36–57° and drags the drawer 5–31 mm. The hand's tilt is not in the policy's observation,
  and in these arm configurations its actions tip the hand.
- **Replay without feedback** separates what feedback contributes:
  - SAC 2: feedback rescues 96 scenes. Replay alone gets 343 against 439, failing mostly at
    dy = −0.20, at 0–7 of 20.
  - SAC 1 and SAC 3: replay is as good as closed loop, so their grasps are robust to translation
    even open loop.
  - SAC 0 at the +y edge: feedback is **worse** than replay (2 against 14 of 20 at (−0.10, +0.20)).
    The policy reacts to an arm that responds differently.

**3. Symbolic operator reuse: applicable everywhere. Its applicability is overestimated for one
policy at one edge.**

The 2 × 2 audit, per policy:

| | Effect achieved | Effect not achieved |
|---|---|---|
| **Precondition held** | 388 / 439 / 439 / 439 | **51** / 0 / 0 / 0 |
| **Precondition failed (a safe refusal)** | 0 | 0 |

- The 51 are SAC 0's failures above. The extracted precondition said "applicable", and the policy
  failed. The symbolic level cannot see this: the operator is extracted at (0, 0), where it never
  fails.
- **No refusal happened.** The incidental preconditions (drawer_closed, ¬drawer_open) always held,
  because the forward closes the drawer whenever it succeeds. S2's symbolic check below shows where
  they would bite.

### What S1 supports, and what it does not

- **Supported.** A learned skill is reused without retraining at positions up to 15 cm × 20 cm from
  where it was trained:
  - complete restoration in 1705 of 1756 policy runs (4 × 439);
  - 3 of 4 policies at 100%;
  - the planner treats it as an ordinary action, with no hole.
  The representation makes translation invisible. What remains is policy-level closed-loop behaviour,
  and it varies by seed.
- **Not supported.**
  - Rotations were not tested: pull_open pulls along world −x, so the library itself is not rotation
    invariant.
  - Reuse in a different plan is S2.
  - The extracted operator does not know where its policy fails: one policy's applicability was
    overestimated in 51 of 439 scenes.

## S2: the learned grasp in a different plan. Symbolic feasibility (`s2_symbolic.json`)

**The task, on paper.** A cube is put into the open drawer and the drawer pushed shut. The inverse
must open the drawer, take the cube out and put it back.
- New atoms: in_region(cube,src) and in_drawer(cube), and holding(cube) for bookkeeping.
- New actions: pick and place for the cube. Taking the cube from the drawer needs the drawer open and
  a free hand.
- The Drawer library and registry are unchanged.
- The learned operator is exactly the one S1 extracted, from executions with no cube.

| Check | Result |
|---|---|
| With the learned operator, no holes allowed | approach_handle → **LEARNED[handle_grasped]** → pull_open → pick(cube,drawer) → place(cube,src) |
| Its precondition where it is used | all 4 literals hold (2 required, 2 incidental) |
| The atoms the operator never saw (the cube's) | unmentioned, so assumed unchanged. The executive's model monitor will check that physically |
| Without it, holes allowed | the **same hole**, HOLE[handle_grasped], at the same place. Its derived spec now has a fence the policy was never trained with: in_drawer(cube) |
| The library alone | no plan |
| The original Drawer plan, for comparison | approach_handle → LEARNED → pull_open (3 steps; the goal is the drawer alone) |
| The forward leaves the drawer ajar (drawer_closed false) | **no plan** without holes. With holes allowed, the planner adds HOLE[drawer_closed] before the learned step: it asks to learn to close the drawer, only to satisfy an **incidental** precondition |

**Is it credible? Yes.**
- The planner reuses the operator unchanged, in a longer plan for a different goal, where its
  precondition holds.
- The handoff is the same as in training, so the policy itself should not be the issue.
- The ajar case is a clean example of how incidental preconditions limit symbolic reuse.

**What "different plan" means here:** the learned step is a sub-step of a longer plan. The plan is
not reordered. Drawer offers nothing else without new skills.

**Are the extensions minor? Not by my estimate, so I stopped before building it.** About 2 days,
none of it touching the Method, the policies or the existing Drawer files:
1. a new scene variant, a subclass of SlidingDrawer-v1 in a new file, with a cube and its source;
2. the two predicates, with in_drawer measured relative to the drawer;
3. pick and place for the cube on the table and in the drawer, and the forward demonstration (pick,
   place in the drawer, push_close);
4. Stage 0 checks, then Stages 1, 2 and 4 with the four existing policies and the scripted reference.

**Two physical risks, worth a half-day spike first:**
- Can the Panda hand pick a cube from inside a drawer opened 15 cm, below the drawer's walls?
- Does push_close still shut the drawer with the cube riding inside?

**Optional, about 1 hour, no new code beyond a flag:** the ajar case, physically. Start the drawer
4 cm open, plan, and let the executive refuse; then run the policy anyway. This would fill the
audit's empty "precondition failed" row. It would show a conservative refusal, where the policy
would in fact have succeeded.

**Update, later on 2026-12-10.** You approved S2 and the ajar experiment. Both are done. See
`REPORT_S2.md`:
- the gate passed;
- S2 restored the goal 4 × 50/50 with the operators unchanged;
- all 400 ajar refusals were conservative.

SAC 0's S1 failures are kept as recorded.
