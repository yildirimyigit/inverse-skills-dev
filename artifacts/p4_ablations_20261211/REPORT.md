# P4 ablation A: signed restoration conditions (2026-12-11)

**Protocol:** `PLAN.md` §A, written before the runs. **Code:** `signed_goal.py`.
**Records:** `symbolic.json` (A1), `stow_positive_only.json` (A2), `rejudge.json` (A3). The logs stay
local.

**Changed:** only the goal given to the planner and the criterion used to judge. The Method,
policies, operators and seeds are unchanged.

## Summary

1. **Plans (symbolic).** The negative goal literals change the plan in 2 of the 4 tasks. In both, they
   add a last step that moves the robot's hand away from the object it acted on last:
   - StowCube: retreat_to_safe;
   - SocketPeg: retreat(right).

   In SlidingDrawer and S2 the plans are identical, because the library's own effects already make
   the negative literals true.
2. **Outcomes (physical).** StowCube's positive-only plan met its own goal in 48 of 50 scenes and the
   complete goal in **0 of 50**:
   - in all 48, the hand stayed at cube A, as the planner predicted;
   - judged positive-only, those 48 look like complete restorations.
3. **Success criteria (recorded runs).** In the frozen pipeline's executions of the signed plans
   (4,065 episodes), judging positive-only would have hidden nothing.
   - **Where it would hide failures:** where the plan or the evaluation did not provide for the
     negative literals:
     - the positive-only plan above;
     - the superseded Nov 11 evaluation of the direct baseline, where 22, 49, 15 and 10 of 49
       episodes per seed ended with the handle still grasped or the hand still at the standoff.
4. **Capability selection.** The signed goal also changes which hole is cheapest.
   - In SlidingDrawer and S2 under the positive-only goal, a single hole, HOLE[drawer_open], costs
     less than the chosen HOLE[handle_grasped]. Only the upstream preference refuses it.
   - Under the signed goal, drawer_open needs a second hole, so cost alone also picks handle_grasped.

**Plainly:** every non-redundant negative literal here concerns where the robot's hand ends up:
- tcp_near(A) and tcp_near(peg,right) in the plans;
- handle_grasped and at_handle_standoff in the Nov 11 direct runs.

The negative literals about objects (for example ¬in_region(A,pocket)) are implied by positive ones
(A is at its source), so dropping them changed nothing.

**A correction to `manuscript_20261210/RESULTS.md` §6.** I expected SocketPeg's positive-only plan to
skip release(socket,left), leaving the left hand clamped on the socket. That was wrong.
- gripper_open(left) is a positive goal literal, so the release stays.
- What the positive-only plan drops is retreat(right): the right hand stays beside the peg at its
  rack.

## A1. Symbolic: what the planner derives (`symbolic.json`)

| Task | Signed plan | Positive-only plan | Predicted unmet under G after the positive-only plan | The chosen hole's learning problem |
|---|---|---|---|---|
| StowCube | … → place(A,src_a) → **retreat_to_safe** | … → place(A,src_a) | ¬tcp_near(A) | the same target; loses the fence ¬in_region(B,mouth) (implied by the fence that stays, in_region(B,src_b)) |
| SlidingDrawer | approach_handle → HOLE[handle_grasped] → pull_open | the same | nothing | the same |
| SocketPeg | … → place(peg,src,right) → **retreat(right)** → release(socket,left) | … → place(peg,src,right) → release(socket,left) | ¬tcp_near(peg,right) | the same |
| S2 | approach_handle → HOLE[handle_grasped] → pull_open → pick_from_drawer → place_at_src | the same | nothing | the same |

With the learned operator instead of the hole, no holes allowed, the plans differ in exactly the same
way:
- Stow, Round 2's operator;
- Drawer and S2, the four S1 operators;
- SocketPeg, the scripted securing action as a stand-in, since nothing is trained yet.

**Hole sets** (planning cost; "admissible" means the upstream preference admits it):

| Task | Signed goal | Positive-only goal |
|---|---|---|
| StowCube | clear_of_walls(A) (1,0,7) admissible; in_region(A,src_a) (1,0,7) refused: **the cost tie** | the same two, both (1,0,6): the tie remains |
| SlidingDrawer | handle_grasped (1,0,3) admissible; {drawer_open, ¬at_handle_standoff} (2,0,3) refused | **drawer_open (1,0,2) refused**; handle_grasped (1,0,3) admissible |
| SocketPeg | in_region(peg,src) (1,0,1) and ¬in_socket(peg) (1,0,4) refused; secured (1,0,6) admissible | (1,0,1) and (1,0,3) refused; secured (1,0,5) admissible |
| S2 | handle_grasped (1,0,5) admissible; {drawer_open, ¬at_handle_standoff} (2,0,5) refused | **drawer_open (1,0,4) refused**; handle_grasped (1,0,5) admissible |

- **In SlidingDrawer and S2, the preference matters only under the positive-only goal.** Under the
  signed goal, drawer_open alone leaves the hand at the standoff, so it needs a second hole.
- **In SocketPeg's refused hole sets, the positive-only goal removes every negative fence.** The
  chosen hole is unaffected. For example, {in_region(peg,src)} loses ¬secured(socket,left),
  ¬tcp_near(peg,right) and ¬tcp_near(socket,left).

## A2. Physical: the positive-only plan executed (`stow_positive_only.json`)

**Setup:** StowCube, Round 2 Stage 4's "full" condition:
- the same policy, the same seeds 5000–5049 and the same forward re-rolls;
- each episode planned from its measured state with the positive-only goal;
- paired with Round 2's recorded signed run of the same seed.

| | Signed plan (Round 2, recorded) | Positive-only plan (new) |
|---|---|---|
| Plan, in every episode | … → place(A,src_a) → retreat_to_safe | … → place(A,src_a) |
| G+ met, robust (Boolean) | 48 (48) | 48 (48) |
| **Complete goal G met, robust (Boolean)** | **48 (48)** | **0 (0)** |
| What is unmet when G+ holds | nothing | ¬tcp_near(A), in 48 of 48: the hand is still at A (score 0.98–0.99) |
| Failures | scenes 5006 and 5037: the scripted pick(B), after an invalid handoff | the same two scenes, the same step |

- **The shared steps reproduce exactly.** In all 50 episodes, every step the two plans share has the
  same outcome, attempts and measurement.
- **The two failures** are the invalid handoffs already reported in Round 2. They are not caused by
  the goal.
- **SocketPeg:** its positive-only plan runs after the protocol freeze, as one extra Stage 4
  condition (PLAN.md §A2).

**Symbolic prediction against measured outcome:**

| Task | Predicted by the planner (A1) | Measured |
|---|---|---|
| StowCube | the positive-only plan leaves tcp_near(A) true; the rest of G holds | in all 48 scenes where G+ held: tcp_near(A) robustly true, and no other literal of G unmet |
| SocketPeg | the positive-only plan leaves tcp_near(peg,right) true | not yet measured (after the freeze) |
| SlidingDrawer, S2 | the same plan, nothing left unmet | the recorded runs: 0 concealed (A3) |

## A3. Success criteria: the recorded final states judged again (`rejudge.json`)

**What "concealed" means here:** G+ is robustly met but the complete goal G is not.
**Check:** each record's own verdict equals the recomputed verdict on G in every episode.

| Task | Record | Condition | Episodes | G met | G+ met | Concealed |
|---|---|---|---|---|---|---|
| StowCube | Round 2 Stage 4 | full / relearned | 50 / 50 | 48 / 48 | 48 / 48 | 0 / 0 |
| | | library only / without interference | 50 / 50 | 0 / 1 | 0 / 1 | 0 / 0 |
| | Round 3 test | chosen, 4 seeds | 4 × 50 | 48 each | 48 each | 0 |
| | | refused, 4 seeds | 4 × 50 | 48, 48, 31, 37 | the same | 0 |
| SlidingDrawer | Round 2 Stage 4 | 4 learned, scripted / library only | 5 × 20 / 20 | 20 each / 0 | the same | 0 |
| | Round 2 final | targeted / direct, 4 seeds each | 8 × 50 | 50 each | 50 each | 0 |
| | S1 (439 scenes with a forward) | 4 learned, scripted | 5 × 439 | 388, 439, 439, 439, 439 | the same | 0 |
| | ajar drawer, run anyway (robust only) | 4 learned, scripted | 5 × 100 | 100 each | 100 each | 0 |
| S2 | Stage 4 | 4 learned, scripted | 5 × 50 | 50 each | 50 each | 0 |
| **StowCube** | **A2, the positive-only plan** | full | 50 | **0** | **48** | **48** (¬tcp_near(A)) |
| *SlidingDrawer, supplementary* | *Nov 11 stop-and-settle evaluation, superseded by Round 2* | *targeted, 4 seeds* | *4 × 49* | *49 each* | *49 each* | *0* |
| | | *direct, 4 seeds* | *4 × 49* | *20, 0, 34, 39* | *42, 49, 49, 49* | ***22, 49, 15, 10*** |

**Notes on the supplementary rows:**
- **What was left undone, by seed:**
  - seeds 0 and 1: ¬handle_grasped, the fingers still closed on the handle;
  - seeds 2 and 3: ¬at_handle_standoff, plus one ¬handle_grasped on seed 2.
- **Judged as Boolean** the concealed counts are 22, 49, 1 and 0. Seeds 2 and 3 left at_handle_standoff
  in the uncertain band (0.20–0.47), which the Boolean verdict counts as false.
- **Why there are 49:** scene 3021 has no final state; its forward push failed, so no inverse was run.
- **Why they are supplementary:** Round 2 replaced that evaluation (`signed_literals_20261111/REPORT.md`
  explains why). Under Round 2's evaluation the same direct policies conceal nothing.

**An older pipeline, cited only** (`signed_literals_20261111/REPORT.md`, "Previous against
updated"). The PlanRob pipeline used positive-only goals throughout:
- its Stow plan ended at place(A) and met the positive goal 10/10, but **0/10** re-judged on the
  signed goal, for the same reason as A2;
- its direct Drawer baseline, **trained** on the positive-only goal, met it 4 × 49/50 but the signed
  goal 4 × **0/50**: it never let go of the handle.

That pipeline also differs in the extractor and the planner, so it is supporting evidence only.

## What this supports, and what it does not

**Supported:**
- **Signed goals make the planner finish the restoration**, in the 2 tasks where the library does
  not do it by accident:
  - it adds the final retreat of the hand;
  - positive-only goals leave the hand on the object it last moved (Stow 48/48, measured; SocketPeg
    predicted).
- **Positive-only success criteria can conceal incomplete restoration:**
  - all 48 of A2's positive-only successes;
  - the Nov 11 direct runs: 96 concealed of 196, robust.
- **With signed plans, the stricter criterion changed no reported number:** 4,065 recorded
  episodes, 0 concealed. The results in RESULTS.md therefore do not depend on whether the negative
  literals are judged.
- **Signed goals interact with capability selection.** In Drawer and S2 they make the hole the
  preference chooses also the cheapest.

**Not supported, to say plainly:**
- **Only the robot's own state was left wrong.** In these tasks no object was left wrong by dropping
  the negative literals: the object negatives are implied by positive literals.
- **Training on positive-only goals was not ablated in the frozen pipeline.** The Stow policy was
  trained on the signed problem. The positive-only problem differs by one fence, which is redundant
  here. The training-level evidence is the older pipeline's direct baseline only.
- **SocketPeg's measured outcome is pending** the protocol freeze.
