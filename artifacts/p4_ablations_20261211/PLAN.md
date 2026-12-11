# P4 ablations: protocol (2026-12-11, written before any run)

**Status:** both ablations approved by you on 2026-12-11.
- The results are reported whatever they show.
- **The Method stays frozen.** Planner, extractor, reward function, executive and predicates are
  unchanged. Each ablation changes one input only: the goal in A, the reward's fence terms in B.

## A. Signed restoration conditions

**Question.** What do the negative literals of the restoration goal change?
1. The plans, the holes and the learning problems the planner derives.
2. Which executions a success criterion accepts.

**Goals:**
- G = (G+, G−) is each task's frozen restoration goal, from its Stage 1 operator.
- The positive-only goal is (G+, ∅).
- Every operator, from the library or learned, keeps its signed preconditions and effects. Only the
  goal changes.

### A1. Symbolic: no simulation

**Tasks:** StowCube, SlidingDrawer, SocketPeg, and S2 (the cube in the drawer).

**For each task and each of the two goals:**
- the plan with holes allowed, from the frozen exact planner;
- every subset-minimal hole set, with its planning cost and whether the upstream preference admits
  it;
- the chosen hole's derived learning problem: the target, the fences and the handoff conditions;
- the plan with the learned operator and no holes, where one exists:
  - Stow: Round 2's;
  - Drawer and S2: the four S1 operators;
  - SocketPeg: none is trained yet, so the scripted securing action stands in;
- the library alone.

**Symbolic prediction:** the goal literals that the positive-only plan's predicted final state leaves
unmet under G. This is what the transition model says, not what was measured.

### A2. Physical: the positive-only plans executed where they differ from the signed plans

**StowCube.** Round 2 Stage 4's "full" condition, with only the goal changed:
- the same policy: `round2_20261112/R1_training/stow/1794476593/sac_hole_best`;
- the same seeds, 5000–5049, and the same re-roll rule for the forward skill;
- each episode plans from its measured state with the positive-only goal, and the unchanged
  executive runs the plan;
- the final state is judged under G+ and under G, robustly and as Boolean;
- each episode is paired with the recorded signed run of the same seed. Steps the two plans share
  must give the same outcomes, as a check that the shared steps reproduce.
- **Caveat:** the policy was trained on the signed goal's learning problem. A positive-only pipeline
  would derive that problem from G+, and A1 shows whether it differs.

**SocketPeg.** Run after the protocol freeze, as one extra Stage 4 condition:
- with each trained policy and the scripted reference;
- on the test scenes 1000–1049.

Nothing is run for it now: its layout is still pending.

**SlidingDrawer and S2.** If A1 gives the same plan under both goals, there is nothing new to run:
the recorded executions are executions of both plans.

### A3. Success criteria: the recorded final states judged again

**What is re-judged:**
- every final evaluation of the frozen pipeline that `manuscript_20261210/RESULTS.md` cites;
- the A2 runs.

**For each episode:**
- Is G+ robustly met?
- Is G robustly met?
- **Concealed incomplete restoration** means G+ is met and G is not. For these, the negative literals
  responsible are listed.
- The Boolean verdict is recorded beside the robust one.

These are recorded numbers; nothing is rerun. Each record's own goal verdict must equal the
recomputed G verdict, and any mismatch is reported.

**Sources:**

| Task | Record | Conditions |
|---|---|---|
| StowCube | `round2_20261112/R2_stage4/stow_stage4.json` (5000–5049) | full, relearned, library only, without interference |
| StowCube | `round3_20261210/R2_eval/test_{chosen,refused}.json` | 4 + 4 SAC seeds |
| SlidingDrawer | `round2_20261112/R2_stage4/drawer_stage4.json` (2000–2019) | 4 learned, scripted, library only |
| SlidingDrawer | `round2_20261112/R3_final/final_targeted_vs_direct.json` (7000–7049) | targeted 4, direct 4 |
| SlidingDrawer, S1 | `p3_reuse_20261210/s1_test_*.json` (the 439 scenes with a forward) | 4 learned, scripted |
| SlidingDrawer, ajar | `p3_reuse_20261210/ajar.json` (the policies run anyway) | 4 learned, scripted |
| S2 | `p3_reuse_20261210/s2_stage4_*.json` (8600–8649) | 4 learned, scripted |

The ajar records keep each run's unmet goal literals but not their scores, so they are judged
robustly only.

**Supplementary, labelled as older protocols:**
- `signed_literals_20261111/E4_stage4/final_targeted_vs_direct.json`: the direct baseline under the
  Nov 11 stop-and-settle evaluation, which Round 2 replaced. Re-judged in the same way.
- `signed_literals_20261111/E5_comparison`: the PlanRob pipeline, which used positive-only goals
  throughout. Cited, not recomputed.

**Reporting.** The symbolic predictions (A1) and the measured outcomes (A2, A3) go in separate
tables. For each literal the positive-only plan is predicted to leave unmet, the report gives the
measured share of episodes in which it is unmet.

## B. The preservation-aware reward: run with the main SocketPeg training, after the freeze

**Question.** Do the fence terms in the reward change what the securing skill does to the conditions
it must preserve?

**Conditions:**
- **"with fences":** the 4 main SocketPeg runs (BIMANUAL_DRAFT §3.7). Reward:
  R = V̂_target + Σ min(0, V̂_fence).
- **"target only":** 4 more runs, SAC seeds 0–3. Reward: R = V̂_target, with no fence terms.

**Identical in both:**
- the hole spec (target, fences, handoff conditions, prefix);
- the observation, the action space and the 40-step episode;
- the training, validation and test scenes;
- the SAC settings and the 30,000 interactions;
- validation every 2,500 interactions;
- the selection rule;
- the executive's contract verification and termination: it stops when the target robustly holds,
  after at most 40 steps and at most 3 attempts.

**One consequence to state.** The selection rule is the validation contract at the stopping point,
so it includes the fences. The "target only" condition therefore removes the fences from the
reward, not from checkpoint selection. For both conditions, every checkpoint's validation fence
breaches are recorded, so the effect can also be read without the selection.

**Measures on the test scenes 1000–1049, per seed:**
- **target achievement:** the target robustly holds at the stop;
- **fence violations at termination:** each fence robustly broken at the stop;
- **fence violations during execution:** each fence robustly broken at any control step of the
  skill, counted in episodes and in steps. Also the socket's largest shift from home, and whether the
  peg left the socket;
- **complete restoration:** Stage 4 "full", the complete goal judged robustly (Boolean beside);
- **learning:** the first validation checkpoint at ≥ 90% contract.

**Implementation, at the freeze:**
- an option of the SocketPeg hole environment that calls the unchanged `hole_reward` with no fences;
- the fences are still evaluated and logged at every step;
- a test that the option changes the reward and nothing else.

**Cost:** 8 runs, at most 4 at once (the laptop's memory), so about 2 h instead of 1 h.
