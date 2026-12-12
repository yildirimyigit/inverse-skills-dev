# Experimental results for the RA-L manuscript: consolidated (2026-12-10, updated 2026-12-12)

**Everything is final.** The SocketPeg experiment, the P4 fence-term ablation and SocketPeg's
signed-literal run were completed on 2026-12-12 (`socketpeg_20261211/v2_curriculum/REPORT.md`).
- Real-robot experiments are postponed. The facing-arm layout is kept, and SocketPeg is simulation
  only.

Every number below is from a committed report, cited by file. Counts are judged robustly (true at
0.8 or more, false at 0.2 or less) unless marked Boolean.

## 1. Setup

| Task | Robot | The forward skill | The capability the library lacks (the hole) | Status |
|---|---|---|---|---|
| StowCube | 1 Panda | stows cube A into a pocket; B is in the way | drag A clear of the pocket's walls: clear_of_walls(A) | final |
| SlidingDrawer | 1 Panda | pushes an open drawer shut | grasp the handle: handle_grasped | final |
| SocketPeg (bimanual) | 2 Pandas | inserts a peg into a free spring-clip socket | hold the socket while the peg is pulled: secured(socket,left) | final (second attempt, with a training-only start curriculum) |
| SlidingDrawerCube | 1 Panda | puts a cube in the drawer, pushes it shut | none new: the Drawer's learned grasp is reused | final (reuse only) |

**Common to every task:**
- the frozen exact planner (fe374f0) and the min_max extractor;
- signed literals and object-relative predicates;
- SAC from stable-baselines3;
- the executive checks preconditions and effects robustly and stops a learned skill when its target
  first holds.

## 2. Claim: the planner finds the missing capability, and the executive composes the learned skill

| Task | Result | Source |
|---|---|---|
| StowCube, Stage 4 on 5000–5049 | full plan **48/50** [87, 99]%; replanned with the extracted operator **48/50**; library only 0/50; without the interference model 1/50. The 2 failures are a scripted pick(B) on the 2 scenes with an invalid handoff | `round2_20261112/REPORT.md` §2.2 |
| StowCube, 4 SAC seeds of the chosen hole | 48/50 in every seed (48/48 on the valid scenes) | `round3_20261210/REPORT.md` §1 |
| SlidingDrawer, Stage 4 on 2000–2019 | 4 policies × 20/20; library only 0/20; scripted grasp 20/20 | `round2_20261112/REPORT.md` §3.2 |
| SlidingDrawer, final on 7000–7049 | targeted 4 × 50/50 | `round2_20261112/REPORT.md` §3.3 |
| SocketPeg, Stages 0–2 | the planner places HOLE[secured]; the library alone has no plan; the scripted reference meets the hole's contract at step 16 of 40 and restores the goal. Rechecked after the reset fix: unchanged | `round3_20261210/BIMANUAL_DRAFT.md` §2; `socketpeg_20261211/PROTOCOL.md` §1a |
| SocketPeg, Stage 4 on 4000–4049 (4 SAC seeds) | full plan **50, 49, 50 and 0 of 50**: 3 of 4 seeds pass. Seed 0 never learned. Library only 0/50; scripted grasp 50/50. Seed 2's one failure is the library's place after a robust grip | `socketpeg_20261211/v2_curriculum/REPORT.md` §2 |

## 3. Claim: learning only the missing capability is more efficient than learning the whole inverse

SlidingDrawer, `round2_20261112/REPORT.md` §3.3:

| | Targeted (4 seeds) | Direct (4 seeds) |
|---|---|---|
| Final complete restoration, 7000–7049 | 4 × 50/50 | 4 × 50/50 |
| First ≥ 90% complete restoration on validation | 10k, 10k, 12.5k, 10k (median 10k) | 25k, 22.5k, 22.5k, 25k (median 23.75k): **about 2.4×** |
| Stayed ≥ 90% afterwards | 4/4 | 2/4 |

- **The claim** is efficiency and stability, not final success.
- **How the direct policies open the drawer:** often by pressing on the handle with one finger.

## 4. Claim: the upstream preference selects a better capability (capability selection)

**StowCube** (`round3_20261210/REPORT.md`). The same registry, reward, fences, prefix, suffix and
protocol; only the target literal differs:

| | Chosen: clear_of_walls(A) | Refused: in_region(A,src_a) |
|---|---|---|
| Test complete restoration, per seed | 48, 48, 48, 48 | 48, 48, 37, 31 |
| First ≥ 90% complete restoration (validation) | 4k in every seed | 32k, 24k, 60k, 32k: 6–15× more |
| Collapses to 0% after first reaching 90% | 0/4 | 3/4 |

- **Where the refused failures happen:** all downstream of the learned step, in the library's later
  steps. No fence broke at the hole's stop.
- **Must be stated: the cost tie.** The two hole sets tie on planning cost (1,0,7), and the planner's
  tie order also returns the chosen set. This shows the selected capability is better, **not** that
  the preference is needed to select it.

**SocketPeg.** Here the preference overrides the cost order: the chosen set costs (1,0,6), against
(1,0,1) and (1,0,4) for the refused ones. Feasibility of the refused holes, none trained
(`round3_20261210/BIMANUAL_REFUSED.md`):

| | Physically impossible? | Contract met at the executive's stop |
|---|---|---|
| Right arm alone | yes: the clip's 10 N against the socket's 3.9 N | 0/20 |
| {¬in_socket(peg)}, both arms | no | 10/10 by a release-first controller; 0/10 by the obvious one |
| {in_region(peg,src)}, both arms | no: the complete goal holds 10/10 at the end of the motion | 0/10, on gripper_open(right) alone |

- **Three causes, kept apart:**
  - a physical constraint (the clip against the socket's weight);
  - preservation fences (the refused plans have no later arm step);
  - termination when the target first holds.
- **No claim** that the refused holes are impossible or harder to learn.
- **The left-arm-only action space** of the chosen skill is our design decision, not the planner's.
- **The chosen hole, trained:** 3 of 4 SAC seeds pass (§2). The refused holes were not trained, so
  there is no trained comparison here as in Stow.

## 5. Claim: a learned skill becomes a reusable operator

Three levels are kept apart:
- **geometric:** the representation;
- **closed-loop:** the policy;
- **symbolic:** the extracted operator.

| Experiment | Result | Source |
|---|---|---|
| Stow, a sub-task ("stow A only"), Round 2 policy unchanged | 16/16 scenes with a valid handoff (supplementary) | `feasibility_20261209/REPORT.md` |
| **S1:** the 4 Drawer policies at cabinet translations up to 15 × 20 cm, 439 scenes with a forward | **Geometric:** the handoff state is identical and the observation differs by at most 3 mm; the scripted reference restores 439/439. **Closed-loop:** complete restoration 388 / 439 / 439 / 439; open-loop replay 350 / 438 / 343 / 439. **Symbolic:** the operator was planned and applicable in every scene; SAC 0's 51 failures are "precondition held, effect not achieved" | `p3_reuse_20261210/REPORT.md` |
| **Ajar drawer:** 20–60 mm, 100 scenes × 4 policies | refused by the incidental precondition drawer_closed 400/400; run anyway, the policies restore **400/400** (scripted 100/100): every refusal is **conservative**. With holes allowed, the planner asks for HOLE[drawer_closed] | `p3_reuse_20261210/REPORT_S2.md` §A |
| **S2:** a different task and plan, a cube retrieved from the drawer; operators unchanged | planned into a 5-step inverse; complete restoration **4 × 50/50** (scripted 50/50, library only no plan); the cube robustly in the drawer at every control step until the pick; no model-versus-world difference | `p3_reuse_20261210/REPORT_S2.md` §B |

**What the audit shows:** an extracted operator errs in both directions.
- It is **conservative**: incidental preconditions refuse situations the policy handles (ajar).
- It is **overconfident** where the policy fails outside its training distribution (SAC 0 at the
  +y edge).

The symbolic level cannot detect the second kind.

## 6. Ablations (P4): what exists, and the minimum still needed

**Already done:**

| Component | Ablation | Result | Source |
|---|---|---|---|
| A hole at all | the library alone | no plan, or failure: Stow 0/50, Drawer 0/20, SocketPeg no plan, S2 0/50 | Round 2; BIMANUAL_DRAFT; REPORT_S2 |
| A learned versus a hand-written capability | the scripted capability in the library | Drawer 20/20, S1 439/439, S2 50/50, SocketPeg 50/50 on 4000–4049 | as above; SocketPeg v2 REPORT §2 |
| Targeted versus direct learning | direct (the unrestricted planner's hole, no fences, a complete-goal bonus) | §3 | Round 2 |
| The interference (disturbance) model | off | Stow 1/50 | Round 2 §2.2 |
| The upstream preference | the refused set | Stow trained (§4), with the tie stated; SocketPeg symbolic and scripted | Round 3 |
| Reintegrating the skill as an operator | replan with the extracted operator, no holes | Stow 48/50; Drawer S1 and S2; SocketPeg 50, 49 and 50 of 50 (seed 0's operator lacks secured, so no plan) | Round 2; P3; SocketPeg v2 REPORT §2 |
| Stopping at the postcondition | the Drawer grasp run for its whole horizon | it drags the drawer 11–28 mm and tilts the hand up to 19°; stopped at the grasp, 20/20 pulls succeed | `drawer/stage3/1792053076/` |
| Robust versus Boolean judging | both are recorded beside every result | e.g. Stow refused seeds 2 and 3: robust 31 and 37, Boolean 33 and 38 | every report |
| Extraction rule, planner mode | mean + relaxed against min_max + exact | the same forward operators, holes, plans and full-inverse results. Extracting the learned Stow operator needed the handoff check added afterwards | `default_mode_validation/` (both reports) |

**The two added on 2026-12-11, both now done** (protocol in `p4_ablations_20261211/PLAN.md`):
1. **Signed literals. Done 2026-12-11** (`p4_ablations_20261211/REPORT.md`).
   - **Plans:** the negative literals change the plan in 2 of 4 tasks, adding the hand's final retreat:
     - Stow: retreat_to_safe;
     - SocketPeg: retreat(right).

     Drawer and S2 plan the same either way.
   - **Measured:** Stow's positive-only plan meets its own goal 48/50 and the complete goal **0/50**,
     with the hand left at cube A in all 48, as the planner predicted.
   - **Success criteria:**
     - across the 4,065 recorded episodes of the signed plans, positive-only judging hides nothing;
     - it hides all 48 above, and 96 of 196 in the superseded Nov 11 evaluation of the direct Drawer
       baseline (the handle still grasped).
   - **Capability selection:** under positive-only goals, Drawer and S2 have a cheaper hole,
     HOLE[drawer_open], which only the preference refuses.
   - **Plainly:** only the robot's hand was ever left wrong. The object negatives are implied by
     positive literals.
   - **Correction:** I expected SocketPeg's positive-only plan to skip release(socket,left). It does
     not: gripper_open(left) is a positive goal literal. It skips retreat(right).
   - **SocketPeg, measured (2026-12-12):** with the learned hole, G+ is met in 50, 49 and 50 of 50 and
     the complete goal in **0/50** each time. Every success is concealed by ¬tcp_near(peg,right)
     alone, as the planner predicted. The scripted grasp gives the same result: G+ 50/50, G 0/50.
2. **Fence terms in the reward. Done 2026-12-12** (`socketpeg_20261211/v2_curriculum/REPORT.md` §4).
   4 SAC seeds without the fence terms; everything else identical.
   - **Passing Stage 3 and Stage 4:** with fences 3 of 4; target only 1 of 4.
   - **Checkpoints with C_exec ≥ 90%:** 25 of 120 with fences, 3 of 120 without.
   - **The fence-free failures do far more damage.** At test, all three failing selected policies
     push the socket off home in 50/50 scenes, up to half a metre. One also knocks the peg out in
     24/50.
   - **The policies that pass** hold every fence at every control step, with or without the fence
     terms.
   - **Four seeds per condition:** descriptive only.
   - **The first attempt** (no curriculum) showed the reverse: 0 of 4 with fences, 3 of 4 without.
     Both attempts are reported.

   The original recommendation follows.
   - Train the SocketPeg securing hole with the target term alone: 4 SAC seeds, the approved protocol,
     run alongside the main 4 seeds, about 1 h of extra compute.
   - Measure:
     - fences broken at the stop (the socket pushed off home, the peg disturbed);
     - complete restoration.
   - The securing grip acts on exactly the objects the fences protect, so this is the task where the
     ablation can show an effect. Stow's fences never broke at the stop, even for the refused hole.
   - If the paper presents fences as a design element without an empirical claim, skip this.

**Not recommended:**
- training the refused bimanual holes;
- the direct bimanual baseline;
- more Stow seeds;
- rotation tests, which would test the library, not reuse.

## 7. Limits to state in the paper

- **Seeds:** 4 SAC seeds per condition; results are descriptive, without significance tests.
- **Stow:**
  - the cost tie (§4);
  - the domain has no "one cube per slot" constraint;
  - its two failures are invalid handoffs, not the learned skill.
- **SocketPeg:**
  - 500 Hz / 50 solver iterations is required. At ManiSkill's default the pads press about 1 N of
    their 10 N and the unsecured lift disappears (`round3_20261210/sensitivity.json`);
  - the action space is a design choice;
  - the refused holes were not trained;
  - simulation only; the facing-arm layout is kept, and real-robot work is postponed;
  - **the first attempt failed:** from the 60 mm handoff, exploration never found the grip, and 0 of 4
    main seeds learned (`socketpeg_20261211/STAGE3_FINDING.md`). The second attempt adds a
    training-only start curriculum, approved and frozen before any run. Validation, test and
    execution still start at the handoff;
  - **training is unstable:** runs switch between 0% and 100% across checkpoints, and 6 of 8 end
    idle. The results rest on the frozen checkpoint selection;
  - **socket displacement** is not persistent in any run, but two main seeds return to it at many
    checkpoints.
- **Reuse:**
  - translations only, since the library's pull is along world axes;
  - the extracted operator can be overconfident, as SAC 0 shows, and conservative, as the ajar case
    shows;
  - S2 extends a plan; it does not reorder one.
- **Rewards:** no optimality claim; the per-step reward only orders states.

## 8. Index

The source folders, all committed:
- `round2_20261112/`
- `round3_20261210/`
- `p3_reuse_20261210/`
- `p4_ablations_20261211/`
- `feasibility_20261209/`
- `socket/`
- `socketpeg_20261211/` (the first attempt) and `socketpeg_20261211/v2_curriculum/` (the second)
- `default_mode_validation/`

The manuscript's SocketPeg figure and table are in `socketpeg_20261211/v2_curriculum/paper/`. The
execution videos are listed in `manuscript_20261210/videos/README.md`; the videos themselves are
local.

Each has a REPORT.md. Checkpoints and the large per-episode outputs stay local, with their checksums
in each folder's `manifest.json`.
