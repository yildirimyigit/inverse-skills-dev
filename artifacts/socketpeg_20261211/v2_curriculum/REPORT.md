# SocketPeg, second attempt: results (2026-12-12)

**The verdict, by the rule frozen before training (PROTOCOL_V2 §6): the second attempt succeeds.**
3 of the 4 main runs pass both Stage 3 and Stage 4 on the new test scenes 4000–4049.

**In short:**
- **Main runs (with fences), SAC seeds 0–3:** seeds 1, 2 and 3 secure the socket with every fence
  held in 50/50 test scenes. The full inverse then restores the complete goal in **50, 49 and
  50 of 50**. Seed 0 never learned (0/50).
- **The fence-free ablation (P4 B):** 1 of 4 runs learned. Its checkpoint is the earliest one,
  5,000 interactions, and it passes 50/50. The run then lost the skill by 35k. The other three never
  learned, and their selected checkpoints push the socket off home in every test scene, up to half a
  metre.
- **Socket displacement:** not persistent in any run, by the pre-registered rule. Main seeds 2 and 3
  still push the socket off home at many later checkpoints (§3).
- **Training is unstable.** Runs switch between 0% and 100% from one checkpoint to the next.
  6 of the 8 runs end training idle: the hand never touches the socket. Only the frozen selection
  rule, the best validation checkpoint within the budget, turns this into the results above.
- **The curriculum helped the Method's runs, not the fence-free ones.**
  - With fences, 3 of 4 runs reached the target in ≥ 90% of validation scenes and met the contract.
    In the first attempt, 1 of 4 reached it, and never with the contract.
  - Without fences, 1 of 4 reached it, against 3 of 4 in the first attempt.
  - The first attempt trained for 30,000 interactions, this one for 150,000.
  - None of the 30,000 curriculum starts failed the handoff conditions.

Everything below follows PROTOCOL_V2.md, unchanged. Nothing was tuned after the first results came
in.

## 1. What ran

- **8 runs:** "with fences" (the Method's reward) and "target only" (the same reward without the
  fence terms), SAC seeds 0–3 each.
  - Every run: 150,000 interactions, the training-only start curriculum, and validation every 5,000
    on scenes 500–519 from the real 60 mm handoff.
- **The budget rule** (§4) read validation only. 3 of the 4 main runs (seeds 1, 2, 3) reached
  C_exec ≥ 0.9 by 60,000, so **the budget is 60,000 for both conditions**.
  - Selection: the highest validation C_exec within 60,000, the earliest among equals.
  - The selection up to 150,000 would have been the same checkpoint in all 8 runs.
- **Every selected checkpoint reproduced its validation record exactly** before its test (§7 of the
  protocol).
- **The test scenes 4000–4049** were not used by any SocketPeg script before this test.
  - Stage 4 and the scripted references ran on the same scenes.
- **The curriculum's starts:** 0 fallbacks in 30,000 training episodes (3,750 per run). Every start
  met the handoff conditions robustly, as the curriculum check (§2a) predicted.
- **The reboot (2026-12-11, about 21:30 UTC)** stopped main seeds 2 and 3 at 145,000 interactions,
  before they wrote their summaries.
  - Both were trained again from the start with the same seeds (`resume_v2.sh`). The interrupted
    folders are kept in `T_interrupted/`.
  - `rerun_check.json`: all 29 shared checkpoints (5k–145k) have **identical policy weights**, and all
    29 validations are identical, in both seeds. The reruns are the same runs.

## 2. Final results on the test scenes 4000–4049

Each run at its selected checkpoint. Target and contract are judged where the executive stops the
skill. The complete goal is the signed restoration goal, judged robustly after the planned inverse;
the Boolean count is in brackets.

| Run | Selected at (validation C_exec) | Test: target | Test: contract | A fence not held at the stop | Stage 4 full: complete goal | Relearned operator | Positive-only plan: G+ / G | Passes |
|---|---|---|---|---|---|---|---|---|
| with fences, seed 0 | 5k (0%) | 0/50 | 0/50 | 50 | 0/50 (0) | no plan | 0 / 0 | no |
| with fences, seed 1 | 50k (100%) | 50/50 | 50/50 | 0 | **50/50** (50) | 50/50 | 50 / 0 | **yes** |
| with fences, seed 2 | 30k (100%) | 50/50 | 50/50 | 0 | **49/50** (49) | 49/50 | 49 / 0 | **yes** |
| with fences, seed 3 | 45k (100%) | 50/50 | 50/50 | 0 | **50/50** (50) | 50/50 | 50 / 0 | **yes** |
| target only, seed 0 | 5k (100%) | 50/50 | 50/50 | 0 | 50/50 (50) | — | — | yes |
| target only, seed 1 | 5k (0%) | 0/50 | 0/50 | 50 | 0/50 (0) | — | — | no |
| target only, seed 2 | 5k (0%) | 0/50 | 0/50 | 50 | 0/50 (0) | — | — | no |
| target only, seed 3 | 5k (0%) | 0/50 | 0/50 | 50 | 0/50 (0) | — | — | no |

**The references on the same scenes** (`E_stage4/stage4_scripted.json`):
- **scripted securing grasp:** 50/50 (50);
- **scripted, positive-only plan:** G+ 50/50, complete goal 0/50. All 50 are concealed by
  ¬tcp_near(peg,right);
- **library only:** 0/50; extract(peg,right) is refused at its precondition.

**The relearned operator** (Stage 4 "relearned") is modelled from the policy's own executions on
scenes 600–609 and planned with no hole.
- For seeds 1–3 its effects contain secured(socket,left), and it restores the goal as often as the
  hole does.
- Seed 0's operator has no such effect (add: none; delete: gripper_open(left)), so the planner finds
  no plan. That is the correct outcome for a skill that does not secure.

**Seed 2's single failure, scene 4026:**
- the learned grip held robustly (secured 0.96) with every fence kept, and the extraction succeeded;
- the library's place(peg,src,right) then failed all 3 attempts. The peg ended outside its source
  region and away from the right hand (scores 0.02 and 0.00).
- The scripted reference restores scene 4026. This failure therefore follows the learned grip, in a
  later library step; why it happened is not diagnosed.
- It is the same scene in "relearned" and "positive only", seed 2's only failure in each.

## 3. Through training (validation, 20 scenes, every 5,000 interactions)

The four measures are kept apart, as you asked. Every value is in `results_v2.json` and in the
figure (`paper/socketpeg_learning.png`).

| Run | First target ≥ 90% | First C_exec ≥ 90% | Checkpoints at C_exec ≥ 90% (of 30) | Complete restoration ≥ 90% (of 21 measured) | End of training |
|---|---|---|---|---|---|
| with fences, seed 0 | never | never | 0 | 0 | idle from 15k |
| with fences, seed 1 | 35k | 50k | 3 (50–60k) | 3 | idle from 65k |
| with fences, seed 2 | 30k | 30k | 11 (30k–125k, with gaps) | 7 | switching: C_exec 0% at 150k |
| with fences, seed 3 | 45k | 45k | 11 (45k–150k, with gaps) | 6 | C_exec 100% at 150k |
| target only, seed 0 | 5k | 5k | 3 (5k, 20k, 25k) | 3 | idle from 35k |
| target only, seed 1 | never | never | 0 | 0 | idle from 40k |
| target only, seed 2 | never | never | 0 | 0 | idle from 15k |
| target only, seed 3 | never | never | 0 | 0 | idle from 20k |

- **"Idle"** means: at every later checkpoint, the target is never reached and every fence holds at
  the stop. The hand does not touch the socket; the median socket shift is 0.1 mm.
- **Complete restoration follows C_exec closely.** It is ≥ 90% at a checkpoint only where C_exec is
  ≥ 90%.

**Socket displacement, the pre-registered test (§5).** Take the first checkpoint where the target is
reached in ≥ 90% of scenes. Displacement is persistent if, from there on, the home fence is not held
at the stop in ≥ 50% of the reaching episodes at every checkpoint.

| Run | First target ≥ 90% | Checkpoints from there with the home fence not held in ≥ 50% of reaching episodes | Persistent |
|---|---|---|---|
| with fences, seed 1 | 35k | 1 of 24 | no |
| with fences, seed 2 | 30k | 9 of 25 | no |
| with fences, seed 3 | 45k | 7 of 22 | no |
| target only, seed 0 | 5k | 2 of 30 | no |

- A checkpoint where no episode reaches the target counts as "not displaced". The verdicts do not
  depend on this: each run has checkpoints that reach the target in all 20 scenes with the home fence
  held.
- **Plainly:** the curriculum did not cure the socket-displacement behaviour. It no longer
  persists, but main seeds 2 and 3 keep returning to it. Seed 2 pushes the socket off home in all
  20 scenes at 80k, 90k, 110k, 140k and 150k. Selection avoids those checkpoints because they fail
  the contract.

## 4. P4 B: the fence terms in the reward

Same curriculum, budget, selection, scenes and evaluation; only the fence terms differ.

| | With fences | Target only |
|---|---|---|
| Runs passing Stage 3 and Stage 4 | **3 of 4** | **1 of 4** |
| Runs ever reaching the target in ≥ 90% of validation scenes | 3 of 4 | 1 of 4 |
| Checkpoints at C_exec ≥ 90%, all four runs | 25 of 120 | 3 of 120 |
| Selected policies that fail: what they do at test | seed 0: shifts the socket up to 33 mm; a fence robustly broken in 5 of 50 Stage 4 episodes | seeds 1, 2 and 3: the home fence robustly broken in 50/50 Stage 4 episodes, the socket up to 508, 461 and 147 mm away; seed 2 also knocks the peg out in 24/50 |

- **Execution (Stage 4 "full"), the passing policies:** every fence held at every control step,
  0 retries, the socket shifted at most 7.5–11.9 mm, and the peg never left the socket.
  - This holds for the main seeds 1–3 and for the fence-free seed 0.
- **What this does and does not show.**
  - Four seeds per condition support no statistical claim.
  - Descriptively, more runs learned the skill with the fence terms than without (3 against 1).
  - The fence-free runs that failed caused far more damage: the socket thrown up to half a metre,
    and the peg knocked out.
  - Where a fence-free run did learn, its skill was as clean as the fenced ones at its selected
    checkpoint.
- **The first attempt, for comparison** (no curriculum, the real handoff): with fences 0 of 4 learned;
  target only 3 of 4 learned, unstably (STAGE3_FINDING §5). The curriculum reverses which condition
  learns more often. The two attempts differ in more than the reward, so they are not one
  experiment; both are reported.

## 5. P4 A2: the positive-only plan in SocketPeg

The planner predicted (`p4_ablations_20261211/REPORT.md`) that SocketPeg's positive-only plan skips
retreat(right) and leaves ¬tcp_near(peg,right) unmet.
- **Measured:** with the learned hole (seeds 1–3), G+ is met in 50, 49 and 50 of 50, and the complete
  goal in **0/50 every time**. Every G+ success is concealed by ¬tcp_near(peg,right), and no other
  literal is unmet.
- **With the scripted grasp:** G+ 50/50, complete goal 0/50, the same literal.
- So the physical runs match the planner's prediction exactly.

## 6. Does a robustly secured grip predict a successful extraction?

- **Yes, in every case measured here.** Each learned grip that ended robustly secured was followed
  by a successful first extraction: the peg out, the socket home.
  - That is 200 of 200 in Stage 4 "full": main seeds 1–3 and fence-free seed 0, 50 each.
- **The case flagged in the first attempt does not recur.** There, a fence-free grip judged secured
  just above the threshold let the socket come away with the peg.
  - Here, the learned grips pinch with a median peak of 12.5–17.2 N per run, well above the 5 N in
    the predicate's margin.

## 7. Limits to state

- **Seeds:** 4 per condition; descriptive only.
- **The curriculum** is a training aid we added after the first attempt failed, with your approval.
  The protocol was frozen before any v2 run, and validation, test and execution all start at the
  real handoff.
  - Still, the Method did not learn this hole from the handoff alone (the first attempt). The paper
    should say so.
- **Instability:** the results rest on checkpoint selection. A run's final policy is often idle, and
  the success at the selected checkpoint does not last through training. The fence-free seed 0 was
  selected at 5,000 interactions, early in the curriculum's ramp, and was idle by 35,000.
- **The scene:** facing arms, 500 Hz with 50 solver iterations (BIMANUAL_DRAFT §3.8), simulation
  only.
- **Rewards:** no optimality claim.
- **Seed 2's failure** happens downstream of the learned step and is not diagnosed.

## 8. Videos for the manuscript

In `artifacts/manuscript_20261210/videos/` (local, not in Git; checksums in `videos/README.md`):
- `socketpeg_full_seed4000.mp4`: the full pipeline with main seed 1's selected skill;
- `socketpeg_scripted_seed4000.mp4`: the scripted reference;
- `socketpeg_unsecured_seed4000.mp4`: why the hole exists. Without securing, extraction lifts the
  socket 139 mm off home.

Each filmed policy episode was compared with its evaluation record of the same scene: the same plan,
steps, outcomes and attempts, and no forward re-roll. All matched.

## 9. Files

- `PROTOCOL_V2.md`: the frozen protocol, written before any v2 run;
- `T_training/<run>/{config,summary}.json`: training records (checkpoints local);
- `T_test/`: the budget rule's choice and the Stage 3 test, per run;
- `E_stage4/`: Stage 4 per run and the references;
- `E_curves/`: complete restoration on validation at 21 checkpoints per run;
- `results_v2.json` (`summarize_v2.py`): every measure above;
- `paper/` (`paper_results.py`): the figure, the table and their data;
- `rerun_check.json` (`rerun_check.py`) and `resume_v2.sh`: the reboot and the restart;
- `T_interrupted/`: the two runs the reboot stopped, kept as they were.
