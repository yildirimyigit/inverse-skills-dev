# SocketPeg, second attempt: the frozen protocol (2026-12-11)

**Status:** written before any v2 training, and frozen together with the curriculum check (§2).

**Approved by you on 2026-12-11:** option B of `../STAGE3_FINDING.md`:
- a start-state curriculum in training only;
- 60,000 interactions, which you allowed me to raise up to 300,000 if needed.

**The first attempt stays in the record unchanged:**
- `../PROTOCOL.md`, `../STAGE3_FINDING.md`, `../T_training/`, `../E_stage4/`, `../E_curves/`;
- its remaining approved runs (the "target only" seeds) and its evaluations ran to the end (§8).

**Not changed:**
- the predicates, the reward formulation (`hole_reward`; "target only" calls it without fences) and
  the fences;
- the planner, the executive, the hole spec (`artifacts/socket/hole_spec.json`, sha256 53a5f84f…)
  and the scene;
- the observation (10-D), the action (4-D, the left hand) and the 40-step episode;
- the SAC settings, the training scenes (0–31) and the validation scenes (500–519);
- the selection rule.

## 1. What changes, and only this

**1. A start-state curriculum, in training episodes only.**
- **Where an episode starts:** after the cached handoff, the open left hand moves to

  start = g + u · (h − g)

  where:
  - g is the socket's grasp point;
  - h is the hand's position at the handoff, the pre-grasp about 60 mm back along the 45° approach;
  - u is drawn uniformly from [0, p] at each training episode's reset.
- **The schedule:** p = min(1, t / 30,000), where t is the number of interactions so far. So p rises
  linearly from 0 at the start to 1 at 30,000, and stays at 1. After 30,000 the starts are uniform
  over the whole segment, from the grasp point (u = 0) to the handoff itself (u = 1).
- **The motion:** the scripted grasp's own forward move (`prim.move`, scale 0.3, tolerance 2 mm),
  stopped at the start. The left gripper stays open; the right arm holds.
- **A safeguard:** if a start fails any handoff condition robustly, the episode starts from the
  handoff itself, and the fallback is counted. §2 checks that this does not happen.
- **Where it lives:** `SocketHoleEnv(start_curriculum=True)`, tested in
  `tests/test_socket_curriculum.py`. It cannot be combined with `exact_handoff`, so validation, the
  test and Stage 4 always start at the handoff.

**2. The budget.**
- Every run trains for 150,000 interactions. The primary budget is 60,000, and the budget rule (§4)
  decides which checkpoints selection may use.
- 300,000 is not used in this attempt.
- Training to 150,000 in every run also shows whether a socket-displacement problem persists or
  resolves with more training.

**3. Validation** every 5,000 interactions: 30 checkpoints per run, all kept. The first attempt
validated every 2,500 within 30,000.

**4. New final test scenes: 4000–4049.**
- No SocketPeg script has used them or their re-rolls (+10,000 k). Stow's Round 3 used 4000–4019,
  but in a different environment.
- I first reserved 3000–3049. A pipeline smoke test of `socket_stage3_test.py` then ran on them with
  an untrained, 1,000-interaction checkpoint (target 0/50, every handoff valid). It shows nothing
  about any learned policy, but those scenes are no longer untouched, so they are not used.
- The test runs once per run, after the budget rule (`scripts/socket_stage3_test.py`).
- Stage 4 uses the same scenes, and the scripted references are rerun on them.

**5. More is recorded**, without changing what is selected:
- **at each validation, the training episodes since the last one:** their mean u; the fallbacks;
  the share reaching the target overall and from u ≥ 0.9; the share breaking a fence; the socket's
  shift;
- **per validation episode:** the socket's shift at the stop, and the fences not robustly held at the
  stop.

**Scripts:**
- `scripts/socket_stage3_train_v2.py` imports the first attempt's validation, judging, summaries,
  SAC settings and selection from `socket_stage3_train.py`, so they are identical;
- `scripts/socket_stage3_test.py`;
- `scripts/socket_stage4_execute.py`, with `--checkpoint` and `--curve-interactions` added. Its
  defaults behave as before.

## 2. Before training: do the curriculum's starts meet the handoff conditions?

**The check:** `curriculum_check.py`, writing `curriculum_check.json`.
- **Starts:** every training scene (0–31) × u ∈ {0, 0.25, 0.5, 0.75, 1}, 160 in all, each made by the
  environment's own curriculum move.
- **At each start, robustly:**
  - the target is not met: secured(socket,left) ≤ 0.2;
  - the fences hold: in_region(socket,home) ≥ 0.8 and in_socket(peg) ≥ 0.8;
  - gripper_open(left) and tcp_near(socket,left) hold.
- **Pass:** all 160 starts. Otherwise training does not start.

### 2a. Result: PASS, 160/160

| At the start, over all 160 | Worst value | Needed |
|---|---|---|
| secured(socket,left), the target | 0.0013 (largest) | ≤ 0.2 |
| in_region(socket,home), a fence | 0.979 (smallest) | ≥ 0.8 |
| in_socket(peg), a fence | 0.942 (smallest) | ≥ 0.8 |
| gripper_open(left), tcp_near(socket,left) | held in all 160 | ≥ 0.8 |
| The socket's shift from home | 0.9 mm (largest) | — |
| The left fingers' pinch | 0 N (largest) | — |

- The real handoff lies 61.2–62.2 mm from the grasp point.
- **Smoke run (2,000 interactions, scratch, not a result):** every training start passed the
  safeguard, 0 fallbacks.

## 3. Both reward conditions are treated identically

| | "with fences" (main) | "target only" (P4 B) |
|---|---|---|
| SAC seeds | 0–3 | 0–3 |
| Reward | `hole_reward(target, fences)` | `hole_reward(target, ∅)` |
| Curriculum, budget, validation, selection, budget rule, test, Stage 4 | identical | identical |

**Compute:** at most 5 processes at once. The 4 main runs first, then the 4 "target only" runs, then
the evaluations.

## 4. The budget rule and selection

- **The budget rule:** the primary budget is 60,000. If fewer than 3 of the 4 main runs reach
  validation C_exec ≥ 0.9 at some checkpoint up to 60,000, the budget becomes 150,000. The rule reads
  validation only, never the test, and the same budget applies to both conditions.
- **Selection,** unchanged: the highest validation C_exec at the stop, the earliest checkpoint among
  equals, among the checkpoints within the budget.
- **Both selections are recorded** in every run's summary (up to 60,000 and up to 150,000). Only the
  one the rule picks is tested.

## 5. Evaluation

All on the new test scenes 4000–4049, by each run's selected checkpoint, with the first attempt's
procedures and pass marks:

| Measure | Runs | Pass mark or use |
|---|---|---|
| Stage 3 test: target reached at the stop; contract C_exec; fences not held and broken at the stop; broken during; socket shift | all 8 | selected validation C_exec ≥ 0.9 |
| Stage 4 "full": the complete goal, robust (Boolean beside) | all 8 | ≥ 0.8 for the main runs |
| Stage 4 "relearned": operator modelled on 600–609, planned with no hole | 4 main | ≥ 0.8, and its effects contain secured |
| Stage 4 "positive only" (P4 A2) | 4 main | reported, against the planner's prediction ¬tcp_near(peg,right) |
| Stage 4 references: scripted, scripted positive only, library only | once | reference |
| Does secured predict extraction? (after the first extract) | all 8 | reported; any failure after a robustly secured grip flagged |
| P4 B measures (target at the stop; fences at termination; throughout execution, in episodes and steps; socket shift; peg out; complete restoration) | all 8 | reported per seed and condition |

**Throughout training, per checkpoint and per run** (your request of 2026-12-11), each reported
separately:
- target achievement at the stop (`reached_rate`);
- complete contract satisfaction (C_exec);
- fence violations: not robustly held at the stop; robustly broken during the skill, in episodes and
  in steps;
- the socket's shift at the stop;
- complete restoration: the full plan on the validation scenes (`socket_stage4_execute.py curve`), at
  checkpoints 5k, 10k, …, 60k and 70k, 80k, …, 150k (21 per run), for all 8 runs;
- the training episodes' own figures (§1.5).

**Socket displacement: what counts as persistent, set now.** For a run, take the first checkpoint
at which the target is reached in ≥ 90% of validation scenes. Displacement is **persistent** if, at
that checkpoint and at every later one, the home fence is not robustly held at the stop in ≥ 50% of
the episodes that reach the target. It is reported per run either way, with the median socket shift
at the stop.

## 6. When the attempt counts as failed

- **Pass, per run:** Stage 3 (selected validation C_exec ≥ 0.9) and Stage 4 "full" (≥ 0.8 on
  4000–4049).
- **The second attempt succeeds** if at least 3 of the 4 main runs pass both.
- **Otherwise it has failed.** Then I report the results and change nothing further, as you asked.
- **The "target only" runs** are reported whatever they show. They do not decide success.

## 7. Stop and report if

- the curriculum check (§2) fails;
- a selected checkpoint does not reproduce its validation record;
- a correctness problem needs a new decision.

## 8. The first attempt, completed

**Completed** before any v2 run started. Its full record is in `../STAGE3_FINDING.md` §5.
- **With fences:** 0/4 learned. Every selected policy is the do-nothing checkpoint at 2,500, and every
  Stage 4 condition is 0/50.
- **Target only:** 3/4 learned a securing skill. Test C_exec 50, 8, 24 and 38 of 50; Stage 4 "full"
  50, 0, 9 and 36 of 50 (Boolean 50, 1, 46, 37).
- **Fence-free learning was unstable** across checkpoints and often displaced the socket.
- **Flagged:** for one fence-free seed, 7 learned grips just above the robust threshold were judged
  secured, yet extraction pulled the socket away.

**None of this changes v2:** the protocol above was frozen and committed (1d3705b) before these
results were in.
