# SocketPress reaching handoff: the socket-at-home predicate and the extraction (protocol)

**Status:** FROZEN 2026-12-20, before any calibration run, after every option A run and its Stage 4 had
finished. The hashes of the files the calibration runs with are in `frozen.json`. Sections 5 and 6 are
fixed now as well. The corrected module and the H1–H4 script are written after the calibration, since
they depend on its numbers. They get their own hashes, frozen before H1–H4 run.

**Asked for (2026-12-18):** once the runs finish, investigate the mismatch between `in_region(socket,home)`
and the extraction skill. Use independent calibration scenes to find which socket displacements permit
reliable extraction. Assess whether tightening the existing predicate is enough, without new predicates
and without changing the frozen Method. Do not weaken the restoration criteria. Present the correction
and its scripted feasibility results before any retraining.

## 1. The question

Option A's Stage 4 (`../press_reach_train_20261217/REPORT.md` §6) found that a learned press can meet its
contract, every fence robustly held, and still leave the next step unable to work.
- **Main seeds 1 and 3:** the contract held at the press's end in 40 and 38 test scenes. The whole plan
  then failed in 27 and 33 of those: mostly `extract(peg,right)` did not produce `above(peg,socket)`, and
  in some the peg stayed in.
- **Why it can happen:** `in_region(socket,home)` stays robustly true up to 13.1 mm from home, but the right
  hand lifts straight up from where it holds the peg, and `above(peg,socket)` needs the peg's tip within
  about 8 mm of the socket's axis. The left hand keeps its set-point, so the socket can also be dragged
  further during the lift.
- **The forward skill shows the same gap:** in 4 restored scenes, G was robustly met with
  `in_region(socket,home)` at 0.83–0.85, and the forward skill run again failed to insert the peg.
- `in_region(socket,home)` is a fence only because the goal contains it. It is not one of `extract`'s
  preconditions (`grasped`, `in_socket`, `pressing`).

The questions:
1. Which socket displacements let the frozen extraction work, and then the forward skill run again?
2. Is tightening `in_region(socket,home)` enough to make the derived contract and the goal imply that
   both work, with no new predicate, no change to the library and no change to the frozen Method?

## 2. What may change, and what may not

- **May change:** the two constants of `in_region(socket,home)`: its half-width, now 20 mm, and its
  temperature, now 10 mm. They change in a new module for the reaching revision only. The predicate's
  form stays: margin = half-width − the largest per-axis displacement from home.
- **May not change:** the frozen Method (planner, extractor, reward, executive); every other predicate;
  the library; the skills; the restoration criteria. A tighter `in_region(socket,home)` makes the goal
  stricter, never weaker. SocketPress, SocketPeg and option A keep their files and results.

## 3. Calibration (scenes 9400–9419, used for nothing else)

`scripts/press_home_calibrate.py`. One trial:
1. the forward skill;
2. `grasp` and `approach` (the library);
3. the scripted press: the slide and 8 mm press, Stage 4's reference;
4. a lateral drag: the left set-point moves `d` mm in direction `theta`, 1 mm per control step, and stays
   there, as a learned press's set-point does; 20 control steps are held;
5. the frozen executive runs `extract(peg,right)` and `withdraw(left)`, with its checks and retries;
6. if the extraction worked, the forward skill runs again from the end state.

- **Grid:** no drag once, then d in {2, 4, 6, 8, 10, 12, 15, 18} mm in each of 8 directions (every 45
  degrees). That is 65 trials per scene and 1,300 in all, run in 4 shards of 5 scenes.
- **Valid press state:** before `extract`, the target and every fence other than
  `in_region(socket,home)` are robustly held, as the learned press's contract requires. The analysis
  uses these trials only; the others are counted and reported, with the literal that excluded them.
- **The extraction works:** the executive runs `extract` and `withdraw`; at the end, the complete goal
  without `in_region(socket,home)` is robustly met; and the socket rises at most 1 mm during the first
  lift.
- **The forward skill works again:** its effects robustly hold afterwards (Stage 4's check).
- **Displacement:** the largest per-axis displacement of the socket from home, the predicate's own
  measure. It is taken before `extract` (for the extraction) and at the end state, just before the forward
  skill (for the forward skill). The vector, tilt and the set-point's lead are recorded too.

## 4. The decision rule (fixed before the calibration runs; `scripts/press_home_analyze.py`)

- **s_fail:** among valid trials, the smallest displacement at which a skill failed. That is either the
  extraction (displacement before `extract`) or the forward skill after a working extraction
  (displacement at the end state).
- **The correction:** scale the predicate down and keep its shape (temperature = half the half-width,
  as now): half-width = s_fail rounded down to 0.5 mm, temperature = half-width / 2. The Boolean
  threshold then lies at or below the smallest observed failure, and the predicate is robustly true up to
  0.65 × the half-width.
- **When tightening is not enough** (reported, no correction proposed):
  - no valid trial fails, so the displacement does not explain Stage 4's failures;
  - the robust bound (0.65 × half-width) is below the largest displacement of a no-drag trial, before
    `extract` or at the end state, so the corrected predicate would reject the scripted reference itself.
- **Also reported:** the success rate by displacement and by direction, and the largest displacement at
  which both skills worked, which shows how far success and failure overlap.

## 5. Feasibility of the correction (fresh scenes 9500–9674; gates fixed now)

With the corrected predicate frozen in a new module (`press_reach.py` and every frozen file unchanged).
"Restored" below means: the complete goal, with the corrected predicate, robustly met; the socket
stabilized (rise ≤ 1 mm in the first lift); and the forward skill works again.

- **H1, soundness (scripted drags, 9500–9549):** 4 drags per scene, theta from the 8 directions and d a
  whole number of mm from 0 to 18, drawn with a fixed random seed, 200 trials in all.
  - **Gate:** among trials whose state before `extract` meets the corrected contract (target and every
    fence robustly held), at least 98% are restored, with at least 50 such trials.
  - **Also reported:** how many failing trials the corrected contract rejects.
- **H2, the scripted reference (Stage 4's scripted mode, 9550–9599):** a valid handoff in at least 49/50,
  and restored in at least 49/50.
- **H3, Stages 1 and 2 with the corrected predicate** (fresh demonstrations 9600–9619, planning
  9620–9629): the extracted operator, the plan, the target, the fences and the handoff conditions have the
  same symbols as now.
- **H4, the existing learned presses** (main seeds 0–3, their selected checkpoints, the same 25 scenes
  9650–9674 for each): the learned press in place of the scripted one, then the same suffix.
  - **Reported per seed:** how often the corrected contract holds at the press's end, and the outcome in
    each case.
  - **Gate:** where the corrected contract holds, at least 95% are restored.

## 6. What follows

The calibration, the correction and H1–H4 are reported before any retraining. Retraining (the same
protocol as option A, with the corrected predicate) starts only with your approval.
