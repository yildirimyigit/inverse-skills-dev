# SocketPress home correction: the drift diagnostic (report)

**Date:** 2026-12-21. **Protocol:** `DIAGNOSTIC.md`, frozen with its controllers and script before any run
(`frozen_diagnostic.json`, in 6837b67). **Scenes:** fresh, 9700–9719. **Nothing was retrained.** The frozen
Method, the reward, the evaluation criteria and every earlier result are unchanged.

The analysis is `scripts/press_home_diagnostic.py analyze`, which writes `diagnostic/summary.json`; the
episodes are in `diagnostic/shard{0..3}.json`.

## 1. Answers

| Question | Answer |
|---|---|
| 1. Where does the socket move? | **During `extract`.** `withdraw` moves it 0.1–0.2 mm (at most 0.6 mm). |
| 2. Current controller vs clearing the horizontal lead | **Clearing makes it worse.** About 3.7 mm of the lead is what holds the pressing hand still. Clearing it lets the hand slide and drag the socket about 4.7 mm, whatever the lead was. **Resetting the lead to the reference press's** removes only the excess: the socket then moves a steady 1.2 mm. |
| 3. The learned policies | **Under the current controller the diagnostic reproduces option A's extraction failures**, in 29 of the 75 episodes where the original contract held. Under the reference controller the extraction works in 77/80. |
| 5. Is the controller alone enough? | **No.** The original predicate's contract accepts sockets 8.5–11.5 mm from home, and from there restoration fails: mostly the forward skill cannot re-insert the peg. Tightening is needed for that. |
| Is any pair sufficient by the frozen criteria? | **No.** Reference plus the tightened predicate comes closest: it is physically sound in every case (255/255). It restores the goal in 91% of scripted and 89% of learned episodes where the contract held; the marks are 98% and 95%. |

**Checks on the design:**
- **The same episode under every controller:** across all 1,000 pairs, the controllers' runs are identical up
  to `extract` (largest difference 0.0000 mm).
- **Both predicates on the same states:** the tightened predicate is robustly true at all 3,000 points
  where the executive reads `in_region` (the measured start and the press's start). So running the
  executive with the original predicate decides nothing differently.

## 2. Where and how much the socket moves (horizontal, mm; median / max)

| Episodes | Controller | During `extract` | During `withdraw` |
|---|---|---|---|
| Scripted | keep | 1.51 / 4.18 | 0.16 / 0.59 |
| Scripted | clear | 4.65 / 4.94 | 0.11 / 0.21 |
| Scripted | reference | **1.21 / 1.67** | 0.11 / 0.21 |
| Learned | keep | 3.43 / 5.93 | 0.15 / 0.27 |
| Learned | clear | 4.71 / 5.11 | 0.12 / 0.22 |
| Learned | reference | **1.38 / 2.01** | 0.12 / 0.27 |

Scripted episodes by the horizontal lead at the handoff (median movement during `extract`):

| Lead | keep | clear | reference |
|---|---|---|---|
| 0–6 mm | 1.39 | 4.66 | 1.26 |
| 6–10 mm | 2.18 | 4.62 | 1.12 |
| 10–15 mm | 3.44 | 4.65 | 1.07 |

**What drives it:**
- **Under keep,** the movement grows with the lead.
- **Under clear,** it is the same about 4.7 mm at any lead: the hand moves to where it can hold itself
  still.
- **Under reference,** it is the same at any lead: about 1.2 mm toward +y, with x within ±1 mm.
  - That remainder does not depend on the lead. It is probably the hand sliding as the press force falls
    during the lift. That cause is not tested.

## 3. The three controllers by the two predicates

Physical outcomes do not depend on the predicate:
- **Extracted:** every planned step worked, and the goal without `in_region` is robustly met at the end.
- **Stabilized:** the socket rises at most 1 mm in the first lift.
- **Forward again:** the forward skill, run again, works.

The contract is judged at the handoff to `extract`, before the controller acts. "Restored" means the
complete goal with that predicate is met, and the episode is physically restored.

**Scripted** (420 per controller: 20 scenes × 21 drags)

| Controller | Extracted | Stabilized | Forward again | Predicate | Contract held | ...physically restored | ...restored |
|---|---|---|---|---|---|---|---|
| keep | 338 | 338 | 284 | original | 338 | 284 (84%) | 284 (84%) |
| | | | | tight | 219 | **219 (100%)** | 173 (79%) |
| clear | 324 | 338 | 248 | original | 338 | 248 (73%) | 248 (73%) |
| | | | | tight | 219 | 205 (94%) | 25 (11%) |
| reference | 338 | 338 | 287 | original | 338 | 287 (85%) | 287 (85%) |
| | | | | tight | 219 | **219 (100%)** | **200 (91%)** |

The scripted press without a drag held the contract and was restored in 20/20 scenes, except under clear:
17/20 with the original predicate and 4/20 with the tightened one.

**Learned** (80 per controller: 20 scenes × option A's main seeds 0–3)

| Controller | Extracted | Stabilized | Forward again | Predicate | Contract held | ...physically restored | ...restored |
|---|---|---|---|---|---|---|---|
| keep | 46 | 73 | 44 | original | 75 | 44 (59%) | 44 (59%) |
| | | | | tight | 36 | **36 (100%)** | 26 (72%) |
| clear | 74 | 74 | 68 | original | 75 | 68 (91%) | 68 (91%) |
| | | | | tight | 36 | 33 (92%) | 6 (17%) |
| reference | 77 | 73 | 72 | original | 75 | 72 (96%) | 72 (96%) |
| | | | | tight | 36 | **36 (100%)** | **32 (89%)** |

Per run, as contract held / restored where held:

| Run | keep, original | keep, tight | clear, original | clear, tight | reference, original | reference, tight |
|---|---|---|---|---|---|---|
| seed 0 | 20/20 | 20/20 | 20/17 | 20/4 | 20/20 | 20/20 |
| seed 1 | 18/5 | 0/0 | 18/18 | 0/0 | 18/18 | 0/0 |
| seed 2 | 18/18 | 16/6 | 18/18 | 16/2 | 18/18 | 16/12 |
| seed 3 | 19/1 | 0/0 | 19/15 | 0/0 | 19/16 | 0/0 |

## 4. What each failure is

**The original predicate: the contract holds, and the forward skill then fails.** It is the same under
every controller.

| Controller | Episodes | Socket at the handoff | Socket at the end | Failure |
|---|---|---|---|---|
| keep | 54 scripted | 8.5–10.9 mm | 9.7–13.5 mm | all: the forward skill again |
| reference | 51 scripted | 8.5–10.9 mm | 9.7–12.3 mm | all: the forward skill again |
| reference | 3 learned (seed 3) | 9.5–11.5 mm | — | 2 not stabilized, 1 the forward skill again |

- The original predicate is robustly true up to 13.1 mm. The forward skill fails from about 9.7 mm, as the
  calibration found (8.8 mm).
- **No controller can fix this.** The socket is already too far out when the press hands over.

**Under keep, the learned presses' extraction fails.** The original contract held and the episode still
failed in 31 cases, and in 29 of them the extraction itself failed. Across the 31, the socket was
5.8–11.5 mm out at the handoff and 13.7–19.6 mm at the end. This is option A's failure. The reference controller removes it: seeds 1 and 3 go from 5/18 and
1/19 to 18/18 and 16/19.

**The tightened predicate: physically fine, but the goal is uncertain at the end.**
- **Under keep:** 46 scripted and 10 learned episodes. The socket was 1.8–5.5 mm out at the handoff and
  5.6–9.7 mm at the end.
- **Under reference:** 19 scripted and 4 learned episodes. The socket was **4.4–5.5 mm** out at the
  handoff and 5.6–6.8 mm at the end.
- In every case the only unmet literal is `in_region(socket,home)`.
- **The reason:** a press that ends within about 1.2 mm of the contract's robust bound (5.55 mm) is carried
  past it by the remaining drift. All of these episodes were physically restored.

## 5. Recommendation: the smallest correction the data support

**Both changes are needed, and each fixes a different failure:**
- **The reference controller:** at the handoff from the press to `extract`, reset the left set-point's
  horizontal lead to the reference press's lead, (−0.04, −3.66) mm, and keep its vertical target.
  - It removes the lead-driven drift that broke the learned extractions.
  - Without it, the tightened predicate's goal fails in 21% of scripted and 28% of learned
    contract-held episodes.
- **The tightened predicate:** `in_region(socket,home)` with a half-width of 8.5 mm and a temperature of
  4.25 mm.
  - Without it, the contract accepts sockets 8.5–11.5 mm from home, from which restoration fails: 15% of
    scripted and 4% of learned contract-held episodes. That is the forward skill again in all the scripted
    ones, and stabilization or the forward skill in the learned ones.

**Together:** every contract-held episode is physically restored (255/255). The goal is robustly met in
91% of scripted and 89% of learned ones. This is below the frozen marks, so by the protocol **no tested
correction is sufficient**.

**What remains:**
- A steady drift of about 1.2 mm during `extract`, under the reference controller, at any lead.
- One predicate is both a fence, checked before `extract`, and a goal literal, checked after it. Any
  movement between those checks can carry a state from inside the robust band to outside it.
- Shrinking the drift shrinks that band; only zero drift would remove it.

**Options from here** (each needs your approval; nothing is started):
1. **Adopt reference plus the tightened predicate, and report the remaining gap.** The paper would state
   it as a measured limitation of this domain. Then:
   - a confirmatory run on other fresh scenes;
   - then retraining under the corrected domain, with the same protocol as option A.

   The reward is unchanged. The tightened fence penalizes the press from 8.5 mm, rather than 20 mm.
2. **First try to remove the remaining drift:**
   - recalibrate the reset lead on the calibration scenes 9400–9419, to the lead that holds the hand still
     after the lift (about 4.7 mm toward −y, against 3.66 mm);
   - rerun this diagnostic on fresh scenes.

   It may not work: the drift seems to come from the press force changing during the lift.

My recommendation is option 1. Both changes are justified by separate, clean evidence. The gap that
remains is small, physically harmless and now precisely measured. Option 2 is calibration against a
detail of this simulated controller, and it may not generalize.

## 6. What did not change

- **The Method:** `git diff 63c6e9b` on `core`, `operators` and `predicates` is empty.
- **Unchanged files:** the executive, the skills, every other predicate, `press_reach.py`, option A's
  frozen files and all earlier results.
- **The criteria:** the restoration criteria are unchanged.
- **The new controller variants** are only in `src/inverse_skills/envs/press_reach_clear.py`, and nothing
  trained or frozen uses them.
- **Tests:** 403 pass, 4 of them new for the controller variants.

## 7. Files

- `DIAGNOSTIC.md`, `freeze_diagnostic.py`, `frozen_diagnostic.json`: the protocol and its freeze (6837b67).
- `src/inverse_skills/envs/press_reach_clear.py`, `tests/test_press_reach_clear.py`,
  `scripts/press_home_diagnostic.py`: also in 6837b67.
- `diagnostic/shard{0..3}.json`: the 1,500 episodes.
- `diagnostic/summary.json`: the analysis.
- Logs (local): `logs/diagnostic_shard*.log`, `logs/diagnostic_analyze.log`.
