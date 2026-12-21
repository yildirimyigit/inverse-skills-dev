# SocketPress home correction: the confirmatory evaluation (report)

**Date:** 2026-12-21. **Protocol:** `CONFIRM.md`, frozen with its script before any run (`frozen_confirm.json`,
in 1a72a34). **Scenes:** fresh, 9800–9849. **Nothing was retrained.** The policies, the frozen Method, the
reward, the pass marks and every earlier result are unchanged. The controller was not recalibrated, and no
predicate was changed.

The analysis is `scripts/press_home_confirm.py analyze`, which writes `confirm/summary.json`. The 1,450
episodes are in `confirm/shard{0..3}.json`.

## 1. Answers

| Question | Answer |
|---|---|
| Is reference + the tightened predicate sufficient by the frozen marks? | **No.** It is sound but not coherent. Every contract-held episode is physically restored: 554/554 scripted and 88/88 learned (main runs). G is robustly met in 89.2% of scripted and 94.3% of learned contract-held episodes; the marks are 98% and 95%. |
| Is reference + the original predicate sufficient? | **No.** It is neither sound nor coherent. Where its contract holds, 83.6% of scripted and 94.97% of learned (170/179) episodes are physically restored. |
| The press without a drag (reference) | 50/50 under both predicates (mark: 49). |
| Do the existing main policies pass Stage 4's marks under the corrected domain? | **Only seed 0.** Seeds 1, 2 and 3 fail G (0, 36 and 0 of 50; mark 40). Their presses were trained against the 20 mm fence and leave the socket beyond the tightened contract. |
| Did the predicates agree where the executive reads `in_region`? | **Yes.** The tightened one is robustly true at all 2,900 read points, so the executive decided nothing differently. |

The remaining failure is the one the diagnostic found:
- A contract-held episode misses G only when its press ends 3.8–5.5 mm from home.
- The steady drift during `extract` then carries the socket to 5.6–6.7 mm, past the tightened predicate's
  robust bound of 5.55 mm.
- Every such episode was physically restored, and `in_region(socket,home)` was the only unmet literal.

## 2. Where the socket moves (reference controller, horizontal, mm; median / max)

| Episodes | During `extract` | During `withdraw` |
|---|---|---|
| Scripted (849 that reached both steps) | 1.22 / 2.28 | 0.11 / 0.26 |
| Main runs (187) | 1.36 / 2.67 | 0.11 / 0.31 |
| Fence-free runs (51) | 1.94 / 4.83 | 0.13 / 0.35 |

The diagnostic gave 1.21 / 1.67 for scripted and 1.38 / 2.01 for learned episodes. The drift reproduces.

## 3. Per seed: option A's policies under the reference controller (50 scenes each)

The first four rows do not depend on the predicate. Where a cell has two numbers, they are
original / tightened.

**Main runs (with fences)**

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|---|
| Physically extracted | 49 | 50 | 48 | 40 |
| Stabilized, rise ≤ 1 mm (Stage 4 mark ≥ 40) | 49 | 40 | 48 | **35** |
| Forward skill again | 49 | 40 | 48 | 34 |
| Physically restored (all three) | 49 | 40 | 48 | 33 |
| **Contract held** | 49 / 49 | 42 / **0** | 48 / 39 | 40 / **0** |
| **Complete signed goal G** (Stage 4 mark ≥ 40) | 49 / 47 | 42 / **0** | 48 / **36** | 40 / **0** |
| **Overall success**, all 50 episodes (G and physically restored) | 49 / 47 | 40 / 0 | 48 / 36 | 33 / 0 |
| Where the contract held: restored | 49/49 / 47/49 | 40/42 / – | 48/48 / 36/39 | 33/40 / – |
| Where the contract was rejected: restored | 0/1 / 0/1 | 0/8 / 0/50 | 0/2 / 0/11 | 0/10 / 0/50 |
| **Stage 4 marks** | pass / pass | pass / fail | pass / fail | fail / fail |

- **No episode the contract rejected was restored,** under either predicate.
- **With the original predicate,** 9 contract-held episodes failed physically: seed 1 (2) and seed 3 (7).
  Their presses left the socket 8.9–13.0 mm from home. 7 were not stabilized (rise 1.04–1.37 mm), and in
  2 the forward skill failed again.
- **With the tightened predicate,** seeds 1 and 3 never hold the contract.
  - In 40 and 33 of their episodes the inverse still worked physically, but G is unmet because the socket
    ends outside the tightened home region. In those episodes the press left it 5.7–12.5 mm out.
  - So the tightened predicate also rejects some states the extraction could handle, as its calibration
    rule intended. It takes the smallest displacement at which any trial failed.
- **Seed 2 holds the tightened contract in 39/50,** so G falls to 36, below the mark of 40. I predicted
  it would pass; it does not.

**Fence-free runs** (no pass mark, as in option A)

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|---|
| `extract` refused or failed | 45 | 43 | 35 | 26 |
| Stabilized | 5 | 4 | 11 | 18 |
| Forward skill again | 4 | 6 | 11 | 15 |
| Physically restored | 4 | 3 | 8 | 12 |
| Contract held | 3 / 1 | 3 / 1 | 8 / 4 | 21 / 5 |
| G | 3 / 0 | 3 / 1 | 8 / 1 | 19 / 2 |
| **Overall success** | 3 / 0 | 1 / 0 | 4 / 0 | 11 / 1 |

- The fence-free presses mostly push the peg or the grasp out of place, and the executive then refuses
  `extract`, as in option A: `in_socket` was unmet in 110 of the 149 and `grasped` in 22. In the other 17 the
  press itself failed.
- **Three fence-free episodes held the tightened contract and were not stabilized.**
  - Each rose just over the bound: 1.17, 1.30 and 1.32 mm.
  - Their press reading fell to 0.00–0.07 during the lift.
  - At the handoff, their force (21–28 N) and the hand's offset (7–15 mm) were within the main runs' range,
    so nothing there explains it. The cause is not tested.
  - So the tightened contract is sound for the scripted press and the main runs, but **not for every
    policy**: holding the press at the handoff does not guarantee it lasts through the lift.

**Compared with option A's Stage 4** (current controller, original predicate, other scenes, 9200–9249):

| Main run | Stage 4 G | Here, G with the original predicate |
|---|---|---|
| Seed 0 | 50 | 49 |
| Seed 1 | 13 | 42 |
| Seed 2 | 48 | 48 |
| Seed 3 | 5 | 40 |

The fence-free runs' G went from 4, 1, 3, 4 to 3, 3, 8, 19. The scenes differ, so this is indicative only; the controlled, paired comparison is the diagnostic's. It agrees: the reference controller removes
the extraction failures of seeds 1 and 3.

## 4. The scripted stress test (1,050 trials: 50 scenes × 21 drags)

| Predicate | Contract held | ...physically restored | ...restored (G too) | Rejected | ...of those physically restored | Overall success |
|---|---|---|---|---|---|---|
| original | 849 | 710 (83.6%) | 710 (83.6%) | 201 | 0 | 710 / 1,050 |
| tightened | 554 | **554 (100%)** | 494 (89.2%) | 496 | 156 | 494 / 1,050 |

- **Rejected by both contracts:** the 201 trials whose drag broke `in_socket` (163) or `pressing` (38)
  before `extract`. All of them are 12 mm (57) or 16 mm (144) drags.
- **With the original predicate,** 139 contract-held trials failed because the forward skill could not
  re-insert the peg. Their handoffs were 8.4–11.5 mm from home.
- **With the tightened predicate,** every contract-held trial was physically restored. In 60 of them G
  was unmet: those handoffs were 3.8–5.5 mm out and ended 5.6–6.7 mm out.
- **The press without a drag:** 50/50 held the contract and was restored, under both predicates.

## 5. The verdicts (CONFIRM.md §4)

| Pair | Scripted: sound / coherent | Main runs: sound / coherent | Reference | Sufficient |
|---|---|---|---|---|
| reference + original | 83.6% / 83.6% (849 held) | 94.97% / 94.97% (179 held) | 50/50 | **no** |
| reference + tightened | **100%** / 89.2% (554 held) | **100%** / 94.3% (88 held) | 50/50 | **no** |

The marks are 98% for scripted and 95% for learned episodes, with at least 50 and 20 contract-held
episodes; the reference needs 49 of 50. The tightened pair misses learned coherence by one episode: 84 of
88 were needed, and 83 were restored.

**Predictions** (`CONFIRM.md` §5):

| Prediction | Outcome |
|---|---|
| reference + tightened is sound but not coherent | confirmed |
| reference + original is not sound for scripted episodes | confirmed; learned episodes also fall just below the mark |
| main seeds 0 and 2 pass Stage 4's marks under both predicates | seed 0 yes; **seed 2 fails** with the tightened one (G 36) |
| seeds 1 and 3 pass G with the original predicate and fail it with the tightened one | confirmed; seed 3 also fails stabilization (35) |
| G is rare for fence-free runs | 0–2 with the tightened predicate; with the original, 3, 3, 8 and **19** |

## 6. Option A, consolidated (test scenes 9200–9249; from `../press_reach_train_20261217/A/results.json`)

Current controller, original predicate. These are option A's final numbers, unchanged.

| | Main 0 | Main 1 | Main 2 | Main 3 | Fence-free 0 | Fence-free 1 | Fence-free 2 | Fence-free 3 |
|---|---|---|---|---|---|---|---|---|
| Stop | success | budget | success | success | budget | budget | budget | budget |
| Decisions trained | 325k | 1M | 775k | 550k | 1M | 1M | 1M | 1M |
| Selected checkpoint | 225k | 850k | 600k | 225k | 25k | 25k | 25k | 25k |
| Validation C_exec, selected (pass ≥ 0.9) | 1.00 | 1.00 | 1.00 | 1.00 | 0.10 | 0.10 | 0.30 | 0.40 |
| Stage 3 test: target reached | 50 | 50 | 50 | 50 | 50 | 47 | 47 | 39 |
| Stage 3 test: target + every fence robustly held | 50 | 40 | 48 | 38 | 12 | 4 | 14 | 18 |
| Stage 3 test: median socket shift (mm) | 1.2 | 8.7 | 3.2 | 9.4 | 14.4 | 18.9 | 16.9 | 12.7 |
| Stage 4: target at the press's end | 50 | 50 | 50 | 50 | 50 | 47 | 47 | 41 |
| Stage 4: a fence robustly broken at the press's end | 0 | 0 | 0 | 0 | 1 | 14 | 4 | 0 |
| Stage 4: G robust (pass ≥ 40) | 50 | 13 | 48 | 5 | 4 | 1 | 3 | 4 |
| Stage 4: stabilized (pass ≥ 40) | 50 | 39 | 48 | 38 | 9 | 4 | 8 | 18 |
| Stage 4: G and stabilized | 50 | 13 | 48 | 5 | 3 | 1 | 2 | 4 |
| Stage 4: forward skill again | 50 | 13 | 48 | 3 | 3 | 0 | 3 | 4 |
| Relearned operator: target among its effects | yes | yes | yes | yes | yes | yes | no | no |
| Relearned: G robust (pass ≥ 40) | 50 | 13 | 48 | 5 | 4 | 1 | 0 | 0 |
| Positive-only goal: G+ met while G is not (concealed) | 50 | 13 | 48 | 5 | 4 | 1 | 3 | 4 |
| **Every pass mark** | **PASS** | FAIL | **PASS** | FAIL | no mark | no mark | no mark | no mark |

- **Training:** every run found a valid press within 19,160 decisions; random actions alone had found none in
  1,000 episodes.
- **Fence-free collapse:** fence-free seeds 1–3 collapsed in training to the minimum return, and their
  best checkpoints are their first (25k).
- **Relearned operator, fence-free seeds 2 and 3:** the extractor kept no effect, because `pressing`
  ended uncertain in some rollouts.
- Details are in `../press_reach_train_20261217/REPORT.md`.

## 7. What this means for retraining (no decision taken)

- **The corrected domain has not yet been tested with policies trained under it.**
  - The existing main runs learned with a home fence of 20 mm.
  - Judged by the tightened contract, only seed 0 passes. Its presses stay close to home: median shift
    1.2 mm in option A.
  - The others push it further, with medians of 3.2–9.4 mm, which the old fence allowed.
- **Retraining the main runs would change exactly one thing in training:** the `in_region(socket,home)`
  fence term. Its penalty would start at 8.5 mm instead of 20 mm.
  - The reward formula, the observation, the handoff and the other fences stay as they are.
  - The reference controller acts at `extract`, after the press. It does not touch training, only
    Stage 4.
- **The fence-free runs' training would be the same problem as before.**
  - Neither their reward nor their observation uses `in_region`. The observation holds the press margin,
    the hand's offset, the force and the geometric socket shift.
  - What changes is validation: C_exec uses the fences, so the stops and the selected checkpoint could
    differ.
  - All 40 checkpoints of each fence-free run are kept.
- **What retraining cannot fix:** the residual drift of about 1.2 mm.
  - The fence penalizes only from 8.5 mm (V < 0.5). The contract needs ≤ 5.55 mm (V ≥ 0.8).
  - So a retrained press can still end 4–5.5 mm out and then miss G after the lift.
  - Seed 0, which stays near home, is coherent in 47/49 (96%). A retrained run may or may not do as well.
  - The coherence marks may therefore still be missed by policies that work physically.

## 8. What did not change

- **The Method:** `git diff 63c6e9b` on `core`, `operators` and `predicates` is empty.
- **The frozen files:** every file in `frozen_confirm.json` was checked before each shard ran. That includes
  the diagnostic's, option A's and the controller's.
- **The policies:** the 8 selected checkpoints, with their SHA-256 checked.
- **Tests:** 403 pass.

## 9. Files

- `CONFIRM.md`, `freeze_confirm.py`, `frozen_confirm.json`, `scripts/press_home_confirm.py`: the protocol
  and its freeze, committed in 1a72a34.
- `confirm/shard{0..3}.json`: the 1,450 episodes.
- `confirm/summary.json`: the analysis.
- Logs (local): `logs/confirm_shard*.log`, `logs/confirm_analyze.log`.
