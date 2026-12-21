# SocketPress reaching handoff: the socket-at-home predicate and the extraction (report)

**Date:** 2026-12-21. **Protocol:** `PROTOCOL.md`, frozen 2026-12-20 before the calibration (`frozen.json`, in
fd08c90). The tightened module and the H1–H4 script were frozen before H1–H4 ran
(`frozen_feasibility.json`, in 460b768). **Nothing was retrained.**

## 1. Summary

| Step | Result | Mark |
|---|---|---|
| Calibration (scenes 9400–9419) | 690 of 1,300 trials valid; extraction failed in **0**; the forward skill, run again, failed in 87, the smallest at 8.81 mm | the rule gives a correction |
| The correction | `in_region(socket,home)`: half-width 20 → **8.5 mm**, temperature 10 → **4.25 mm**. Robustly true up to 5.55 mm, robustly false from 11.45 mm | |
| H1, random drags (9500–9549) | contract held in 89 of 200; restored in **72 of 89 (81%)** | ≥ 98%: **FAIL** |
| H2, the scripted reference (9550–9599) | valid handoff 50/50; restored 50/50 | ≥ 49/50: **PASS** |
| H3, Stages 1–2 again (9600–9629) | the operator, plan, target, fences and handoff conditions are the same symbols | **PASS** |
| H4, option A's learned presses (9650–9674) | where the contract held: seed 0 **23/24**, seed 2 **6/19**; seeds 1 and 3: the contract never held (0/25) | ≥ 95%: **FAIL** |

**Answer to the question: tightening `in_region(socket,home)` alone is not enough.** The tightened
predicate does what a fence should: in H1, every trial whose contract held was physically fine (89/89),
and it rejected every trial that failed physically (10/10). But the same predicate is also in the goal,
and `extract` and `withdraw` move the socket a further 1–5 mm after the contract is checked. A press
that ends inside the contract can then leave the socket outside the goal's robust band. With the
socket moving during the suffix, no choice of the two constants avoids this (§4).

## 2. Calibration (scenes 9400–9419)

1,300 trials: the scripted press, then a lateral drag of the left set-point (0–18 mm, 8 directions), then
the frozen executive's `extract` and `withdraw`, then the forward skill again (`PROTOCOL.md` §3).

- **Valid press state** (target and every fence other than `in_region(socket,home)` robustly held before
  `extract`): 690. The others lost `pressing(socket,left)` (471) or `in_socket(peg)` (139). A drag
  toward 270° never left a valid state, and drags toward 225° and 315° rarely did.
- **The extraction** worked in all 690, from displacements up to 11.4 mm (before `extract`).
- **The forward skill run again** failed in 87, all from end-state displacements of 8.81 mm or more.

| Displacement at the end state (mm) | Extracted | Forward skill again worked |
|---|---|---|
| 0–8 | 510 | 510 |
| 8–9 | 51 | 50 |
| 9–10 | 47 | 41 |
| 10–11 | 41 | 2 |
| 11–14 | 41 | 0 |

**The rule** (`PROTOCOL.md` §4): s_fail = 8.81 mm (the forward skill; seed 9410, 135°, 8 mm drag). So the
half-width is 8.5 mm and the temperature 4.25 mm. The robust bound, 5.55 mm, is above the largest no-drag
displacement, 3.5 mm, so the rule gives "correction".

**Not reproduced:** the scripted drags never broke the extraction itself, but option A's learned presses
did (main seeds 1 and 3; `../press_reach_train_20261217/REPORT.md` §5), at displacements of 5.9 mm and
more. A likely difference is a larger horizontal lead of the left set-point after a learned press (§4).
The Stage 4 records do not keep the lead, so this is not checked.

## 3. Feasibility (fresh scenes; gates fixed in `PROTOCOL.md` §5)

The tightened predicate is bound by `press_reach_home.bound()`. Every other file runs unchanged.
"Restored" means three things: the complete goal is robustly met with the tightened predicate, the
socket rises at most 1 mm in the first lift, and the forward skill works again.

**H1, random drags** (200 trials, 4 per scene; 12.7 minutes)
- 114 valid; the corrected contract held in 89.
- Restored in 72 of those 89 (81%; the gate is 98%). **FAIL.**
- All 17 failures have the same cause: the only unmet literal is `in_region(socket,home)`, uncertain at
  the end (0.53–0.79). In all 17, the socket was 3.0–5.2 mm from home before `extract` and 5.7–8.3 mm at
  the end, and the extraction, the stabilization and the forward skill again all worked.
- Of the 25 valid trials the contract rejected, 10 failed physically. No physically failing trial met the
  contract.

**H2, the scripted reference** (50 scenes): valid handoff 50/50; complete goal 50/50; stabilized 50/50;
forward skill again 50/50. The socket is 0.2–2.2 mm from home before `extract` and 0.8–3.5 mm at the
end (`in_region` at least 0.91). The positive-only goal misses the failure in all 50; the library alone
has no plan. **PASS.**

**H3, Stages 1 and 2 with the tightened predicate** (20 demonstrations, 10 planning scenes): **PASS.**
- Operator, extracted with min_max: preconditions `above`, `grasped`, `in_region`, ¬`in_socket`,
  ¬`pressing`, ¬`tcp_near`; effects +`in_socket`, ¬`above`, ¬`grasped`.
- Plan: `grasp → approach → HOLE[pressing(socket,left)] → extract → withdraw`.
- Target: +`pressing(socket,left)`.
- Fences: `grasped`, `in_region`, `in_socket`, `tcp_near`, with none negative.
- Every one of these is the same as option A's.

**H4, option A's learned presses** (the four main runs' selected checkpoints, 25 scenes each): **FAIL.**

| Main seed | Contract held at the press's end | Restored where held | What failed |
|---|---|---|---|
| 0 | 24/25 | 23/24 | 9659: 5.6 mm before `extract`, 9.4 mm at the end |
| 1 | 0/25 | — | `in_region` not held in all 25 (shift during the press 6.7–18.0 mm) |
| 2 | 19/25 | **6/19** | all 13: `in_region` uncertain at the end; 1.4–5.3 mm before `extract`, 5.6–7.1 mm at the end |
| 3 | 0/25 | — | `in_region` not held in all 25; `in_socket` also not held in 9 |

- The tightened contract rejects every press of seeds 1 and 3, the two runs whose presses broke the
  extraction in option A.
- Seed 2's failures are H1's: the socket moves on after the contract is checked.
- The observation the policies see contains only the `pressing` score, from SocketPress's own registry,
  so binding the tightened predicate does not change what the policies see.

## 4. Why: the socket moves during `extract` and `withdraw`

`scripts/press_home_drift.py` reads the saved records (`feasibility/drift.json`). It was written after
H1–H4 ran and is descriptive only.

The horizontal lead below is the left set-point's lead when `extract` starts. The drift is how far the
socket moves horizontally during `extract` and `withdraw`. The data are 804 valid, extracted trials from
the calibration and H1.

| Horizontal lead | Trials | Drift, median | Drift, max | Direction of the drift relative to the lead (median cosine) |
|---|---|---|---|---|
| 3–6 mm | 516 | 1.2 mm | 2.7 mm | −0.73 (mostly opposite) |
| 6–10 mm | 209 | 1.9 mm | 3.3 mm | 0.48 |
| 10–15 mm | 79 | 3.3 mm | 4.5 mm | 0.82 (along the lead) |

The correlation between lead and drift is 0.85.
- **Why the socket keeps moving:** the domain rule "an arm keeps its last target" keeps the left hand's
  set-point. A horizontal lead left by the press therefore goes on pushing the socket while the right
  hand lifts the peg.
- **What it means symbolically:** the model says `extract` and `withdraw` preserve
  `in_region(socket,home)`; physically they move the socket by up to about 5 mm. With the 20 mm
  predicate that was hidden; at 8.5 mm it is not.
- **No choice of the two constants fixes it.** A contract held at displacement R can end at R plus the
  drift. So "contract held ⇒ goal robustly met" would need the drift to be zero.
  - The physics alone would allow R up to about 4 mm: 8.8 mm minus a drift of up to about 5 mm.
  - But the goal would still fail for presses that end near R.
- **Not tested:** whether the drift happens during `extract` or during `withdraw`. The records keep the
  state before `extract` and at the end only.

## 5. What this means

- The correction makes the fence sound for the physics in H1 (89/89), and it would have rejected every
  extraction failure in option A.
- It does not make the goal follow from the contract, because the suffix itself moves the socket.
- Restoration was not weakened. The 17 H1 trials and the 13 seed-2 scenes count as failures, although
  physically they worked.

**Options** (none started; each needs your approval):
1. **Find and remove the drift first (my recommendation).** It needs two steps:
   - **A short diagnostic on the calibration scenes 9400–9419:** about 20 minutes, scripted only, no
     gate. It would find whether the drift happens in `extract` or `withdraw`, and whether it goes away
     when the left set-point's horizontal lead is cleared as the press hands over (the vertical press is
     kept).
   - **If it does:** the rule "an arm keeps its last target" changes to "an arm keeps its last vertical
     target; the horizontal lead is cleared when a skill ends". That is a domain change to the rule you
     approved, not a Method change. It would be frozen with the tightened predicate and rerun as H1–H4
     on fresh scenes, before any retraining.
2. **Retrain now with the tightened predicate and report the gap.** The fence penalty would start at
   8.5 mm instead of 20 mm. Some presses would still fail the goal after meeting the contract: 17 of 89
   in H1.
3. **Stop here.** Keep option A as it is and report the mismatch as a limit of this domain.

## 6. What did not change

- The frozen Method: `git diff 63c6e9b` on `core`, `operators` and `predicates` is empty.
- The library, the skills, the executive, every other predicate, and `press_reach.py`.
- Option A's files: its `frozen.json` hashes match. Its results and SocketPress's and SocketPeg's are
  untouched.
- The restoration criteria.
- 399 tests pass, 8 of them new (`tests/test_press_reach_home.py`).

## 7. Files

- `PROTOCOL.md`, `frozen.json`, `freeze_calibration.py`: the calibration's freeze (fd08c90).
- `calibration/shard{0..3}.json` and `calibration/values.json`: the calibration (d795ca7).
- `frozen_feasibility.json` and `freeze_feasibility.py`: the H1–H4 freeze (460b768).
- `src/inverse_skills/envs/press_reach_home.py`, `tests/test_press_reach_home.py`,
  `scripts/press_home_feasibility.py`: also in 460b768.
- `feasibility/h1.json`, `h2.json`, `h3/`, `h4_with_fences_seed{0..3}.json`: H1–H4.
- `feasibility/drift.json` and `scripts/press_home_drift.py`: §4.
- Logs (local, not committed): `logs/`.
