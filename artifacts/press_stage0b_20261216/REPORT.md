# SocketPress Stage 0b: report

2026-12-16. Stage 0b is scripted only: there was no training, and the Method was not changed.

- `PROTOCOL.md` was written before any Stage 0b data.
- The calibrated values were frozen before any evaluation scene was run: the sha256 of
  `press_predicates.py` and `press_skill_io.py` are in `calibration/frozen.json`.
- The evaluation used fresh scenes: 6300–6349, and 6400–6449 for E7.
- Stage 0 is committed as recorded (0a04f3c). The one change to it is a dated correction to its
  report (§7 below).

## 1. Bottom line

**Stage 0b failed 2 of its gates: E2 (i) and E7.** Both were flagged in PROTOCOL §6 before the
evaluation was run. Nothing was changed after the evaluation.

**Stage 0's three failures are resolved or explained:**
- **The forward skill works again after the inverse: 50/50** (E2 iv; Stage 0: 31/50). The longer
  plate lowered the force needed. The reference press is now 8 mm instead of 20 mm, and the socket
  shifts at most 3.3 mm instead of 10.7 mm.
- **The press holds the socket down throughout the extraction** (E4 ii, restated physically, as you
  decided). Every robustly-true handoff stayed down: 255/255.
- **The executive handles a `pressing` that changes during `extract`.**
  - It completed the plan in 50/50 scenes (E8), and the socket stayed down in 50/50.
  - It reported `pressing` as uncertain after `extract` in 14 of them, and nothing stopped.
  - The model-vs-world inconsistency is real, and it is now measured (§4).

**What fails:**

| Gate | Result | Cause |
|---|---|---|
| E2 (i): the measured state matches the model after every step | 38/50 (needs 49) | The only difference: `pressing` is uncertain after `extract` in 12 scenes. The model's frame assumption ("extract leaves pressing as it was") holds for the physics, but not for the force reading (§4). |
| E7: random exploration finds the target with a valid contract | 2% (needs 10%); contact 10.5% (needs 50%) | The 8 mm lead that bounds the press also bounds how far the hand moves per step. From a hover 30 mm up, random actions rarely reach the plate. Predicted from K5 before the evaluation. |

**No training should start yet.** E7 must pass first, and E2 (i) needs your modelling decision. The
decisions are in §8. On calibration scenes, lowering the approach's hover to 5 mm, with the lead
unchanged, brings exploration to 25% with a valid contract and 70% contact (§5).

## 2. Gate results (scenes 6300–6349; E7 on 6400–6449)

"Restored" is the symbolic outcome: the peg robustly out and held, the socket robustly home.
"Stabilized" is the physical one: the socket rose at most 1 mm during the lift. They are counted
separately, as you asked.

| Gate | Criterion (fixed in advance) | Result | |
|---|---|---|---|
| E1 | start ≥ 49/50; forward ≥ 49/50 | 50/50; 50/50 | pass |
| E2 (i) | state as modelled after every step, no uncertain literal, ≥ 49/50 | **38/50**: all 12 failures are `pressing` uncertain after `extract` | **fail** |
| E2 (ii) | restored ≥ 49/50 | 50/50 | pass |
| E2 (iii) | left-arm contact < 1 N on the peg and the right arm, 50/50 | 50/50 | pass |
| E2 (iv) | forward again ≥ 49/50 | 50/50 | pass |
| E2 (v) | stabilized ≥ 49/50 | 50/50 (rise at most 0.01 mm) | pass |
| E3 (i) | hand at rest: the socket rises > 1 mm in ≥ 49/50 | 50/50 (carried up 147 mm; not restored 50/50) | pass |
| E3 (ii) | hand touching, no press: the socket rises > 1 mm in ≥ 49/50 | 50/50 (2.3–4.2 mm), **yet restored in 50/50** | pass |
| E4 (i) | robustly-true handoffs restored ≥ 98% | 255/255 | pass |
| E4 (ii) | robustly-true handoffs stabilized ≥ 98% | 255/255 | pass |
| E4 (iii) | robust at D_ref ≥ 45/50 | 50/50 | pass |
| E5 | reported only: SocketPeg's re-anchored hold | restored 50/50, **stabilized 0/50** (rose 2.8–4.8 mm) | the set-point rule is needed |
| E6 | no premature `pressing` | 0/400 | pass |
| E7 (i) | ≥ 10% target with every fence held, and ≥ 50% contact | **2.0%; 10.5%** | **fail** |
| E7 (ii) | from those stops: restored and stabilized ≥ 98% each | 4/4 and 4/4 | (pass) |
| E8 (i) | the executive completes the plan, goal robustly met, ≥ 49/50 | 50/50, every step at the first attempt | pass |
| E8 (ii) | stabilized ≥ 49/50 | 50/50 | pass |

**E4 by press depth** (50 scenes each). The handoff force is now recorded before the lift.

| Depth | Force at the handoff | `pressing` true / uncertain / false | Restored | Stabilized | Rise (max) |
|---|---|---|---|---|---|
| 0 mm | 0 N | 0 / 0 / 50 | 50 | **0** | 4.2 mm |
| 1–2 mm | 2–10 N | 0 / 0 / 100 | 100 | **0** | 2.6 mm |
| 3 mm | 9–16 N | 0 / 2 / 48 | 50 | 4 | 1.2 mm |
| 4 mm | 13–21 N | 5 / 38 / 7 | 50 | 50 | 0.9 mm |
| 6 mm | 20–27 N | 50 / 0 / 0 | 50 | 50 | 0.2 mm |
| 8 mm (D_ref) | 24–34 N | 50 / 0 / 0 | 50 | 50 | 0.0 mm |
| 12–20 mm | 35–64 N | 150 / 0 / 0 | 150 | 150 | 0.0 mm |

- `pressing` is safe: it was never robustly true when the socket rose.
- It is less conservative than in Stage 0: of the 205 robustly-false handoffs, 11 were stabilized
  (Stage 0: 65 of 315).
- **The symbolic outcome alone cannot see the press.** Every handoff, even with no press at all, is
  "restored": the socket rises a few mm and drops back home.

## 3. What calibration set, and why

Calibration ran on scenes 6000–6029 only (K1–K6, PROTOCOL §2). The rules were applied by the script.

| Value | Stage 0b | Stage 0 | Why |
|---|---|---|---|
| Plate | 120 × 440 mm, 0.4 kg | 120 × 360 mm, 0.4 kg | Your decision 2. The statics predict about 12 N at the press point; K2 found about 14–15 N. |
| Zone | 20 mm | 20 mm | Rule 5. 30 and 40 mm are refused: 30 mm inward, the left arm touched the right arm (14.7 N). |
| F_rt (robustly true) | 19.5 N | 37.0 N | Rules 1–3. The worst failure inside the zone was 15.6 N, 20 mm toward the plate's edge. |
| Window | 3 steps | 3 | Impacts read 88 N over 1 step and 0 N over 3. |
| D_ref (reference press) | 8 mm | 20 mm | Rule 6. |
| Interface lead | 8 mm | 20 mm | Rule 8: the interface cannot press harder than the reference press. |
| Interface steps | 5 mm lateral, 25 mm vertical | 10 or 25 mm on all axes | Rule 9, by its fallback (no candidate reached 20%). |
| `above` lateral | 10 mm | 10 mm | Rule 7. |

**The investigation of a wider zone (your decision 4; K3, 10 scenes × 13 offsets × 4 depths):**
- **Along ±x, up to 40 mm:** a press works at the same force as at the press point (about 15 N),
  with no contact.
- **Toward the plate's edge:** the force needed grows, to about 21 N at 30 mm and about 29 N at
  40 mm.
- **Inward:** 30 mm touches the right arm.

So a zone wider along x than along y would be physically justified. The round zone of rule 5 cannot
express that, and it stays at 20 mm. With a lower hover (§5), the zone was not what limited
exploration.

**The need for stabilization survives the new plate** (your decision 2):
- With no hand, the extraction carries the socket up 147 mm (E3 i).
- With the hand touching but not pressing, the socket rises 2.3–4.2 mm (E3 ii).
- The weight (3.9 N) is still below the clip's grip (about 9.5 N), because the mass was kept at
  0.4 kg.

## 4. The executive and `pressing` during `extract` (your decision 3)

**How the executive handles it** (read from the code, PROTOCOL §4, then run):
- **Before a step:** it checks the step's preconditions once, at the start. `extract` needs
  `pressing` robustly true then, and it always was (K6 30/30, E8 50/50).
- **During a step:** nothing is checked.
- **After a step:** only the step's own effects are checked (`above` true, `in_socket` false).
- **The monitor** compares the predicted Boolean state with the measured one and reports a
  divergence. It does not stop the plan.
- **What follows `extract`:** `withdraw(left)` needs only `tcp_near`, and the goal needs `pressing`
  false. Nothing after `extract` needs `pressing` true.

**What happened** (E8, 50 fresh scenes, the planner's plan with a scripted straight-down press in the
hole):
- The plan completed with the goal robustly met in 50/50, every step at its first attempt.
- The press stopped at 24–36 N after 13–15 hole steps, and the socket stayed down in 50/50.
- After `extract`, `pressing` read robustly true in 36 scenes and **uncertain in 14**. Its scores
  never fell below 0.5, so the monitor reported **no divergence**, and the executive listed
  `pressing` as uncertain in those 14.
- The forward skill worked again in 50/50.

**The model and the world disagree in two places. Both are measured, and neither is ignored:**

1. **The force reading during and after `extract`.**
   - During the lift, the press force at its lowest step falls to 40–55% of the handoff value. After
     the lift it recovers only to 65–77%.
   - The socket does not move: in the 12 E2 scenes where `pressing` ended uncertain, the rise was
     0.00–0.01 mm and the tilt 0°.
   - So the physics agrees with the model (the socket stays pressed down). The predicate's reading
     does not: after `extract`, `pressing` is a statement about a force that has changed.
   - This is what fails E2 (i), in 12/50 scenes, at the reference press. After a learned-style
     press that stops at the first robust step, it is 14/50 (E8).
   - Deeper presses keep the reading robust: after 12 mm and deeper, 150/150 (E4).
2. **A transient lift.**
   - The executive's symbolic checks see only where the socket ends, never whether it rose on the
     way. A hand that touched without pressing let the socket rise 2–4 mm and drop back, and every
     symbolic check still passed (E3 ii, E5).
   - Only the separately reported 1 mm criterion catches this. In the pressed cases it never fired
     (E2 v 50/50, E4 ii 255/255, E8 ii 50/50).

The options for (1) are in §8.

## 5. Random exploration (E7), and what would fix it

**What E7 found (200 episodes, 40 steps each, uniform random actions):**
- The hand touched the socket in 10.5% of episodes.
- In 4 of 200 (2%) `pressing` became robust, every time with every fence held. All 4 extractions
  were restored and stabilized.
- The reward rose above −0.9 in only 8 episodes.

**Why.** Rule 8 set the lead to 8 mm, so that the interface can never press harder than the
reference press. But the lead also limits how far the set-point moves per step. The hand starts
30 mm above the plate. A zero-mean random walk of at most ±8 mm per step rarely carries it down 30 mm
and then keeps it pressed for the 3 steps the window needs.

**The diagnostic, after the evaluation and on calibration scenes only**
(`diagnostics/exploration_remedies.py`). It repeats K5 with the same random draws, lateral step
5 mm, and with the settings patched in its own process only:

| Lead | Hover | Contact | Target with a valid contract | Extractions from those stops | Force at the stop | Largest socket shift |
|---|---|---|---|---|---|---|
| 8 mm (frozen) | 30 mm (library) | 12.5% | 6.7% | 8/8 | 29–34 N | 5.7 mm |
| 12 mm | 30 mm | 31.7% | 10.0% | 12/12 | 25–46 N | 7.9 mm |
| 20 mm | 30 mm | 43.3% | 19.2% | 22 of 23 restored | 26–69 N | 14.2 mm |
| 8 mm | 10 mm | 49.2% | 16.7% | 20/20 | 23–36 N | 7.0 mm |
| 10 mm | 10 mm | 58.3% | 26.7% | 32/32 | 21–43 N | 9.2 mm |
| 12 mm | 10 mm | 61.7% | 30.0% | 36/36 | 27–47 N | 12.1 mm |
| **8 mm (frozen)** | **5 mm** | **70.0%** | **25.0%** | **30/30** | **24–35 N** | **6.9 mm** |

- **The hover matters most.** Lowering the approach's hover raises both rates at the same lead, with
  no extra force or drag.
  - At 10 mm: 16.7%, but contact is 49.2%, just under E7's 50% bar.
  - At 5 mm: 25% with 70% contact. No fence broke at any step of any episode, and all 120 handoffs
    were valid.
- **A larger lead helps too, at a price.**
  - At 10 mm (with a 10 mm hover) it reaches 26.7%, with shifts up to 9.2 mm.
  - At 12 mm it reaches 30%, but presses reach 47 N and the socket shifts up to 12.1 mm. Robust
    `home` allows 13.1 mm, so the margin is thin.
- **Stage 0's 20 mm lead** reaches 19%, but drags the socket up to 14 mm and loses `home` once. That
  is Stage 0's failure again.
- In every setting, `above` was robust after every extraction from a stop, so the drag never left
  the peg's tip outside it.
- The last two rows (lead 10 with hover 10, and lead 8 with hover 5) were run after a first draft of
  this report. With lead 8 and hover 10, contact sat at 49.2%, just under E7's 50% bar, and lead 12
  left a thin margin on `home`. Neither cleared everything with margin. Both runs are kept.

## 6. Your requirements, one by one

| Requirement | Status |
|---|---|
| Commit Stage 0 first, keep its failed evaluation reproducible | **Done:** 0a04f3c, with rerun instructions in its report. |
| 120 mm press point; plate about 440 mm; the need for stabilization kept | **Yes:** 440 mm, 0.4 kg; E3 (i) and (ii) pass. |
| E4 restated physically, after checking the executive; inconsistencies not ignored | **Yes:** E4 (ii) 255/255; the executive checked by reading (PROTOCOL §4) and running (K6, E8); both inconsistencies measured (§4). E2 (i) was not relaxed, and it fails on the first one. |
| A physically justified wider zone; lateral actions smaller than vertical | **Investigated:** the round zone stays at 20 mm (inward contact); an x-wide zone would be justified (§3). The lateral step is now 5 mm against 25 mm vertical. |
| Criteria frozen before the fresh scenes | **Yes:** PROTOCOL §2–§3 before any data, §6 and `frozen.json` before the evaluation. |
| Keep the repeat forward in E2 | **Yes:** 50/50. |
| The 1 mm criterion apart from symbolic restoration | **Yes:** in every gate. They differ exactly where it matters (E3 ii, E5). |
| Exploration finds the target **and** a valid contract | **No** (E7, 2%). Every stop found had a valid contract. On calibration scenes, a 5 mm hover reaches 25% (§5). |
| A short video of the scripted forward and inverse | **Yes:** `video/socketpress_scripted_seed6300.mp4` (17 s). The filmed run matches E2's record of that scene. |
| No training; Method frozen; earlier results kept; real robot postponed | **Yes.** No SocketPeg file changed. |

## 7. A correction to Stage 0's report

Stage 0's E4 table labelled the force after the lift as "Force at the handoff" (its script recorded
it after the extraction). The true handoff forces, recovered exactly from the recorded scores, are
about 30–50% higher.

This overturns one claim of Stage 0's §5.1, that force alone is not a sharp boundary. In fact the
evaluation agreed with the calibration (about 20 N on that plate). No Stage 0 gate used the column.

The correction is a dated note in `press_stage0_20261216/REPORT.md` §2 and §5.1. The data files are
unchanged. Stage 0b's scripts record the force before the lift.

## 8. Decisions for you (nothing below has been applied)

**1. `pressing` after `extract` (E2 i). How should the model treat it?**
- (a) Keep the domain model unchanged. Restate E2 (i) to leave out this one literal after this one
  step, and report the mismatch as a measured limitation. The executive already lists it as
  uncertain, and no later step depends on it.
- (b) Declare that the peg leaving the socket makes `pressing` unreliable: a `Disturbance`, which
  the planner supports. A symbolic check (`symbolic/pressing_disturbance_check.json`) shows the
  same plan, target and fences, with one collateral literal. But the measured score after
  `extract` stayed at or above 0.64 in every run, so the monitor would then report a divergence in
  nearly every run.
- (c) Deepen the reference press to 12 mm. The scripted check would then pass (E4: robust after
  `extract` in 150/150 from 12 mm). This is cosmetic: a learned press stops at the first robust
  step, and it would still end uncertain in about 28% of runs (E8).
- My recommendation: (a). The mismatch is in the reading, not in the physics, and stating it is
  more honest than hiding it in the model.

**2. Fix exploration before any training protocol (E7).** Two candidates, both from §5:
- (a) **Lower `approach(socket,left)`'s hover from 30 to 5 mm, and keep the 8 mm lead.**
  - One change, to a library skill. Rule 8's force bound stays as it is.
  - On calibration scenes: 25% with a valid contract and 70% contact, presses of at most 35 N, and
    shifts of at most 6.9 mm.
- (b) **A hover of 10 mm and a lead of 10 mm.**
  - Two changes; the lead then exceeds the reference press.
  - On calibration scenes: 26.7% and 58% contact, presses up to 43 N, shifts up to 9.2 mm.
- **The trade-off.** The closer the hover, the less the skill has to learn: from 5 mm it is "press
  firmly enough, in the zone, and hold". That fits your "keep the learning problem simple", but the
  paper should say so.
- My recommendation: (a).

**3. An x-wide zone?** The data would justify it, but with a lower hover the zone did not limit
exploration: every stop had a valid contract. My recommendation: no, to keep the predicate simple.

**4. Then a short Stage 0c,** on fresh scenes (6500+), covering only what changes:
- K5 and E7 with the new hover and lead;
- E2 and E8 again, since the handoff changes;
- the same gates as here, frozen beforehand.

About 40 minutes of compute. Training (Stage 1 onward) waits for it.

## 9. Files

- **Protocol and values:** `PROTOCOL.md`; `calibration/` (K1–K6, `values.json`, `interface.json`,
  `executive.json`, `frozen.json`).
- **Gate data:** `evaluation/` (E12, E3, E4, E5, E6, E7, E8, `summary.json`).
- **After the evaluation, calibration scenes only:** `diagnostics/exploration_remedies.py` and its
  outputs.
- **Symbolic, no simulation:** `symbolic/pressing_disturbance_check.{py,json}`.
- **Video:** `video/README.md` (the video itself stays local, identified by its checksum).
- **Code:**
  - `src/inverse_skills/envs/press_env.py`: the plate;
  - `press_skill_io.py`: the per-axis steps and the lead;
  - `press_predicates.py`: the values;
  - `press_executive.py`: new;
  - `scripts/press_stage0b_{common,calibrate,evaluate,video}.py`;
  - `tests/test_press_executive.py`.
- **To rerun:** the commands are at the top of each script. The scripts never overwrite a result,
  and the evaluation stops if either frozen file has changed.
