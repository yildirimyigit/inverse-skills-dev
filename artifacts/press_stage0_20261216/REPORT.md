# SocketPress Stage 0: report

2026-12-16. Stage 0 is scripted only: there was no training, and the Method was not changed. The
protocol (`PROTOCOL.md`) was written before any data. It has two amendments, §5b and §5c, both made
on calibration scenes before any evaluation scene was run. The predicate file was frozen (sha256 in
`calibration/frozen.json`) before the evaluation.

## 1. Bottom line

**Stage 0 failed at 3 of its 7 gates: E2, E4 and E7.** As the protocol requires, I report this
before changing anything. Nothing was changed after the evaluation.

**What works:**
- **The premise holds.** Without the left hand, the extraction carries the socket up 147 mm, in
  50 of 50 scenes.
- **The scripted skills and the model are reliable.**
  - The start and the forward skill work in 50 of 50 scenes.
  - The library sequence matches the symbolic model at every step in 50 of 50.
  - The goal is restored in 50 of 50.
  - The left hand never touches the peg or the right arm (0.0 N).
- **Force spikes cannot satisfy `pressing`.** In 0 of 400 spike runs; impacts of 84–92 N score
  0.000.
- **A robustly true `pressing` always leads to a successful extraction:** 147 of 147.
- **The set-point rule is needed.** SocketPeg's re-anchored hold gives 0 of 50.

**What fails:**

| Gate | Result | Cause |
|---|---|---|
| E2 (iv): the forward skill again, after the inverse | 31/50 (needs 49) | The 20 mm reference press loads the socket sideways. The peg tilts 4–6° in the right hand during the lift, and the re-inserted tip sits about 3.5 mm off-axis, right at `in_socket`'s robust edge. |
| E4 (ii): `pressing` stays robustly true during the lift | 34% (needs 98%) | When the peg leaves the socket, the press force drops by 25–40%. The socket still stays down (it rose at most 0.22 mm), but the reading falls below the robust threshold unless the press is 20 mm deep. |
| E7: random exploration finds the reward | 1.5% robust, 31–34% contact (needs 10% and 50%); extraction succeeds in 3 of 6 robust stops (needs 98%) | Random presses are often hard (50–83 N) but land 25–45 mm from the press point, outside the 20 mm zone. The hand often wanders out of `tcp_near`. The 3 failed extractions followed real presses (40–56 N, the socket kept down), but the socket ended 15–20 mm from home. |

**One root cause runs through all three.** A hard top-down press also pushes the socket sideways.
The force threshold had to be high (37 N, see §3), so the reference press is deep (20 mm), and a
deep press drags the socket and tilts the peg.

**Decisions for you are in §7.** My recommendation is a short Stage 0b with fresh evaluation
scenes. No training should start from the current state.

## 2. Gate results (evaluation scenes 6100–6149; E7 on 6200–6249)

| Gate | Criterion (fixed in advance) | Result | |
|---|---|---|---|
| E1 | start as designed ≥ 49/50; forward ≥ 49/50 | 50/50; 50/50 | pass |
| E2 (i) | state as modelled after every step ≥ 49/50 | 50/50 | pass |
| E2 (ii) | goal restored ≥ 49/50 | 50/50 | pass |
| E2 (iii) | left-hand contact < 1 N on peg and right arm, 50/50 | 50/50 (0.00 N) | pass |
| E2 (iv) | forward again from the restored state ≥ 49/50 | **31/50** | **fail** |
| E3 | extraction fails with the left hand at rest ≥ 49/50 | 50/50 (socket carried up 147 mm) | pass |
| E4 (i) | robustly-true handoffs succeed ≥ 98% | 147/147 | pass |
| E4 (ii) | `pressing` robust at every lift step ≥ 98% | **50/147 (34%)** | **fail** |
| E4 (iii) | robust at D_ref ≥ 45/50 | 50/50 | pass |
| E5 | reported only: SocketPeg's re-anchored hold | 0/50 (socket rose 8.7–13 mm) | the set-point rule is needed |
| E6 | no premature `pressing` | 0/400 premature | pass |
| E7 (i) | ≥ 10% robust and ≥ 50% contact, for one step size | 0.01 m: 1.5%, 31%; 0.025 m: 1.5%, 34% | **fail** |
| E7 (ii) | extraction from robust stops ≥ 98% | **3/6** | **fail** |

**E4 by press depth** (50 scenes each; "ok" = extraction succeeded with the socket kept down):

| Depth | Force at the handoff | Force after the lift | `pressing` true / uncertain / false | Extractions ok | Socket rise (max) |
|---|---|---|---|---|---|
| 0–4 mm | 0–20 N | 0–11 N | 0 / 0 / 250 | 0/250 | 1.6–7.7 mm |
| 6 mm | 21–27 N | 13–17 N | 0 / 0 / 50 | 50/50 | 0.8 mm |
| 8 mm | 27–33 N | 19–23 N | 0 / 35 / 15 | 50/50 | 0.2 mm |
| 12 mm | 36–45 N | 27–34 N | 47 / 3 / 0 | 50/50 | 0.2 mm |
| 16 mm | 45–54 N | 36–44 N | 50 / 0 / 0 | 50/50 | 0.0 mm |
| 20 mm | 51–57 N | 45–54 N | 50 / 0 / 0 | 50/50 | 0.0 mm |

`pressing` is **conservative**. It never says true when the extraction would fail. But 65
robustly-false handoffs (6–8 mm, 21–29 N at the handoff) also succeeded.

*Corrected 2026-12-16, after this report was committed (0a04f3c).* The first version had one force
column, labelled "Force at the handoff". It held the force **after** the lift: the evaluation
script records `sustained_n` after the extraction has run. The handoff column above is recovered
exactly from the recorded `pressing` score at the handoff (score = 0.5(1 + tanh((F − 32.74)/6.17)),
unsaturated in every row). No gate used that column, so no gate result changes. The data files are
unchanged. The claim it supported in §5.1 is corrected there.

## 3. What was changed during calibration, and why

These changes were made on calibration scenes 6000–6029 only, before any evaluation. The details are
in PROTOCOL §5b–§5c, and the evidence is in `diagnostics/` and the two `superseded_*` folders, which
are kept unchanged.

1. **The controller is now `pd_ee_target_delta_pos` (§5b).** The old controller let contact rotate
   the hands: the left hand turned 48° and the socket crept 12 mm.
2. **The press point moved from 90 to 120 mm from the peg (§5c).** With both hands pointing straight
   down, the left wrist housing grazed the right wrist in every scene: a 0–0.6 mm gap, and up to
   35 N of contact. At 120 mm the gap is 27–30 mm, and the measured contact is 0.0 N. **The
   top-down hand is kept** (your decision 5).
3. **The plate is now 120 × 360 mm (§5c; it was 120 × 280 mm).** This keeps the statics at about
   17 N, close to the first design's 16 N. **It is a proposal awaiting your approval**, like the
   plate itself.
4. **The forward skill's push-down is slower (§5c).** At the old speed the tip entered 6 mm
   off-axis, and in one scene it jammed. Now the forward succeeds in 30/30 calibration scenes and
   50/50 evaluation scenes.
5. **Extraction success now also requires that the socket rises at most 1 mm (§5c).**
   - A resting left hand under the persistent set-point acts as a stiff stop. With no press at all,
     the socket rose 6–8 mm, the peg slid out, and the socket dropped back home. The end-state
     test called that a success, in 30 of 30 scenes at every depth.
   - The 1 mm bound is what checks your requirement that the pressure stays effective throughout
     the extraction.

**Frozen values** (PROTOCOL §6), applied mechanically by the calibration rules:

| Value | Setting | Why |
|---|---|---|
| Robust force F_rt | 37 N | At the press point about 20 N sufficed in calibration. But 20 mm toward the plate's edge a 29.6 N press still let the socket rise, and the predicate must be safe everywhere in its zone. |
| Window | 3 steps | |
| Zone | 20 mm | |
| D_ref | 20 mm | |
| `above` lateral | 10 mm | |

## 4. Your requirements, one by one

| Requirement | Status |
|---|---|
| The forward and inverse sequences exactly as described | **Yes.** There is no rack, no extra insertion, no peg transport and no left-hand grasp. The planner's plan is `grasp(peg,right) → approach(socket,left) → HOLE[pressing(socket,left)] → extract(peg,right) → withdraw(left)`, the same in all 50 exploration scenes. |
| Downward pressure effective throughout the extraction | **Physically yes:** every robustly-true handoff kept the socket within 0.22 mm. **Not as the predicate reads it:** the force drops 25–40% when the peg leaves the socket (E4 ii, §5.3). |
| Force spikes cannot satisfy `pressing` prematurely | **Yes:** 0/400 (E6). The 3-step window removes impacts of up to 92 N. |
| The handoff gives a reward that random exploration discovers | **No** (E7). See §5.4. The training protocol must not be frozen yet. |
| Calibration scenes separate from evaluation scenes | **Yes.** Calibration used 6000–6029. Evaluation used 6100–6149 and 6200–6249, run only after the freeze. |
| The new environment separate from SocketPeg | **Yes.** The `press_*` modules import nothing from `socket_env`, and no SocketPeg file was changed. The full suite passes (357 tests). |

## 5. Physical findings

**5.1 A resting hand is a stiff stop.**
- Under the persistent set-point, the hand does not need to push to stop the socket from being
  carried away. It needs to push to keep the socket *on the table*.
- On the calibration scenes, presses up to 19.6 N (4 mm deep) let the socket rise 1.2–7.8 mm and
  drop back. From 20.1 N (6 mm) up, it stayed within 1 mm.
- ~~On the evaluation scenes, 6 mm presses gave only 13–17 N and still held. What holds the socket
  is the hand's stiffness, through how far its set-point sits below the surface, as well as its
  preload. So force alone is not a sharp boundary, and `pressing`, which reads force, is
  conservative (§2).~~ *Corrected 2026-12-16 (see the note under the E4 table):* the 13–17 N was
  the force after the lift. At the handoff, the evaluation's 6 mm presses gave 21–27 N and its 4 mm
  presses 13–20 N. So the evaluation agrees with the calibration: at the press point, about 20 N
  separates failure from success. `pressing` is conservative because its threshold (37 N) is set by
  the zone's edge side (§5.2), not because force predicts poorly.

**5.2 How much force is needed depends on where the hand presses.**
- The socket tips about the plate's edge beyond the hand, so a press nearer that edge needs more
  force.
- At the press point (120 mm from the peg), 20 N suffices. 20 mm further out it takes about 30 N;
  20 mm further in, about 17 N.
- Because the zone spans ±20 mm, the robust threshold became 37 N, nearly twice what the press point
  itself needs.

**5.3 A hard press pushes the socket sideways.**
- Pressing straight down with the extended left arm also pushes the plate toward +y, by up to
  11 mm at 20 mm depth.
- The peg, in the right hand, partly holds the socket against this push. When the peg comes out:
  - the socket slips about 1 mm;
  - the hand is dragged with it;
  - the vertical force falls by 25–40% and stays there (`diagnostics/lift_force_trace.py`).
- The same sideways load tilts the peg in the right grasp during the lift: 4–6° after a 20 mm press,
  1.5–3° after a 12 mm press. After a 12 mm press the forward skill re-inserts cleanly in 15/15
  calibration scenes; after 20 mm, in 11/15 (`diagnostics/second_forward_*.json`).

**5.4 Random exploration presses hard, but in the wrong place.**
- On calibration scenes, uniform random actions in the draft interface touched the socket in
  14–16 of 40 episodes.
- The hardest presses (50–83 N) landed 25–45 mm from the press point. That is on the plate, but
  outside the 20 mm zone.
- The fence that breaks is always `tcp_near`: the hand wanders more than 6 cm away
  (`diagnostics/exploration_fences_*.json`).
- Only 27 of the 400 evaluation episodes ever had a reward above −0.9.

## 6. The refused alternative: right arm only vs both arms

The planner refuses the hole {`above(peg,socket)`} in favour of the upstream literal `pressing`. It
does not say which arms that hole's skill would control.

**These are two different problems:**
- **Right arm only.** E3 is exactly the scripted right-arm-only vertical lift, and it fails in
  50/50: the socket is carried up 147 mm. This shows that the straight lift fails. Other right-arm
  strategies, such as working the peg loose, were not tested, so the claim is limited to the
  straight lift.
- **Both arms, learning press and lift together.** Stage 0 shows that this is physically possible:
  a press of 20 N or more plus the lift succeeds. It is a larger learning problem, with a 6-D action,
  contact on two objects, and a longer horizon. It bundles the existing `extract` with the missing
  press. It was not tested. It is the natural "direct" baseline, like the Drawer's.

**So the paper may say:** the planner isolates the smaller missing capability and reuses `extract`.
**It may not say:** the alternative is infeasible.

The correction note in `ASSESSMENT.md` (§0 and §4, dated 2026-12-16) says the same.

## 7. Decisions for you (nothing below has been applied)

**1. Approve the geometry?**
- The press point at 120 mm, and the 120 × 360 mm plate.
- My recommendation: yes. It removes the wrist contact and keeps the top-down hand.

**2. Lower the force threshold through the geometry?**
- The threshold is high because of the zone's edge side (§5.2). Two ways to lower it:
  - (a) a longer plate (about 440 mm), so that no point of the zone is near the edge. The statics
    then give about 12–15 N;
  - (b) move the press point inward and accept a smaller wrist gap.
- Either way the reference press drops to about 12 mm, and with it the drag and the peg tilt (E2 iv
  passed 15/15 at 12 mm on calibration scenes).
- My recommendation: (a). It follows your rule, "widen the base rather than make learning harder".

**3. How should E4 (ii) be treated?** The force drop at peg release is real physics, and it will not
disappear with a lower threshold. Two options:
- (a) Restate the gate physically: the socket stays down throughout. This passes 147/147. It is a
  change of gate after seeing data, so it needs your decision.
- (b) Keep the gate and look for the source of the sideways push. This needs probing, for example
  of the arm's posture and of the table friction. The table friction is one of the frozen SocketPeg
  values.

There is a related risk for the Method:
- After a learned press that stops at about 37–40 N, `extract` would leave `pressing` uncertain,
  while the model predicts it still holds.
- `withdraw` then removes `pressing` anyway.
- But I have not yet checked how the executive treats a frame literal that changes during a library
  action. I would check that before training.
- My recommendation: (a), plus that executive check.

**4. E7: revise the draft interface and the zone before freezing any training protocol?**
- Random presses land 25–45 mm off the press point. Two candidate changes:
  - extend K3 to larger offsets, so that a wider zone is justified, or refused, by data;
  - make lateral motion smaller than vertical in the action interface.
- My recommendation: both. Then E7 must pass before Stage 1.

**5. Run all of this as Stage 0b?**
- Calibrate again on 6000–6029, then evaluate on **fresh** scenes (for example 6300–6349 and
  6400–6449), since 6100–6249 have now been seen.
- The current run stays as it is.
- About 1.5 hours of compute.

## 8. Files

- **Protocol and values:** `PROTOCOL.md`; `calibration/` (K1–K4, `values.json`, `frozen.json`).
- **Gate data:** `evaluation/` (E12, E3, E4, E5, E6, E7, `summary.json`).
- **Diagnostics:** `diagnostics/`, calibration scenes only, with scripts next to their outputs.
- **Kept, superseded:** `superseded_delta_pos_controller/`, `superseded_press_offset_90mm/`.
- **Code** (committed together with this report, so the failed evaluation stays reproducible):
  - `src/inverse_skills/envs/press_{env,primitives,predicates,domain,skill_io}.py`;
  - `scripts/press_stage0_{common,calibrate,evaluate}.py`;
  - `tests/test_press_{env,domain}.py`;
  - one registration line in `src/inverse_skills/envs/__init__.py`.

**To rerun Stage 0** (from the repository root, at the commit that added this report; later
commits change the geometry and the predicate values):
- The scripts never overwrite a result, so first move `calibration/` and `evaluation/` aside.
- Calibration: `PYTHONNOUSERSITE=1 python scripts/press_stage0_calibrate.py --part K1` (and K2, K3,
  K4), then `--summarize`. Then write the values into `press_predicates.py` and record its sha256 in
  `calibration/frozen.json` (PROTOCOL §2, §6).
- Evaluation: `PYTHONNOUSERSITE=1 python scripts/press_stage0_evaluate.py --part E12` (and E3, E4,
  E5, E6, E7; `--seeds 6100-6124` runs a subset), then `--summarize`. The script stops if the
  predicates' sha256 differs from `frozen.json`.
