# SocketPress Stage 0: protocol

Written on 2026-12-16, before any calibration or evaluation run. The pilot (two calibration scenes,
6000–6001) was only used to debug the code.

Stage 0 is scripted only. There is no learning and no training protocol, and the Method is
unchanged.

The scenario is the one approved on 2026-12-16 (`artifacts/press_assessment_20261214/ASSESSMENT.md`):

| Skill | Sequence |
|---|---|
| Forward | the right hand holds the peg above the socket → insert → open → rise |
| Inverse | grasp(peg,right) → approach(socket,left) → [the press] → extract(peg,right) → withdraw(left) |

There is no rack, no other insertion, no transport of the peg, and the left hand never grasps.

The code is in new modules, separate from SocketPeg-v1:
- `press_env.py` (SocketPress-v1);
- `press_primitives.py`;
- `press_predicates.py`;
- `press_domain.py`;
- `press_skill_io.py` (a draft).

## 0. The base plate (a proposal, awaiting approval)

On SocketPeg-v1's 60 × 60 mm socket a top-down press does not fit:
- the hand's body reaches past the peg's axis and hits the peg and the right hand;
- tilted hands touch the peg, or drag the socket sideways by 6–11 mm.

The evidence is in the scratch probes listed in §5.

Stage 0 therefore runs on the proposed socket:
- the same walls, hole, clip and mass (0.4 kg);
- on a 120 × 280 mm base plate, 10 mm thick;
- the left hand presses top-down on the plate, 90 mm from the peg's axis.

*Amended in §5c: the press point moved to 120 mm from the peg's axis, and the plate to 120 × 360 mm.*

Under decision 1 this is a proposal. Training waits for approval of it.

## 1. Scenes

| Use | Seeds |
|---|---|
| Calibration: sets the predicate values and the reference press | 6000–6029 |
| Evaluation: the gates below; never used to set any value | 6100–6149 |
| Random exploration (E7) | 6200–6249 |

## 2. Calibration (scenes 6000–6029) and the rules that turn it into values

**Runs:**
- **K1, the full scripted sequence.** Run with a 12 mm press. Measures the socket's shift and tilt
  after each step, left-hand contact with the peg and the right arm, and the tip's offset from the
  socket's axis at the start and after the extraction.
- **K2, a press-depth sweep at the press point.** Depths 0, 1, 2, 3, 4, 6, 8 and 12 mm below the
  touch point (16 and 20 mm added in §5c). For each, the sustained force at the handoff and the
  extraction's outcome.
- **K3, a press-point sweep (scenes 6000–6009).** Offsets of 10 and 20 mm toward and away from the
  plate's edge (±y), and 20 mm along ±x. Depths 3, 5 and 8 mm. Measures the outcome and the
  left-hand contacts.
- **K4, the spike battery.** From the hover, the left set-point descends 10 or 25 mm per step until
  touching. Then one of four patterns follows:
  - (a) the set-point is put at the touch point, so there is no press;
  - (b) the set-point rises 20 mm;
  - (c) a light press, 2 mm below the touch point;
  - (d) five bounces of 25 mm down and up.
  
  The step means and the end-of-step force are logged for 12 steps.

An extraction **succeeds** when the peg is robustly out of the socket, the socket is robustly home,
and the right hand still holds the peg. *Amended in §5c: and the socket never rises more than 1 mm
during the lift.*

**Rules** (fixed now; applied mechanically):
1. **F_fail** = the largest sustained force (window 1) at the handoff among failed K2 and K3
   extractions.
2. **W** (`PRESS_WINDOW`) = the smallest window in {1, 2, 3, 4} for which no step of K4 patterns
   (a), (b) and (d) reads a sustained force above 0.8 × F_fail. If none does, W = 4.
3. **F_rt**, the force at which `pressing` is robustly true, = 1.25 × max(F_fail, the largest
   sustained force with W in K4 (a), (b), (d)).
4. **Temperature and threshold.** `_PRESS_FORCE_TEMP` = F_rt / 6, and `_PRESS_FORCE` = F_rt − 0.693 ×
   `_PRESS_FORCE_TEMP`. So the score is 0.8 at F_rt, and robustly false at or below 0.77 × F_rt.
5. **The zone.** `_PRESS_ZONE` = 20 mm if the left hand touched neither the peg nor the right arm at
   any K3 offset, otherwise 10 mm. `_PRESS_ZONE_TEMP` = `_PRESS_ZONE` / 4.
   - If F_rt is above 40 N with a 20 mm zone, the zone becomes 10 mm and F_fail is taken from the
     press point and the 10 mm offsets only.
6. **The reference press D_ref** (the scripted press used in E2, E3 and E5) = the smallest K2 depth
   at which every calibration scene's sustained force is at least 1.25 × F_rt.
7. **`above`.** `_ABOVE_LATERAL` = max(10 mm, 1.5 × the largest tip-to-axis offset in K1 + 0.693 ×
   3 mm), rounded up to the next mm.

The resulting values are written into `press_predicates.py`. The file's sha256 is then recorded in
§6 **before** any evaluation scene is run.

## 3. Evaluation gates (scenes 6100–6149 and 6200–6249)

All criteria were fixed before any data. "Robust" uses the Method's thresholds: true at a score ≥
0.8, false at ≤ 0.2.

| Part | What is run | Gate |
|---|---|---|
| E1 start and forward | Reset, then the forward skill. | The start robustly satisfies the forward precondition as designed (`grasped`, `above`, `home` true; `in_socket`, `pressing`, `tcp_near` false) in ≥ 49/50. After the forward, `in_socket` and `home` are robustly true and the other four robustly false in ≥ 49/50. |
| E2 library and model | Continue with grasp → approach → scripted press (D_ref) → extract → withdraw, then the forward skill again from the restored state. | (i) After every step the measured robust state equals the model's prediction, with no uncertain literal, in ≥ 49/50. (ii) The final state robustly satisfies the goal (= the forward precondition) in ≥ 49/50. (iii) The left hand's contact force on the peg and on the right arm stays below 1 N throughout, in 50/50. (iv) The forward skill again succeeds from the restored state in ≥ 49/50. |
| E3 the premise | Grasp, then extract with the left hand at rest. | The extraction fails (the socket comes up, or leaves home, or the peg stays in) in ≥ 49/50. |
| E4 does `pressing` predict extraction? | Each scene × depths 0, 1, 2, 3, 4, 6, 8, 12, 16 and 20 mm (500 handoffs; 16 and 20 added in §5c). Each is classified robustly true, uncertain or robustly false at the handoff, then extracted. | (i) Of the robustly-true handoffs, ≥ 98% succeed. (ii) In those successes, `pressing` stays robustly true at every step of the extraction, in ≥ 98%. (iii) At D_ref, ≥ 45/50 handoffs are robustly true. The robustly-false and uncertain outcomes are reported, with no gate. |
| E5 the hold rule | D_ref press, then extract with the left arm re-anchored to its measured position at the start of the extraction (SocketPeg-v1's rule). | Reported only: is the set-point rule needed? |
| E6 the spike battery | K4's patterns on the evaluation scenes. | No step reads `pressing` robustly true unless the hand's settled force (the end-of-step force 10 steps after the pattern) is itself at least F_rt. In other words, no premature satisfaction. |
| E7 random exploration | From the handoff (grasp + approach), 4 episodes per scene of 40 steps with uniform random actions in the draft interface. Both step sizes, 0.025 and 0.01 m per unit, are run. Rewards use `hole_reward` with the planner's hole spec. | (i) Discoverable: for at least one step size, `pressing` robustly holds at some step in ≥ 10% of episodes, and the hand touches the socket in ≥ 50%. If both step sizes pass, 0.025 (SocketPeg's) is preferred. (ii) No premature satisfaction: every episode that reaches a robust press is stopped at its first robust step, as the executive does, and the extraction is run from there. ≥ 98% of these succeed. |

If any gate fails, Stage 0 is reported as failed at that gate, before anything is changed.

## 4. What Stage 0 does not do

- No training.
- No choice of the observation.
- No frozen training protocol.
- No real-robot work.

## 5. Evidence for §0 (scratch probes on SocketPeg-v1; not results)

All in `artifacts/press_assessment_20261214/scratch/`:
- `press_tilt_probe.*`: the wall-top press at 45°, with tipping and drag;
- `press_shift_trace.*`: the drag is caused by the press;
- `orientation_probe.*`: top-down, 30° and 45° hands on the 60 mm socket.

The orientation probe is copied there after this protocol is written.

## 5b. Change made during calibration (calibration scenes only, before any evaluation scene)

**The arm controller: `pd_ee_delta_pos` → `pd_ee_target_delta_pos`.**

`pd_ee_delta_pos` starts each step's target from the hand's current pose, orientation included, so
contact torques rotate the hand step by step. The first calibration run showed this:
- **The left hand drifted.** A 12 mm press rotated it 48° in 100 steps, and the socket crept 12 mm
  sideways (scenes 6000 and 6005).
- **The right hand rotated while inserting.** The peg jammed at the pads and fell over (scene 6027,
  the one K1 failure).

`pd_ee_target_delta_pos` keeps the controller's target pose between steps:
- the orientation stays where the reset put it (straight down);
- the position target *is* the persistent set-point of the approved rule.

**With it, on the same scenes:**
- the left hand stays within 1° of vertical through a 100-step 12 mm press;
- the socket shifts once as the press loads (0.5 mm at 4 mm depth, 4–5 mm at 12 mm) and then stays;
- scene 6027's insertion succeeds.

The motions' speed limit (the target at most 10 cm ahead of the hand per axis) is unchanged.

The first run is kept, unchanged, in `superseded_delta_pos_controller/`:
- K1 complete;
- K2–K4 stopped part-way;
- the two diagnostic scripts.

The calibration below is rerun from scratch under the new controller. The rules in §2 are
unchanged.

## 5c. Second set of changes during calibration (calibration scenes only, before any evaluation scene)

The calibration under the new controller (§5b) was run in full: K1–K4 on scenes 6000–6029. It showed
three problems. All three were diagnosed on calibration scenes only. That run is kept, unchanged, in
`superseded_press_offset_90mm/`, and the diagnostic scripts and their outputs are in `diagnostics/`.

**1. The left wrist hit the right wrist. The press point moves from 90 to 120 mm from the peg's axis.**
- With both hands pointing down, each wrist sits about 0.2 m above its hand. The left wrist's
  housing (link6) reaches toward the right arm. The right wrist (link7) is directly above the peg.
- At 90 mm the two wrists were 0–0.6 mm apart in every scene, and they touched in 24 of 30 (up to
  35 N, and 414 N in scene 6022 of point 2; `press_offset_sweep_90mm_*.json`,
  `right_contact_trace.json`, `wrist_geometry.py`).
- At 120 mm the gap is 27–30 mm in 29 of 30 scenes, and the peg is more than 19 mm away
  (`press_offset_sweep_120mm_*.json`). The 30th scene is 6022; see 2.
- So the top-down hand of decision 5 is kept. Only the press point moves.

**2. The forward skill's insertion jammed in scene 6022. The push-down is slowed.**
- The push-down let the set-point lead the hand by up to 50 mm. At that speed (up to 0.37 m/s) the
  arm lagged sideways, and the peg's tip entered the hole about 6 mm off its axis in every scene
  (the hole leaves 2 mm in y).
- In 6022 the tip caught on the hole's edge. The peg stopped 18 mm above the floor, tilted 22°
  in the hand, and the next grasp put the right hand 30 mm off-axis, against the left wrist.
- With a 15 mm lead (`INSERT_SCALE = 0.15`) the tip enters within 2.1 mm of the axis, and the
  forward succeeds in 30 of 30 scenes, against 29 of 30 at the old speed
  (`forward_descent_scale*.json`). The push-down takes 11–14 steps.
- Nothing else in the forward skill changes.

**3. The success test did not check that the press held the socket down. A rise bound is added.**
- Under the persistent set-point rule the resting left hand is a stiff stop. With no press at all
  (depth 0, 0 N at the handoff) the socket still rose 5–9 mm and tilted up to 3.6° during the
  lift. Then the peg slid out and the socket dropped back home.
- The end-state test counted this as a success, so 29 of 30 scenes "succeeded" at every depth.
  The only failures were the jammed scene 6022. Rule 1 would then have taken F_fail from the
  jam alone.
- A firm press (8–12 mm, 20 N or more) kept the rise at or below 0.4 mm.
- You asked that downward pressure stay effective throughout the extraction, and E3 already
  counts "the socket comes up" as a failure. So an extraction now also requires that **the
  socket's origin never rises more than 1 mm above home during the lift** (`MAX_RISE_MM`). The
  1 mm bound means "the plate left the table": it is well above a firm press's 0.4 mm and well
  below an unpressed lift's 5–9 mm.
- This applies to the calibration (K2, K3: rule 1) and to the gates that use the outcome (E3,
  E4, E7).

**The plate grows to 120 × 360 mm (from 280 mm).**
- The lift can tip the socket about the plate's edge beyond the press point. The press that
  prevents this is about (clip − weight) × L / (L − d) for half-length L and press distance d.
- At d = 120 mm, a 280 mm plate would need about 39 N, a 320 mm plate about 22 N, and a 360 mm
  plate about 17 N. The first design (90 mm on 280 mm) needed 16 N.
- The 360 mm plate also keeps K3's offset 20 mm toward the edge 40 mm inside the plate.
- The mass stays 0.4 kg, spread uniformly, so the centre of mass stays on the peg's axis.
- Like the plate itself (§0), this awaits approval.

**K2 and E4 gain depths of 16 and 20 mm.**
- At 90 mm, a 12 mm press gave 30–64 N.
- With a force threshold set by the rise bound, rule 6 might find no depth up to 12 mm at which
  every scene presses firmly enough.

**Unchanged:**
- the rules of §2;
- the gates of §3, except E4's depth list;
- the controller;
- the Method.

Calibration K1–K4 is rerun from scratch with these changes, into `calibration/`.

## 6. Frozen values (filled in after calibration, before evaluation)

Filled in on 2026-12-16 from `calibration/values.json` (the rules of §2, applied by
`press_stage0_calibrate.py --summarize`), before any evaluation scene was run.

| Value | | Where it comes from |
|---|---|---|
| F_fail | 29.61 N | Rule 1. The largest failing press is a K3 press 20 mm toward the plate's edge (8 mm deep; the socket rose 1.1 mm). In K2, at the press point, every press of 19.6 N or less failed and every press of 20.1 N or more succeeded. |
| `PRESS_WINDOW` (W) | 3 steps | Rule 2. The K4 bounces read 87.8 N with a 1-step window and 87.0 N with 2 steps, but 0 N with 3 or 4 steps. |
| F_rt | 37.01 N | Rule 3. 1.25 × max(29.61, 0). F_rt ≤ 40 N, so rule 5's fallback does not apply. |
| `_PRESS_FORCE_TEMP` | 6.17 N | Rule 4. |
| `_PRESS_FORCE` | 32.74 N | Rule 4. The score is 0.80 at 37.0 N and 0.20 at 28.5 N. |
| `_PRESS_ZONE` | 20 mm | Rule 5. The left hand touched neither the peg nor the right arm at any K3 offset. |
| `_PRESS_ZONE_TEMP` | 5 mm | Rule 5. |
| D_ref | 20 mm | Rule 6. It needs every scene at or above 46.3 N with W = 3. At 16 mm the weakest scene reads 45.7 N; at 20 mm the range is 53.1–64.7 N. |
| `_ABOVE_LATERAL` | 10 mm | Rule 7. The largest tip offset in K1 is 4.45 mm, so the formula gives 9 mm and the 10 mm floor applies. |

**Frozen file:** `press_predicates.py`, sha256
`88c8280bce6e1b5532f0bfc97af0da7a14f2c8bb2e772adfa6b0ba6692c42489`, in `calibration/frozen.json`.
That file also records the hashes of the other modules and scripts the evaluation runs with.

**Noted before evaluation (no rule changes):**
- At D_ref, K2 shows the socket dragged sideways by up to 11.5 mm (home score 0.85). Robust home
  allows 13.1 mm, so gate E2's "restored" may be tight.
- K1 (12 mm press): 30 of 30 scenes succeed, with no left-hand contact on the peg or the right arm,
  a tilt of at most 0.06°, and a sideways shift of at most 6.1 mm.
