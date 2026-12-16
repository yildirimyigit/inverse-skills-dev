# SocketPress Stage 0b: protocol

Written on 2026-12-16, before any Stage 0b calibration or evaluation run. Two calibration scenes
(6000–6001) may be used to debug the code first, as in Stage 0.

Stage 0b is scripted only. There is no training and no frozen training protocol, and the Method is
unchanged. Stage 0 (`artifacts/press_stage0_20261216`, commit 0a04f3c) stays as recorded.

The forward and inverse sequences are exactly Stage 0's:

| Skill | Sequence |
|---|---|
| Forward | the right hand holds the peg above the socket → insert → open → rise |
| Inverse | grasp(peg,right) → approach(socket,left) → [the press] → extract(peg,right) → withdraw(left) |

There is no rack, no other insertion, no transport of the peg, and the left hand never grasps.

## 0. What changes from Stage 0, and why

Your decisions of 2026-12-16, in order:

1. **The 120 mm press point and the larger plate are approved.** Unchanged from Stage 0's §5c.
2. **The plate becomes 120 × 440 mm** (`BASE_HALF = (0.06, 0.22)`; it was 360 mm).
   - The socket's mass stays 0.4 kg: the plate's density falls, so its weight (3.9 N) is still
     well below the clip's grip on the peg (about 9.5 N). Without a press, the extraction should
     still carry the socket up. E3 checks this.
   - The press that stops the socket tipping about the plate's far edge is about
     (9.5 − 3.9) × L / (L − d) for half-length L and press distance d. At the press point
     (d = 120 mm) that is about 12 N, down from about 17 N. 20 mm toward the edge it is about
     15 N, down from about 25 N.
3. **E4 (ii) is restated physically:** the socket stays down throughout the extraction (§3). Before
   that, the executive's handling of a `pressing` that changes during `extract` is checked: by
   reading its code (§4) and by running it (K6 on calibration scenes, then E8 on fresh scenes).
   E2 (i), which compares the measured state with the model after every step, is **not** relaxed.
4. **A wider zone is investigated, and lateral actions become smaller than vertical ones.**
   - K3 tests offsets of up to 40 mm. A pre-set rule (rule 5) widens the zone only where the
     physics supports it.
   - The draft action interface gets separate lateral and vertical step sizes. K5 compares three
     lateral sizes on calibration scenes, and a pre-set rule (rule 9) picks one.
   - The interface's lead, the furthest the set-point can sit from the hand, is set to the
     reference press depth (rule 8). The interface then cannot press harder than the reference
     press that E2 tests. In Stage 0, deep presses dragged the socket and tilted the peg.
5. **The criteria below are fixed now**, and the calibrated values (§6) are frozen before any
   evaluation scene is run.

Your further requirements:
- E2 keeps its repeat-forward check (iv).
- The 1 mm rise criterion is reported **separately** from symbolic restoration (§3, "Two outcomes").
- E7 requires random exploration to reach the target **with a valid preservation contract**: every
  fence robustly held at the step where the executive would stop.
- A short video shows the complete scripted forward and inverse (after the evaluation; it sets no
  value).

**Code:**
- `press_env.py`: the plate size only.
- `press_skill_io.py`: per-axis step sizes and the calibrated lead.
- `press_predicates.py`: the recalibrated values.
- `press_executive.py` (new): the executive for SocketPress-v1, with SocketPeg's contract.
- New scripts: `scripts/press_stage0b_{common,calibrate,evaluate,video}.py`.

Nothing from SocketPeg is imported, and no SocketPeg file changes.

## 1. Scenes

| Use | Seeds |
|---|---|
| Calibration: K1–K6, sets every value | 6000–6029 (as in Stage 0) |
| Evaluation: E1–E6, E8; never used to set any value | **6300–6349** (fresh) |
| Random exploration: E7 | **6400–6449** (fresh) |

Stage 0's evaluation scenes (6100–6249) are not used again.

## 2. Calibration (scenes 6000–6029) and the rules that turn it into values

**Two outcomes of every extraction**, recorded separately:
- **Restored (symbolic):** at the end, the peg is robustly out of the socket, the socket robustly
  home, and the peg robustly held by the right hand.
- **Stabilized (physical):** the socket's origin never rises more than 1 mm above home during the
  lift (Stage 0's `MAX_RISE_MM`).

An extraction **succeeds** when it is both restored and stabilized. The rules use success. The
gates report the two outcomes separately.

The press force at the handoff is recorded **before** the lift. Stage 0's E4 recorded it after the
lift by mistake: see the correction in Stage 0's REPORT, §2.

**Runs:**
- **K1, the full scripted sequence**, with a 12 mm press, as in Stage 0.
- **K2, press depths at the press point.** 0, 1, 2, 3, 4, 6, 8, 12, 16 and 20 mm below the touch
  point, on all 30 scenes.
- **K3, press points moved off the press point** (scenes 6000–6009).
  - Toward the plate's edge (−y): 10, 20, 30, 40 mm.
  - Inward, toward the peg (+y): 10, 20, 30 mm.
  - Along ±x: 20, 30, 40 mm each way.
  - Depths 3, 5, 8 and 12 mm.
  - Recorded: both outcomes, the handoff force, and the left arm's contact with the peg and the
    right arm.
- **K4, the spike battery**, as in Stage 0.
- **K5, random exploration** (run after rules 1–8 are applied and written in). From the handoff,
  4 episodes per scene of 40 steps of uniform random actions, for three interfaces:

  | Lateral step | Vertical step | |
  |---|---|---|
  | 0.025 m | 0.025 m | Stage 0's uniform interface |
  | 0.010 m | 0.025 m | |
  | 0.005 m | 0.025 m | |

  The episode stops at the first step where `pressing` robustly holds, as the executive's does.
  Recorded at that step: whether every fence of the planner's hole spec robustly holds (a valid
  contract). Then the extraction is run, and both outcomes are recorded.
- **K6, the executive check** (run after rule 9). The new press executive runs the planner's plan
  on every calibration scene. A scripted stand-in fills the hole: the action (0, 0, −1), straight
  down, through the calibrated interface, stopped by the executive at the first robust `pressing`.
  Recorded for each step:
  - the executive's verdict and its attempts;
  - its divergences (the model's predicted Boolean state against the measured one);
  - the literals left uncertain;
  - broken fences;
  - the goal.

  Also recorded: the rise during `extract`, and `pressing` before, during and after `extract`.
  K6 sets no value.
  - **Stop rule:** if the executive fails to complete the plan with the goal robustly met in more
    than 1 of the 30 scenes, Stage 0b stops here and is reported, before any evaluation scene is
    run.

**Rules** (fixed now; applied mechanically by `press_stage0b_calibrate.py --summarize` and, for
rule 9, `--summarize-interface`):

For a zone radius r:
- **F_fail(r)** = the largest sustained force (window 1) at the handoff among the K2 extractions
  and the K3 extractions at offsets of at most r that did **not** succeed.
- **W(r)** = the smallest window in {1, 2, 3, 4} for which no step of K4 patterns (a) "at touch",
  (b) "rise" and (d) "bounce" reads a sustained force above 0.8 × F_fail(r). If there is none,
  W = 4.
- **F_rt(r)** = 1.25 × max(F_fail(r), the largest sustained force with W(r) in those K4
  patterns).
- **D_ref(r)** = the smallest K2 depth at which every calibration scene's sustained force (window
  W(r)) at the handoff is at least 1.25 × F_rt(r).

Then:
1. to 4. As in Stage 0, with r from rule 5:
   - `PRESS_WINDOW` = W(r);
   - `_PRESS_FORCE_TEMP` = F_rt(r) / 6;
   - `_PRESS_FORCE` = F_rt(r) − 0.693 × `_PRESS_FORCE_TEMP`.

   So the score is 0.8 at F_rt and 0.2 at 0.77 × F_rt.
5. **The zone.** r = the largest of 40, 30 and 20 mm for which all three of these hold:
   - (a) **no contact:** at every K3 offset at most r from the press point, at every depth, the
     left arm's contact force on the peg and on the right arm stays at or below 1 N, in every
     scene;
   - (b) **a press works there:** at every such offset the 12 mm press succeeds in every scene;
   - (c) **no deep press is needed:** D_ref(r) ≤ 12 mm. In Stage 0, after a 12 mm press the forward
     skill re-inserted in 15 of 15 calibration scenes, but after a 20 mm press in only 11 of 15,
     because the deep press tilted the peg in the grasp.

   If none of the three qualifies, r = 10 mm, with F_fail from K2 and the 10 mm offsets, and D_ref
   by rule 6 without the cap. `_PRESS_ZONE` = r, `_PRESS_ZONE_TEMP` = r / 4. The zone is a disc
   around the press point. Diagonal offsets are not tested.
6. **D_ref** = D_ref(r): the scripted reference press of E2, E5 and the video.
7. **`above`:** as in Stage 0 (from K1's tip offsets, at least 10 mm).
8. **The interface's lead** (`press_skill_io.LEAD`) = D_ref. The set-point can sit at most D_ref
   from the hand, so in contact the interface presses at most as hard as the reference press.
9. **The interface's step sizes, from K5.**
   - The contract rate is the share of episodes that reach robust `pressing` with every fence
     robustly held at that step.
   - Choose the largest lateral step whose contract rate is at least 20% and whose contact rate
     (the hand touches the socket at some step) is at least 50%. 20% is twice E7's bar, as a
     margin for new scenes.
   - If no candidate qualifies, choose the one with the highest contract rate. E7 is then still
     run, and probably fails.
   - The vertical step is 0.025 m.

The values are written into `press_predicates.py` and `press_skill_io.py`. Both files' sha256 are
recorded in §6 and in `calibration/frozen.json` before any evaluation scene is run, with the
hashes of the other modules and scripts the evaluation runs with.

## 3. Evaluation gates (scenes 6300–6349; E7 on 6400–6449)

All criteria are fixed before any Stage 0b data. "Robust" uses the Method's thresholds: true at a
score ≥ 0.8, false at ≤ 0.2. "Restored" and "stabilized" are the two outcomes of §2.

| Part | What is run | Gate |
|---|---|---|
| E1 start and forward | Reset, then the forward skill. | As in Stage 0. The start robustly satisfies the forward precondition as designed in ≥ 49/50, and after the forward `in_socket` and `home` are robustly true and the rest robustly false in ≥ 49/50. |
| E2 library and model | Grasp → approach → scripted press (D_ref) → extract → withdraw, then the forward skill again. | (i) After every step the measured robust state equals the model's prediction, with no uncertain literal, in ≥ 49/50. **Unchanged from Stage 0, including `pressing` after `extract`.** Which literal at which step differs is reported. (ii) Restored: the final state robustly satisfies the goal (= the forward precondition), in ≥ 49/50. (iii) The left arm's contact on the peg and on the right arm stays below 1 N throughout, in 50/50. (iv) The forward skill again succeeds from the restored state, in ≥ 49/50. (v) **Stabilized**, reported separately: the socket rises at most 1 mm during `extract`, in ≥ 49/50. |
| E3 the premise | (i) Grasp, then extract with the left hand at rest. (ii) E4's depth-0 handoffs: the hand touches the plate but does not press. | The need for stabilization survives the new plate: the socket rises more than 1 mm in ≥ 49/50, for (i) and for (ii) each. Whether the extraction is also restored is reported separately. |
| E4 does `pressing` predict the extraction? | Each scene × the 10 depths of K2 (500 handoffs). Each handoff is classified robustly true, uncertain or robustly false, then extracted. | Of the robustly-true handoffs: (i) restored in ≥ 98%; (ii) **stabilized throughout the lift (restated physically)** in ≥ 98%. (iii) At D_ref, ≥ 45/50 handoffs are robustly true. Reported with no gate: (iv) whether `pressing` stays robustly true at every lift step, and its robust value at the end of `extract`; the outcomes of the uncertain and robustly-false handoffs. |
| E5 the hold rule | D_ref press, then extract with the left arm re-anchored to its measured position (SocketPeg-v1's rule). | Reported only. |
| E6 the spike battery | K4's patterns. | As in Stage 0: no premature `pressing` (no step reads it robustly true unless the settled force is at least F_rt). |
| E7 random exploration | From the handoff, 4 episodes per scene of 40 steps of uniform random actions in the calibrated interface. Stopped at the first robust `pressing`, then extracted. | (i) **Discoverable with a valid contract:** in ≥ 10% of episodes `pressing` becomes robust with every fence robustly held at that step, and the hand touches the socket in ≥ 50% of episodes. (ii) From those stops: restored in ≥ 98%, and stabilized in ≥ 98%, each counted separately. Reported: robust `pressing` reached with a broken fence; fences broken at any step; how often the reward rises above −0.9. |
| E8 the executive | As K6: the planner's plan, run by the press executive with the scripted stand-in in the hole, then the forward skill again. | (i) The executive completes the plan with the goal robustly met in ≥ 49/50. (ii) **Stabilized**, separately: the socket rises at most 1 mm during `extract`, in ≥ 49/50. Reported: every divergence (step, literal), the uncertain literals, broken fences, attempts, and the forward again. |

If any gate fails, Stage 0b is reported as failed at that gate, before anything is changed.

## 4. The executive and a `pressing` that changes during `extract` (read from the code)

`press_executive.py` keeps the contract of `socket_executive.py` (SocketPeg's, which is unchanged):

- **Before a step,** the step's preconditions must robustly hold, or the plan stops. They are
  checked once, at the start. `extract(peg,right)` needs `pressing(socket,left)` there.
- **During a step,** nothing is checked. A library action is one scripted motion.
- **After a step,** only the step's own modelled effects are checked robustly. For `extract`:
  `above` true and `in_socket` false. `pressing` is not among them, because `extract` neither adds
  nor deletes it. A failed check retries the step, up to 3 attempts.
- **The monitor** compares the model's predicted Boolean state with the measured one after every
  step, and the result is **reported as a divergence; it does not stop the plan.**
- **Later steps:** `withdraw(left)` needs only `tcp_near` and deletes `pressing`. The goal needs
  `pressing` false. Nothing after `extract` needs `pressing` true.

What this means:
- If the press force drops during `extract` (Stage 0: by 25–40%), the model still predicts
  `pressing` true. The executive does not stop. It reports a divergence after `extract` if the
  score falls below 0.5, and lists `pressing` as uncertain if the score is between 0.2 and 0.8.
- The executive itself never sees whether the socket rose during the lift. The symbolic check after
  `extract` sees only where the socket ended (`in_region(socket,home)`, robust within 13 mm). A
  socket that rose 6 mm and dropped back would pass it. That is why the 1 mm criterion is measured
  outside the executive, and reported separately (E2 v, E8 ii).

So there are two places where the model and the world can disagree, and Stage 0b measures both:
1. `pressing` after `extract`: E2 (i), E4 (iv), K6 and E8 report it.
2. A transient lift during `extract`: E2 (v), E4 (ii), E7 (ii) and E8 (ii) report it.

## 5. What Stage 0b does not do

- No training.
- No choice of the learning observation.
- No frozen training protocol.
- No change to the domain model or the Method.
- No real-robot work.

## 6. Frozen values (filled in after calibration, before evaluation)

Filled in on 2026-12-16 from `calibration/values.json`, `interface.json` and `executive.json` (the
rules of §2, applied by `press_stage0b_calibrate.py`), before any evaluation scene was run.

| Value | Stage 0b | Stage 0 | Where it comes from |
|---|---|---|---|
| `_PRESS_ZONE` | 20 mm | 20 mm | Rule 5. 40 and 30 mm are refused: 30 mm inward (90 mm from the peg) the left arm touched the right arm (14.7 N), and a 40 mm zone would also need D_ref = 20 mm. 20 mm qualifies on all three counts. |
| F_fail | 15.57 N | 29.61 N | Rule 1. A K3 press 20 mm toward the plate's edge, 3 mm deep: the socket rose 1.5 mm. At the press point (K2), presses up to 14.8 N failed, and from 13.7 N up most held. |
| `PRESS_WINDOW` (W) | 3 steps | 3 | Rule 2. Impacts read 87.5 N with 1 step, 79.8 N with 2, and 0 N with 3. |
| F_rt | 19.46 N | 37.01 N | Rule 3. |
| `_PRESS_FORCE`, `_PRESS_FORCE_TEMP` | 17.21 N, 3.24 N | 32.74, 6.17 | Rule 4. Robustly false at or below 15.0 N. |
| D_ref | 8 mm | 20 mm | Rule 6. At 8 mm, every calibration scene reads at least 1.25 × F_rt = 24.3 N (window 3). |
| `LEAD` | 8 mm | 20 mm | Rule 8. |
| `_ABOVE_LATERAL` | 10 mm | 10 mm | Rule 7. The largest tip offset in K1 is 4.7 mm. |
| `STEP` | (5, 5, 25) mm | 10 or 25 mm on all axes | Rule 9, **by its fallback**. See the note below. |

**Frozen files:**
- `press_predicates.py`, sha256 `c9750f69d326ecec991795c4d9d9b421b9a669be0558e7ca0601434054fc0d11`;
- `press_skill_io.py`, sha256 `3bb1a1656a2bd91253b6e8bd33050e3d825beb88f0470d309d559a14ef0bc270`.

Both are in `calibration/frozen.json`, with the hashes of the other modules and scripts.

**Noted before evaluation (no rule changes):**
- **K5 (rule 9): no interface reached the 20% bar.**

  | Lateral step | Contact | Target with a valid contract |
  |---|---|---|
  | 25 mm | 2.5% | 0% |
  | 10 mm | 6.7% | 0.8% |
  | 5 mm | 12.5% | 6.7% |

  The fallback took 5 mm, so **E7 is expected to fail**.
  - The likely cause: rule 8's 8 mm lead bounds the press, but it also bounds how far the set-point
    can move per step. A zero-mean random walk of at most 8 mm per step rarely carries the hand
    down 30 mm from the hover, and rarely keeps it pressed for 3 steps.
  - In the debug pilot (scene 6000, Stage 0's 20 mm lead), the same lateral step reached the target
    in 1 of 4 episodes.
  - The rules were fixed before the data and are not changed now. Remedies are for after the
    evaluation, and for you to decide.
- **K6 (the executive check): the stop rule is not met; Stage 0b continues.**
  - The executive completed the plan with the goal robustly met in 30/30 scenes, every step at the
    first attempt.
  - The socket rose at most 0.01 mm. The forward skill worked again in 30/30.
  - The stand-in's press stopped at 28–37 N, after 13 hole steps.
  - After `extract`, `pressing` was robustly true in 21 scenes and uncertain in 9, with scores of
    0.65–0.97. It never fell below 0.5, so the monitor reported **no divergence**, and the
    executive listed `pressing` as uncertain after `extract` in those 9.
- **K2: the press is still needed on the 440 mm plate.** With the hand touching but not pressing
  (depth 0), the socket rose more than 1 mm in 30/30 scenes, by up to 4.1 mm, while the symbolic
  outcome was "restored" in 30/30.
- **K3: the map behind rule 5.**
  - Along ±x, up to 40 mm, the press needs no more force than at the press point, and there is no
    contact.
  - Toward the edge, the force needed grows: about 21 N at 30 mm, and about 29 N at 40 mm.
  - Inward, 30 mm is contact.

  A zone wider along x than along y would be physically justified. The disc of rule 5 cannot express
  it.
