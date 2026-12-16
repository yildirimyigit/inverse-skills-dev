# SocketPress Stage 0c: report

Run on 2026-12-16 under `PROTOCOL.md`, which was written and frozen before any Stage 0c data.

Everything here is scripted. Nothing was trained, and no training environment exists. The Method,
the predicates, the interface and the domain model are unchanged. Stage 0, Stage 0b and the audit
are untouched.

## 1. Bottom line

**Stage 0c passes every gate.**

| Gate | Result | Pass |
|---|---|---|
| E1 start and forward | 50/50 and 50/50 | yes |
| E2 (i-a) Boolean agreement with the model, every step | 50/50 | yes |
| E2 (i-b) Robust state as modelled, every step (exception: `pressing` after `extract`) | 50/50 | yes |
| E2 (ii) restored, (iii) clear of the peg and the right arm, (iv) forward again, (v) stabilized | 50, 50, 50, 50 of 50 | yes |
| S: S0, S1, S2 not stabilized; S3 stabilized and restored | 50, 50, 50 not stabilized; S3 50/50 and 50/50 | yes |
| E7 (i) contract rate, contact rate | 26.5% (≥ 10%), 69% (≥ 50%) | yes |
| E7 (ii) from those 53 stops: restored, stabilized | 53/53, 53/53 | yes |
| E8 (i) plan completed with the goal, (ii) stabilized, (iii) no divergence | 50, 50, 50 of 50 | yes |

**The one change was the hover:** `approach(socket,left)` now leaves the hand 5 mm above the
plate. The measured gap was 4.5–4.8 mm.

## 2. Support comparison: restoration and stabilization, separately (S, scenes 6500–6549)

All four conditions start from the same state, after the forward skill and grasp, and run the same
`extract(peg,right)`.

| | Left hand at the handoff | Force at the handoff | Largest force during the lift | Largest rise | Tilt | **Restored** (symbolic) | **Stabilized** (≤ 1 mm) |
|---|---|---|---|---|---|---|---|
| S0 no support | at rest | 0 N | 0 N | 147.1–147.5 mm | 1.3–1.7° | 0/50 | 0/50 |
| S1 5 mm hover | 4.5–4.8 mm above the plate | 0 N | 14–16 N | **15.7–18.0 mm** | **4.1–4.7°** | **50/50** | 0/50 |
| S2 passive contact | on the plate, set-point at the touch | 0 N | 6.4–6.7 N | 2.4–4.1 mm | 0.6–1.1° | **50/50** | 0/50 |
| S3 active 8 mm press | set-point 8 mm below the touch | 25.7–33.2 N | 19.9–23.6 N | 0.0 mm | 0.0° | 50/50 | 50/50 |

**What this shows:**
- **The press is still the missing capability from the new hover.** The hovering hand does not
  replace it.
- **S1, the hover alone, is not a stop.** The socket comes up 16–18 mm and tips about 4°, until its
  plate meets the hovering hand (14–16 N). Then it falls back.
- **S1 and S2 would pass a purely symbolic check.** Both end restored in 50/50, because the socket
  drops back home, with S1 at most 9.8 mm sideways and `home` at least 0.89. Neither is
  stabilized. The 1 mm criterion is what tells them from S3.

## 3. The model and the world (E2, E8): Boolean agreement and robust uncertainty, separately

**Boolean agreement.** After every step, the measured Boolean state of all six atoms equals the
model's prediction:
- E2: 50/50 scenes, over 5 steps each;
- E8: 50/50 scenes, the monitor reporting no divergence.

**Robust uncertainty.** The only uncertain literal at any step boundary is `pressing(socket,left)`
after `extract(peg,right)`:

| | Robust after `extract` | Score after `extract` |
|---|---|---|
| E2 (scripted 8 mm press) | true 44, uncertain 6 | 0.72–0.97, Boolean true in 50/50 |
| E8 (executive, stand-in stopped at the first robust step) | true 45, uncertain 5 | Boolean true in 50/50 |
| E7 stops (random actions, stopped at the first robust step) | true 32, uncertain 21 | Boolean true in 53/53 |

That is fewer than in Stage 0b (12/50 and 14/50), whose hover was 30 mm. The executive reports
`pressing` as uncertain and continues, because nothing after `extract` needs it true.

**Inside `extract` the mismatch is larger.** This was not visible at the step boundaries, and it is
new in this report.
- In every run, the reading of `pressing` drops below 0.5 at some step during the lift: 50/50 in
  E2, and 53/53 after the E7 stops.
- At its lowest it is robustly false (≤ 0.2) in 23/50 E2 runs and in 36/53 E7 extractions. The step
  force falls to 13–16 N.
- Throughout, the socket does not move: a rise of at most 0.08 mm in every one of these lifts.
- By the end of `extract`, the reading has recovered to Boolean true.

This is what the user's decision covers:
- **The model is kept:** `extract` leaves `pressing` as it was. The mismatch is reported as a
  limitation.
- **What holds:** `pressing` at the handoff predicts a stabilized extraction (Stage 0b E4: 255/255;
  here S3 50/50 and E7 53/53).
- **What does not hold:** `pressing` is not invariant during `extract`, measured as a force. The
  executive checks nothing during a step (PROTOCOL §0 of Stage 0b), so this does not change any
  execution.
- **For the paper:** the frame assumption holds for the physics (the socket stays down), not for
  this force reading.

## 4. Random exploration (E7, scenes 6600–6649, 200 episodes)

- **Handoffs:** 200 valid (the target robustly false, every fence robustly held).
- **Contact** with the socket: 69% of episodes.
- **Robust `pressing` with every fence robustly held at the stop** (the contract): 53 episodes,
  26.5%. No stop had a fence missing, and no episode broke a fence robustly at any step.
- **Stop steps:** 5 to 39, out of 40. Force at the stops 19.6–34.3 N; the hand 0.6–13.2 mm from the
  press point.
- **From those stops:** restored 53/53, stabilized 53/53, largest rise 0.08 mm.
- **The reward** rose above −0.9 in 73 episodes. Its range was −1 to +1.

So random actions from the 5 mm hover discover the target, and a valid preservation contract with
it, in about one episode in four.

**The other side.** E8's scripted stand-in (straight down) needs exactly 5 steps. The skill left to
learn is small: press down firmly enough, inside the zone, and hold. The assessment named this risk
(§6, "the skill may be too easy").

## 5. Videos

Both are scripted, in the final Stage 0c configuration, on scene 6500. Both match the evaluation's
records of that scene. See `video/README.md`.

- `artifacts/press_stage0c_20261216/video/socketpress_scripted_seed6500.mp4` and its `_sheet.png`:
  the complete scripted forward and inverse, from the peg already in the right hand, then the
  forward skill again.
- `artifacts/press_stage0c_20261216/video/support_comparison_seed6500.mp4` and its `_sheet.png`:
  S0, S1, S2 and S3 in a 2 × 2 grid.

## 6. Files

- **Protocol and frozen hashes:** `PROTOCOL.md`, `frozen.json`.
- **Evaluation:** `evaluation/` (E12, S, E7, E8 and `summary.json`). The console logs stay local.
- **Debugging run, not results:** `pilot/` (scene 6000).
- **Videos:** `video/README.md`. The videos themselves stay local.
- **Code:**
  - `src/inverse_skills/envs/press_primitives.py`: the `HOVER` line only;
  - `scripts/press_stage0c_evaluate.py`;
  - `scripts/press_stage0c_video.py`.
- **To rerun:** the commands are at the top of each script. Nothing is overwritten, and the
  evaluation refuses to run if any frozen file has changed.
