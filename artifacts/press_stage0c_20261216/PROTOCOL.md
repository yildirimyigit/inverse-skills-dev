# SocketPress Stage 0c: protocol

Written on 2026-12-16, after the user approved Stage 0c and before any Stage 0c run.

Stage 0c is scripted only. There is no training and no training environment, and the Method is
unchanged. Stage 0 (0a04f3c), Stage 0b (04ca356) and the audit (1688ae0) stay as recorded.

The forward and inverse sequences are unchanged:

| Skill | Sequence |
|---|---|
| Forward | the right hand holds the peg above the socket → insert → open → rise |
| Inverse | grasp(peg,right) → approach(socket,left) → [the press] → extract(peg,right) → withdraw(left) |

## 0. What changes from Stage 0b, and why

**One value changes:** `approach(socket,left)` now leaves the closed left hand **5 mm** above the
press point instead of 30 mm (`press_primitives.HOVER = 0.005`).
- **Why:** Stage 0b's E7 failed at 2% with a valid contract. The diagnostic, run on calibration
  scenes only after that evaluation, gave 25% with a valid contract and 70% contact at a 5 mm hover.
- **Decided by the user** on 2026-12-16: a 5 mm hover with the 8 mm lead.

**Kept unchanged:**
- **The press zone:** 20 mm.
- **The predicates:** `press_predicates.py`, sha256 `c9750f69…`.
- **The interface:** `press_skill_io.py`, sha256 `3bb1a165…`, with a lead of 8 mm and steps of
  (5, 5, 25) mm.
- **The symbolic model:** `press_domain.py`.
- **The reference press:** D_ref = 8 mm.

The evaluation script refuses to run if either frozen file differs from Stage 0b's `frozen.json`.

The comment on `_LEFT_NEAR` in `press_predicates.py` still says that the hover is 3 cm above the
press point. That is Stage 0b's hover. The comment is left as it is, because editing it would
change the frozen file. The predicate itself does not depend on the hover: it allows 60 mm.

**`pressing` after `extract` (user's decision, 2026-12-16):** the model is kept unchanged. The
measured mismatch is reported as a limitation, not modelled. E2 (i) is therefore split in two:
**Boolean agreement** with the model (gated), and **robust uncertainty** (reported, with one stated
exception). The user asked for the two to be reported separately.

Nothing is calibrated in Stage 0c. Scene 6000, a calibration scene, may be used to debug the code.
Its outputs go to `pilot/` and are not results.

## 1. Scenes

| Use | Scenes |
|---|---|
| Debugging only | 6000 (calibration) |
| E12, S, E8 | 6500–6549 (fresh) |
| E7 | 6600–6649 (fresh) |

## 2. Terms

- **Robust:** a score ≥ 0.8 is robustly true, and ≤ 0.2 is robustly false. Anything in between is
  **uncertain**.
- **Boolean:** a score ≥ 0.5 is true.
- **Restored (symbolic):** at the end, `in_socket` is robustly false, and `home` and `grasped` are
  robustly true.
- **Stabilized (physical):** the socket rose at most 1 mm at every control step of `extract`.
- **The model's prediction** after a step: the transition model (`press_domain`, plus Stage 0's
  scripted `press` action) applied to the robust state measured after the forward skill.

## 3. Gates (fixed before any Stage 0c data)

| Part | What is run | Gate |
|---|---|---|
| E1 start and forward | Reset, then the forward skill. | The start robustly satisfies the designed forward precondition in ≥ 49/50. After the forward, `in_socket` and `home` are robustly true and the other four robustly false in ≥ 49/50. |
| E2 library and model | Grasp → approach (5 mm) → scripted press (8 mm) → extract → withdraw, then the forward skill again. | **(i-a) Boolean agreement:** after every step, the measured Boolean state of all six atoms equals the model's prediction, in ≥ 49/50. **(i-b) Robust state:** after every step, every literal is robust and equals the prediction, in ≥ 49/50. The one exception is `pressing` after `extract`, which needs only (i-a); its robust value (true, uncertain or false) is reported. Every uncertain literal is reported, by step. **(ii) Restored** in ≥ 49/50. **(iii)** The left arm's contact on the peg and on the right arm stays below 1 N throughout, in 50/50. **(iv)** The forward skill succeeds again from the restored state in ≥ 49/50. **(v) Stabilized** in ≥ 49/50. (ii) and (v) are counted separately. |
| S support comparison | Per scene, four runs from a fresh reset, each through forward → grasp, then: **S0** no support (the left hand at rest); **S1** approach to the 5 mm hover, with no descent; **S2** approach, then the scripted press at depth 0 (descend until touching, set-point at the touch); **S3** approach, then the 8 mm press. Then `extract`. | The press is still the missing capability from the 5 mm hover: S0, S1 and S2 are **not stabilized** in ≥ 49/50 each, and S3 is stabilized in ≥ 49/50 and restored in ≥ 49/50. For every condition, restored and stabilized are reported separately, with the rise, the tilt, the hand's gap above the plate at the handoff, `pressing` at the handoff, and the largest press force during the lift. |
| E7 random exploration | From the handoff, 4 episodes per scene of 40 uniform random actions in the frozen interface. Each episode stops at the first robust `pressing`, then extracts. | (i) In ≥ 10% of episodes, `pressing` becomes robust with every fence robustly held at that step; the hand touches the socket in ≥ 50% of episodes. (ii) From those stops: restored in ≥ 98% and stabilized in ≥ 98%, counted separately, with at least one such stop. Reported: stops with a fence not held; episodes with a fence broken at some step; episodes where the reward rises above −0.9. |
| E8 the executive | The planner's plan, run by the press executive with the scripted stand-in (straight down) in the hole, then the forward skill again. | (i) The plan completes with the goal robustly met in ≥ 49/50. (ii) Stabilized in ≥ 49/50. (iii) **Boolean agreement:** no monitor divergence at any step, in ≥ 49/50. Reported: the robust uncertainty after each step, attempts, broken fences, the forward again, clearance, hole steps and the force before `extract`. |

Not repeated, because they do not depend on the hover:
- **E4**, `pressing` against the outcome at 10 depths: the predicate and the extraction are
  unchanged.
- **E6**, the spike battery: the predicate's window is unchanged, and a 5 mm hover allows less
  speed at impact.

From the new hover, **premature stops** would show up in E7 (ii) as extractions that are not
stabilized.

**If any gate fails,** Stage 0c is reported as failed at that gate before anything is changed, and
Stages 1 and 2 are not started.

## 4. Videos (after the evaluation, scene 6500, the final configuration)

1. **The complete scripted run:** from the reset, with the peg already in the right hand, the
   forward skill, then grasp → approach (5 mm) → scripted 8 mm press → extract → withdraw, then the
   forward skill again.
2. **The four support conditions of S, in a 2 × 2 grid,** from the handoff through `extract`.

Each frame shows:
- which arm is acting, and what the other arm does;
- the six predicate scores, green once robustly true;
- the press force;
- the socket's current rise, its largest rise so far in the step, and its sideways shift from home.

Every video is labelled SCRIPTED. Each run is compared with the evaluation's record of the same
scene.

## 5. What Stage 0c does not do

- No training environment, observation, training protocol or training.
- No change to the predicates, the interface, the domain model or the Method.
- No real-robot work.

## 6. Frozen before evaluation

`frozen.json` was written on 2026-12-16, after the pilot on scene 6000 and before the first
evaluation scene (`press_stage0c_evaluate.py --freeze`). It records:
- the sha256 of every module and script the evaluation runs with;
- the hover, 5 mm;
- D_ref, 8 mm;
- the lead, 8 mm;
- the steps, (5, 5, 25) mm.

The evaluation refuses to run if any of those files has changed. The predicates and the interface
are byte-identical to Stage 0b's frozen files. The only changed module is `press_primitives.py`,
whose sole change is the `HOVER` line and its comment.

**The pilot,** on debugging scene 6000. It ran every part once, and all ran. Its outputs are not
results.
