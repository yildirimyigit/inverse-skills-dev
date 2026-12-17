# SocketPress with a reaching handoff: the scripted feasibility protocol (2026-12-17)

**Status:** FROZEN 2026-12-17, before any evaluation scene ran. The file hashes are in `frozen.json`.
The calibration (§3) and Stages 1–2 again (§4) ran before the freeze, on their own scenes.

**Asked by you (2026-12-17):**
- The left hand's projection must lie outside the plate's footprint at the handoff, with enough
  clearance that the stationary hand cannot obstruct the plate during an extraction.
- The learned skill must move the hand over the plate, touch it and press.
- Keep the forward and inverse tasks, the frozen Method and the reward, and the 3-D action space.
- Explain any domain change before applying it. You approved the one proposed: `tcp_near(socket,left)`
  widened to 20 cm, meaning that the hand is in the socket's working vicinity.
- Show that extracting from the new handoff without the missing skill fails, and that the stationary
  hand gives no passive support in every evaluation scene.
- Show that the scripted press still works.
- Re-extract the forward operator and re-plan.
- Reconsider the step sizes and the horizon. More training time is available; no reward shaping.
- Make two videos, and report everything before any training.

## 0. What changes, and where

Everything that changes is in one new module, `src/inverse_skills/envs/press_reach.py`. No SocketPress
file changes: `tests/test_press_reach.py` checks every file hashed in
`artifacts/press_stage34_20261216/frozen.json`.

| | SocketPress (Stages 0–4) | Reaching handoff |
|---|---|---|
| `approach(socket,left)`, physically | the hand 5 mm above the press point | the hand at the waiting pose, 165 mm back toward the left arm, 5 mm above plate level (§1) |
| `approach(socket,left)`, symbols | needs ¬`tcp_near`; makes `tcp_near` true | unchanged |
| `tcp_near(socket,left)` | within 6 cm of the press point | within 20 cm of the press point (§2) |
| The learned skill's interface | `press_skill_io.act`: 5/5/25 mm per unit action; 3-D lead 8 mm; one action per control step | `press_reach.act`: 25/25/10 mm; lateral lead 25 mm, vertical lead 8 mm; each action held 5 control steps (§3) |
| The learned skill's budget | 40 control steps | 40 decisions, which is 200 control steps (§3) |

**Unchanged:**
- the scene (`press_env`);
- the other five predicates;
- the symbolic library and domain (`press_domain`, which reads only the predicates' names);
- the scripted motions (`press_primitives`);
- the press executive (`press_executive`). It runs unchanged; `press_reach.bound()` binds the new
  predicates, interface, approach and decision budget to the names the executive looks up, and restores
  them afterwards.
- the Method: the planner, the extractor, signed literals, robust judging and `hole_reward`.

## 1. The waiting pose

The pose is the press point plus `WAIT_OFFSET` = (0, −165, +5) mm.
- **The plate's near end** lies 100 mm beyond the press point: the half-length is 220 mm, and the press
  point is 120 mm from the peg's axis.
- **The arm's reach toward the plate**, seen from above (bounding boxes, measured at the 5 mm hover on
  debugging scene 6000): link6 reaches 45 mm from the TCP, the hand 32 mm and the fingers 11 mm. Toward x,
  the hand is 104 mm wide either side, which is why the hand waits at the plate's end and not beside it.
- **Clearance:** 20 mm more, so no part of the left arm is over the plate.

On debugging scenes 8000–8004 (scratch probe, not a result):
- the TCP sat 167 mm from the press point;
- the arm was 21.7–22.1 mm outside the footprint, link6 closest;
- `tcp_near` read 0.0 under the 6 cm definition;
- extracting from there lifted the socket 147.1–147.5 mm, the same as with the hand at rest (within
  0.02 mm), with zero contact impulse between any left-arm link and the socket in every substep;
- the scripted slide and 8 mm press then restored and held the socket down in all five.

## 2. `tcp_near(socket,left)`, widened (approved 2026-12-17)

**Margin** = 0.20 m − the left TCP's distance from the press point. The temperature is 10 mm, as before.
- Robustly true at 193 mm or less; robustly false at 207 mm or more.
- The waiting pose (167 mm) is robustly true. The rest pose (362 mm or more), where the forward skill
  starts and `withdraw` ends, is robustly false.
- The implication `pressing → tcp_near` still holds.
- As a fence, it now bounds how far the learned skill may take the hand from the press point.

## 3. The learned skill's interface (calibration, scenes 8010–8029)

**Method:** uniform random actions from the waiting pose, 10 episodes per scene, 20 scenes.
- The fences are checked where the executive would stop: at the first robust `pressing`.
- The study ran before Stages 1–2 again, so it computed the fences as the planner was expected to (and
  then did) derive them, with `tcp_near` at 20 cm.
- Record: `calibration/` (the scratch scripts, kept as they ran, and their per-episode outputs).
- In the table:
  - "hold" is the number of control steps each random action lasts;
  - "valid" means `pressing` was robustly true with every fence robustly held;
  - "right arm" means the left arm touched the right arm with more than 1 N.

| | step x/y/z (mm) | leads xy/z (mm) | hold | control steps | episodes | zone reached | contact in zone | target | valid | `tcp_near` broken | `grasped` broken | right arm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K0 (SocketPress's) | 5/5/25 | 8 (3-D) | 1 | 40 | 200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| K1 | 25/25/10 | 25/8 | 1 | 100 | 200 | 7 | 2 | 1 | 0 | 125 | 8 | 3 |
| K2 | 25/25/10 | 25/8 | 1 | 200 | 200 | 13 | 4 | 1 | 0 | 158 | 15 | 21 |
| K3 | 40/40/10 | 40/8 | 1 | 100 | 200 | 11 | 1 | 0 | 0 | 166 | 29 | 25 |
| K4 | 40/40/10 | 40/8 | 1 | 200 | 200 | 19 | 4 | 0 | 0 | 192 | 36 | 43 |
| **K5 (chosen)** | 25/25/10 | 25/8 | 5 | 200 | 200 | 25 | 7 | 3 | 1 | 194 | 24 | 49 |
| K6 | 25/25/10 | 25/8 | 10 | 200 | 200 | 21 | 4 | 1 | 1 | 195 | 26 | 51 |
| K7 | 40/40/10 | 40/8 | 5 | 200 | 200 | 26 | 5 | 1 | 0 | 198 | 46 | 72 |
| K9 | as K5, set-point kept within 19 cm of the press point | | 5 | 200 | 200 | 45 | 5 | 3 | 0 | 5 | 48 | 106 |
| K10 | as K5, set-point at most 30 mm above the press height | | 5 | 200 | 200 | 22 | 7 | 1 | 0 | 189 | 22 | 47 |

**What it shows:**
- From 167 mm away, uniform random exploration rarely presses with every fence held. No candidate
  exceeded 1 valid press in 200 episodes.
- SocketPress's interface never reaches the press zone.
- Random presses that reach the target mostly drag the socket (9–17 mm), so the fences matter now.
- Both limits on the set-point (K9, K10) were tried and refused: they kept the hand near the right arm
  without producing more valid presses.

**The choice, K5:**

| Setting | Value | Why |
|---|---|---|
| Vertical lead | 8 mm | In contact the lead is the press, so it bounds the force as before (calibrated in Stage 0b). |
| Vertical step | 10 mm per unit action | Just above the lead: one full-down control step reaches the full press. A larger step only lets the hand drift further up. |
| Lateral step and lead | 25 mm | At a 25 mm lead the arm moves about 9 mm per control step (the scripted slide covers 167 mm in 19 steps). SocketPress's 5 mm never reached the zone (K0); 40 mm made collisions with the right arm more frequent without more valid presses (K3, K4, K7). |
| Hold | 5 control steps, so 4 decisions a second | `pressing` reads the force sustained over 3 control steps (150 ms), and the arm takes several control steps to respond. One held decision is a sustained press. Holding raised zone visits from 4–7% to 10–13% of episodes. |
| Horizon | 40 decisions (10 s, 200 control steps) | The scripted stand-in (part X) needs about 7 decisions. |

## 4. Stages 1 and 2 again (`scripts/press_reach_stage12.py`, run before the freeze)

The procedure and gates are SocketPress's; only the registry and the scenes differ.

**Stage 1**, 20 demonstrations on scenes 8300–8319, with the frozen min_max extractor:
- the operator is the designed one;
- Pre = {`above`, `grasped`, `home`, ¬`in_socket`, ¬`pressing`, ¬`tcp_near`}; Eff = {+`in_socket`,
  ¬`above`, ¬`grasped`};
- `tcp_near` read 0.000 at every start and end. PASS.

**Stage 2**, 10 planning scenes 8400–8409:
- the plan is `grasp → approach → HOLE[pressing] → extract → withdraw` on every scene;
- the target is +`pressing`;
- the fences are `grasped`, `in_socket`, `in_region(socket,home)` and `tcp_near`;
- the hole spec equals SocketPress's, symbol for symbol;
- the library alone has no plan;
- the cheaper `above` hole is again refused by the upstream preference. PASS.

**Records:** `stage12/`.

## 5. Evaluation (`scripts/press_reach_feasibility.py`); gates fixed here

**Scenes, none used before:** evaluation 8100–8149 (parts W, E, X); exploration 8200–8249 (part XP).
Debugging scene 8000 served the pilots (`pilot/`, not results).

**W, no passive support (50 scenes).** Per scene:
- (a) forward, grasp, extract, with the left hand at rest;
- (b) forward, grasp, approach to the waiting pose, extract, withdraw, with no skill;
- every substep of both lifts is watched for contact between any left-arm link and the socket or the peg.

| Gate | Pass mark |
|---|---|
| W1, the waiting pose is valid: `tcp_near` robustly true, `pressing` robustly false, every left-arm link at least 10 mm outside the footprint (bounding boxes), the TCP within 4 mm of the waiting point | 50/50 |
| W2a, no left-arm contact with the socket or the peg in any substep of (b)'s lift | 50/50 |
| W2b, (b)'s largest rise within 1 mm of (a)'s, on the same scene | 50/50 |
| W3, after (b), the complete goal is not robustly met and the lift was not stabilized (rise more than 1 mm) | 50/50 |

**E, the scripted reference (50 scenes).**
- Sequence: start, forward, grasp, approach, the scripted slide and 8 mm press, extract, withdraw.
- After each step, the model's Boolean prediction is compared with the measured state, both Boolean and
  robust.
- Exception: `pressing` after `extract` is reported only, as in SocketPress.

| Gate | Pass mark |
|---|---|
| E1, start and post-forward states as modelled | ≥ 49 |
| E2a, Boolean agreement after every step | ≥ 49 |
| E2b, robust state as modelled | ≥ 49 |
| E3, complete goal robustly met | ≥ 49 |
| E4, stabilized (rise at most 1 mm) | ≥ 49 |
| E5, the left arm never touches the peg or the right arm with 1 N or more | 50/50 |
| E6, the forward skill works again | ≥ 49 |

**X, the executive (50 scenes).**
- The frozen planner plans from the measured state after the forward skill, toward the extracted goal.
- The frozen executive runs the plan with `press_reach.bound()`.
- The hole is filled by a scripted stand-in in the learned interface: toward the press point at the hover
  height, then straight down; it reads the true positions.

| Gate | Pass mark |
|---|---|
| X1, completed with the goal | ≥ 49 |
| X2, stabilized | ≥ 49 |
| X3, no divergence | ≥ 49 |
| X4, the forward skill works again | ≥ 49 |
| X5, clear of the peg and the right arm (< 1 N) | 50/50 |

**XP, random exploration (50 scenes × 20 episodes = 1,000).**
- Uniform random decisions from the planner's handoff (the forward skill and the prefix by the executive,
  run once per scene), up to 40 decisions.
- Each episode stops where the executive would; there the contract is checked and the extraction run.

| Gate | Pass mark |
|---|---|
| Every handoff valid | all 1,000 |
| Contract-valid stops | ≥ 2 (0.2%) |

The 0.2% mark means about 50 valid random presses in the first 25,000 episodes of the proposed budget
(§7), if the policy stayed random. Reported beside it:
- zone and contact rates;
- every fence's breaks;
- the decisions where the two reward conditions differ;
- touches of the right arm or the peg;
- the extraction after each valid stop.

## 6. Videos (`scripts/press_reach_video.py`, scene 8100, after the evaluation)

Both are scripted.

1. **The complete forward and inverse.** It starts from the reset with the peg already in the right
   hand. The library is run with the scripted slide and 8 mm press in the hole, and the forward skill
   runs again at the end.
2. **Four panels through `extract`:**
   - A: the hand at rest;
   - B: the new waiting pose with no skill;
   - C: SocketPress's old 5 mm hover with no skill;
   - D: the scripted slide and press from the waiting pose.

Every frame shows:
- which arm acts;
- the six scores;
- the press force;
- the left arm–socket contact force;
- the socket's rise, shift and tilt;
- the left arm's clearance from the plate's footprint.

Each video is compared with W's and E's records.

## 7. The training proposal (not frozen; for your approval)

Written into the report, with the evaluation's results; nothing is trained until you approve it.
