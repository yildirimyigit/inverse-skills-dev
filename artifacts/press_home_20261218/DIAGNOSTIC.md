# SocketPress home correction: the drift diagnostic (protocol)

**Status:** FROZEN 2026-12-21, before any run on the diagnostic scenes (`frozen_diagnostic.json`). Nothing is
retrained. The frozen Method, the reward, the evaluation criteria and every earlier result stay as they are.

**Asked for (2026-12-21):**
1. Find whether the socket moves during `extract(peg,right)` or during `withdraw(left)`.
2. Compare the current controller with one that clears the left set-point's horizontal lead and keeps its
   vertical target.
3. Include option A's four learned presses, without retraining; scripted trials alone did not reproduce
   their extraction failures.
4. Score both home predicates, the original (20 mm) and the tightened (8.5 mm), under each controller.
   Report physical extraction, stabilization, contract satisfaction and complete restoration apart.
5. Decide whether the controller alone is enough, or whether the tightened predicate is needed as well.

## 1. What a quick look on debugging scenes showed (8000–8004; not used as evidence)

120 episodes: 4 scripted drags and learned seeds 1 and 3, under four controller variants. These
were exploration only and are not used as results.
- **The socket moves during `extract`.** `withdraw` moves it 0.1–0.2 mm.
- **Under the current controller** (averages): `extract` moves the socket 1.15 mm with no drag, and
  3.0 mm after a 12 mm drag along x. After learned seed 1's and seed 3's presses it moves 6.8–9.8 mm.
- **Part of the horizontal lead is what holds the hand still while it presses.**
  - The reference press hands over with a lead of about 3.7 mm toward the left arm (−y). After the lift,
    the lead settles at about 4.7 mm.
  - Clearing the lead moves the hand by about that much, and the socket with it: 4.3–6.8 mm during
    `extract` (averages per drag or run), even with no drag.
- **Clearing, then holding 20 or 40 control steps before the lift, does not help.** The socket moves
  2.2–3.6 mm during the hold, because the peg does not hold it in place.
- **So a third controller is tested:** it resets the lead to the reference press's lead, removing only
  the excess. On scene 8000 it moved the socket 1.1 mm (no drag) and 1.5 mm (learned seed 1) during
  `extract`.

## 2. Controllers (experimental, in `src/inverse_skills/envs/press_reach_clear.py`)

- **keep:** the domain's rule as it is. The left set-point keeps its last value, horizontal lead
  included.
- **clear** (the variant asked for): the horizontal lead is cleared (x and y become the left TCP's), and
  the vertical target is kept.
- **reference:** the horizontal lead is reset to `REFERENCE_LEAD_XY` = (−0.04, −3.66) mm, and the vertical
  target is kept. That value is the median lead of the scripted reference press, with no drag, at the
  handoff, over the 20 calibration scenes 9400–9419. It lies within x −0.78…0.52 mm and y −4.21…−3.51 mm.

Each is applied at the start of `extract(peg,right)`. That is the step after the press in the derived plan,
so it is the same after a learned press, the scripted press, or the scripted press with a drag. The press
itself, `withdraw`, the executive, the skills, the predicates and `press_reach.py` are unchanged.

## 3. Episodes (fresh scenes 9700–9719, used for nothing else)

The tightened predicate was fitted on 9400–9419, so it is not judged there.
- **Scripted (21 per scene and controller; 1,260 in all):** the calibration's trial. That is the forward skill, `grasp`,
  `approach`, the scripted 8 mm press, then a lateral drag of the left set-point and 20 held steps. The
  drags are none once, then 4, 8, 12 and 16 mm toward 0, 45, 90, 135 and 180 degrees. The calibration's
  other three directions almost never left a valid press state (28 of 480 trials). Then the executive
  runs `extract` and `withdraw`.
- **Learned (4 per scene and controller; 240 in all):** option A's main seeds 0–3, each with its selected checkpoint
  (its SHA-256 checked against its summary). Each runs the whole plan from the outside-plate handoff, as in
  Stage 4's "full" condition.
- **The same episode under every controller:** each scene, drag and run is run once per controller. The runs
  are identical up to `extract`, because the scene, the policy and the simulation are deterministic. The
  analysis checks this.
- **Both predicates on the same states:** the executive runs with the original predicate, as in option A.
  The tightened predicate is scored on the same states. No decision during or after the press reads
  `in_region(socket,home)`, so the physical run does not depend on it. The analysis checks that the two
  predicates agree where the executive does read it: the measured start and the press's start.

## 4. Measures and criteria (fixed now)

Per episode, for each controller:
- **Where the socket moves:** its horizontal displacement over the controller's handover (the hold, if
  any), over `extract` (all its calls), and over `withdraw`.
- **Physical extraction:** every planned step succeeded, and the goal without `in_region(socket,home)` is
  robustly met at the end.
- **Stabilization:** the socket rises at most 1 mm in the first lift.
- **The forward skill again:** it runs whenever the extraction worked, and its effects must robustly hold.
- **Physically restored:** all three of the above.
- **Contract (per predicate):** at the handoff to `extract`, before the controller acts, the target and
  every fence are robustly held.
- **Complete goal (per predicate):** every goal literal is robustly met at the end.
- **Restored (per predicate):** the complete goal is met, and the episode is physically restored.

A controller and predicate pair is **sufficient** if all of these hold:
- **Sound:** where the contract holds, at least 98% of scripted and 95% of learned episodes are
  physically restored.
- **Coherent:** where the contract holds, at least 98% of scripted and 95% of learned episodes are
  restored.
- **Enough episodes:** the contract holds in at least 50 scripted and 20 learned episodes. Otherwise the
  pair cannot be assessed.
- **The reference:** the scripted press without a drag holds the contract and is restored in at least
  19 of the 20 scenes.

The thresholds are H1's and H4's. **The recommendation** is the smallest sufficient pair, in this order:
1. no change;
2. clear alone;
3. reference alone;
4. the tightened predicate alone;
5. clear with the tightened predicate;
6. reference with the tightened predicate.

Every pair's table is reported, sufficient or not.

## 5. What follows

The findings and a recommended correction are reported before anything else. A confirmatory run on other
fresh scenes, and any retraining, would need your approval.
