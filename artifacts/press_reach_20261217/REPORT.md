# SocketPress with a reaching handoff: scripted feasibility and the revised learning problem (2026-12-17)

**Outcome:**
- The new handoff works physically. The waiting hand gives no passive support in any of the 50
  evaluation scenes, and without the missing skill the extraction fails in all 50.
- The scripted press restores the complete goal in all 50, and so does the frozen executive running the
  planner's plan with a scripted stand-in in the hole.
- Stages 1 and 2, run again, give the same operator, plan, target and fences as SocketPress.
- Random exploration from the new handoff found no valid press: none of 1,000 random episodes ended in
  a press with every fence held. That is the main risk for training (§6, §8).
- Three of the four parts pass every gate (W, E, X); **part XP fails its gate** (0 valid presses, the mark was at least 2). Nothing has been trained. The Method and every SocketPress file are unchanged.

**Commits:** d1a819d (the freeze, before any evaluation scene ran) and this commit (the results).
**Protocol:** PROTOCOL.md. **Calibration record:** calibration/. **Records:** evaluation/, stage12/.

## 1. What changed, and what did not

Everything that changes is in `src/inverse_skills/envs/press_reach.py`:

| | SocketPress (Stages 0–4) | Now |
|---|---|---|
| Where `approach(socket,left)` leaves the hand | 5 mm above the press point | the waiting pose: 165 mm back toward the left arm, 5 mm above plate level, every arm link at least 20 mm outside the plate's footprint |
| `tcp_near(socket,left)` | within 6 cm of the press point | within 20 cm: the socket's working vicinity (approved 2026-12-17) |
| The learned skill's interface | 5/5/25 mm per unit action, 3-D lead 8 mm, one action per control step, 40 steps | 25/25/10 mm per unit action, lateral lead 25 mm, vertical lead 8 mm, each action held 5 control steps, 40 decisions (200 control steps) |

**Unchanged:**
- the scene, the other five predicates, the symbolic library and domain, and the scripted motions;
- the press executive: it runs unchanged, and `press_reach.bound()` hands it the new predicates,
  interface, approach and decision budget;
- the Method: the planner, the extractor, signed literals, robust judging and `hole_reward`.

**Evidence that nothing else changed:**
- `tests/test_press_reach.py` checks that every file SocketPress Stages 3–4 froze still has its hash, and
  that only `tcp_near` differs between the two registries.
- All 376 tests pass: the 367 earlier ones and the 9 new.

## 2. `tcp_near` and `approach`: the review you asked for

**Not compatible as they were.** At the waiting pose (167 mm from the press point) the 6 cm `tcp_near`
reads 0.0. Then:
- `approach` would fail its own effect check (+`tcp_near`), so the executive would stop the plan there;
- the planner would plan from a different state, so the target, fences and handoff would change.

**The change, approved by you:** `tcp_near` = 0.20 m − the hand's distance from the press point, with
temperature 10 mm.
- Robustly true at 193 mm or less; robustly false at 207 mm or more.
- At the waiting pose it reads 1.00, in 50/50 scenes. At rest (362 mm or more away), where the forward
  skill starts and `withdraw` ends, it reads 0.00.
- The implication `pressing → tcp_near` still holds.

**`approach` and `withdraw`:**
- `approach` keeps its symbols (needs ¬`tcp_near`, makes `tcp_near` true); only its physical goal moved.
- `withdraw` is unchanged.
- In part E the model's prediction after every step matched the measured state in 50/50 scenes, both
  Boolean and robust (§4).

## 3. No passive support, and no restoration without the skill (part W, scenes 8100–8149)

Per scene:
- (a) forward, grasp, extract, with the left hand at rest;
- (b) forward, grasp, approach to the waiting pose, extract, withdraw, with no skill in between.

Every physics substep of both lifts (500 per lift) was watched for contact between any left-arm link and
the socket or the peg.

| Gate | Result | Pass mark |
|---|---|---|
| W1, the waiting pose is valid: `tcp_near` robustly true, `pressing` robustly false, every arm link ≥ 10 mm outside the footprint, the TCP within 4 mm of the waiting point | **50/50**: clearance 21.6–22.3 mm (link6 closest), TCP 2.7 mm or less off the waiting point | 50/50 |
| W2a, zero contact impulse between the left arm and the socket or the peg, in every substep of (b)'s lift | **50/50** | 50/50 |
| W2b, (b)'s largest rise within 1 mm of (a)'s on the same scene | **50/50**: they differ by 0.04 mm at most; the rises are 147.09–147.50 mm from the waiting pose and 147.09–147.49 mm from rest | 50/50 |
| W3, after (b) the complete goal is not met and the socket was not held down | **50/50**: the goal was met in 0, held down in 0. Each time `above`, `in_region(socket,home)` and ¬`in_socket` were unmet: the socket was lifted with the peg still in it. | 50/50 |

**So the stationary hand at the waiting pose plays no physical part in the extraction:**
- it never touches the socket or the peg;
- the socket's lift is the lift with the hand far away;
- without the missing skill, restoration fails every time.

For comparison, SocketPress's old 5 mm hover with no skill let the socket rise only 15.8–18.4 mm, and met
the complete goal in 26 of 50 test scenes (Stages 3–4).

## 4. The scripted reference (part E) and the executive (part X), scenes 8100–8149

**E:** start, forward, grasp, approach, the scripted slide and 8 mm press, extract, withdraw, then the
forward skill again.

| Gate | Result | Pass mark |
|---|---|---|
| E1, start and post-forward states as modelled | **50/50** | ≥ 49 |
| E2a, Boolean agreement with the model after every step | **50/50** | ≥ 49 |
| E2b, robust state as modelled (`pressing` after `extract` only reported) | **50/50** | ≥ 49 |
| E3, complete goal robustly met | **50/50** | ≥ 49 |
| E4, stabilized (rise ≤ 1 mm) | **50/50**: largest rise 0.0 mm | ≥ 49 |
| E5, the left arm never touches the peg or the right arm (≥ 1 N) | **50/50** | 50/50 |
| E6, the forward skill works again | **50/50** | ≥ 49 |

**Reported:**
- press force 26.9–32.7 N;
- the slide and the press together took 47 control steps; the slide itself makes no contact (`calibration/slide_diag.py`);
- the socket moved 1.7–3.8 mm sideways during the slide and press, which comes from the press at the
  press point (SocketPress's own press primitive), not from the slide;
- `pressing` after `extract`: robustly true in 41, uncertain in 9, true in the Boolean sense in 50.

**X:** the frozen planner plans from the measured state after the forward skill, toward the extracted
goal. The frozen executive runs the plan with `press_reach.bound()`. The hole is filled by a scripted
stand-in in the new interface: toward the press point at the hover height, then down; it reads the true
positions.

| Gate | Result | Pass mark |
|---|---|---|
| X1, completed with the complete goal | **50/50** | ≥ 49 |
| X2, stabilized | **50/50** | ≥ 49 |
| X3, no divergence between model and world | **50/50** | ≥ 49 |
| X4, the forward skill works again | **50/50** | ≥ 49 |
| X5, the left arm never touches the peg or the right arm | **50/50** | 50/50 |

**Also in X:**
- the plan was `grasp → approach → HOLE[pressing] → extract → withdraw` on every scene, and its hole spec
  equals Stage 2's in 50/50;
- the stand-in reached the target in 7 decisions every time, in one attempt.

## 5. Stages 1 and 2 again (scenes 8300–8319 and 8400–8409; run before the freeze)

**Stage 1**, the frozen min_max extractor on 20 fresh demonstrations, gives the designed operator:
- Pre = {`above`, `grasped`, `in_region(socket,home)`, ¬`in_socket`, ¬`pressing`, ¬`tcp_near`}
- Eff = {+`in_socket`, ¬`above`, ¬`grasped`}
- G = Pre, and every score was robust in every demonstration. With 20 cm, `tcp_near` read 0.000 at every
  start and end.

**Stage 2**, the frozen planner, gives on all 10 scenes:
- the plan `grasp → approach → HOLE[pressing] → extract → withdraw`;
- target +`pressing(socket,left)`;
- fences `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)` and `tcp_near(socket,left)`,
  with no negative fences;
- handoff: those four robustly hold and `pressing` is robustly false.

The hole spec equals SocketPress's symbol for symbol. The library alone has no plan. The cheaper
`HOLE[above]` (`grasp → HOLE[above]`) is again refused by the upstream preference.

**What changed is where `approach` leaves the hand, not what the planner asks of the skill.**

## 6. Exploration, and the interface

**Calibration** (PROTOCOL §3; scenes 8010–8029; 200 random episodes per candidate; `calibration/`):

| Interface | Valid presses / 200 episodes |
|---|---|
| SocketPress's (5/5/25 mm, 40 steps) | 0; it never reached the press zone |
| 8 other candidates (larger steps, longer horizons, actions held 5 or 10 steps) | 0 or 1 each, 3 in total |
| Two limits on where the set-point may go | 0; refused, since they kept the hand near the right arm |

The chosen interface (K5) is the one in §1. Each value has a physical reason (PROTOCOL §3):
- the vertical lead stays at SocketPress's 8 mm, since it bounds the press force;
- a 25 mm lateral lead moves the arm about 9 mm per control step, so the 167 mm reach takes about 4
  decisions;
- holding each action 5 control steps (4 decisions a second) matches `pressing`'s 3-step force window,
  and it doubled visits to the press zone;
- 40 decisions is about 6 times what the scripted stand-in needs.

**Evaluation, part XP** (scenes 8200–8249, 20 uniform random episodes each, 1,000 in total):

| Measure | Result |
|---|---|
| Every handoff valid | 1,000/1,000 |
| The hand reached the press zone (within 20 mm) | 90 (9.0%) |
| Any contact with the plate or socket | 217 (21.7%) |
| Contact inside the press zone | 23 (2.3%) |
| `pressing` robustly true, so the executive would stop | 4 (0.4%) |
| **…with every fence held: contract-valid (gate: ≥ 2)** | **0: FAIL** |
| Fences not held at those 4 stops | `in_socket` 4, `in_region(socket,home)` 3, `grasped` 2 |

Episodes with a fence robustly broken at some decision:

| Fence | Episodes |
|---|---|
| `tcp_near` (the hand beyond 20 cm) | 953 |
| `in_region(socket,home)` | 94 |
| `grasped` | 89 |
| `in_socket` | 10 |

**The two reward conditions differ** (a fence term is nonzero) in 987 of the 1,000 episodes, and in
26,187 decisions in all. In Stages 3–4 they differed on 2 steps out of 480,000.

**The left arm touched** the right arm (more than 1 N) in 200 episodes, and the peg in 22.

**What this means for training:**

- **By the gate fixed in advance, random exploration does not find a valid press from the new handoff.**
  The target alone is reached in 0.4% of random episodes. Each such press came from the arm disturbing
  the peg or the socket, so each broke a fence. The calibration agrees: 3 valid presses in 2,000
  episodes across all candidates.
- **The fences are now active almost all the time,** unlike in Stages 3–4. With fences, the reward
  penalizes leaving the 20 cm vicinity, knocking the peg, hitting the right arm and dragging the socket;
  fence-free, it does not. The comparison between the two conditions can therefore show something this
  time.
- **For plain SAC, both conditions start without a valid example of the target.**
  - The main runs see the fences' penalties at once. They should learn early to stay near the plate and
    clear of the right arm, but nothing rewards them for finding the press point until they press there
    without disturbing anything.
  - The fence-free runs see the target's term in about 0.4% of episodes, always from presses that
    disturb the socket or peg.
- **Whether SAC finds the press anyway cannot be told from random exploration.** §8 proposes a bounded
  way to find out, and the alternatives.

## 7. The revised learning specification

| | Value | Source |
|---|---|---|
| Target | +`pressing(socket,left)` | derived by the frozen planner (Stage 2) |
| Fences, all kept true | `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)`, `tcp_near(socket,left)` (20 cm) | derived |
| Handoff conditions | the four fences robustly hold; `pressing` robustly false | derived |
| Prefix; suffix | `grasp`, `approach`; `extract`, `withdraw` | derived |
| Where the handoff leaves the hand | the waiting pose (§1) | the library's `approach` (designed) |
| Reward, per decision | R = (2V_pressing − 1) + Σ over the four fences of min(0, 2V_f − 1): `hole_reward`, unchanged | the frozen formulation |
| Fence-free reward | R = 2V_pressing − 1: the same call with no fences | the ablation |
| Observation, 8 numbers | as in Stage 3: the target's margin over its temperature; the left TCP minus the press point (5 cm units; (0, −3.3, +0.1) at the waiting pose); the force `pressing` reads (20 N units); the socket minus home (2 cm units) | designed (unchanged) |
| Action, 3 numbers in [−1, 1] | `press_reach.act`: held 5 control steps; 25/25/10 mm per control step; lateral lead 25 mm, vertical lead 8 mm; the gripper stays closed; the right arm keeps its set-point | designed (§6) |
| Episode | 40 decisions; never terminated, truncated at 40; the executive stops the skill at its first robust target | designed |
| Handoff in training | the forward skill and the prefix by the executive, cached per training scene; fresh in validation and test; an invalid handoff is re-rolled, at most 5 tries | as Stage 3 |

**There is no other reward term:** no shaping, no bonus, no penalty. The scene's own reward is zero. The
fence-free condition differs only in the fence terms.

**Not implemented yet:** the training environment, the training script and the Stage 4 script. They would
be:
- a subclass of `press_hole_env.PressHoleEnv`, which stays unchanged, using `press_reach`'s registry,
  prefix execution and interface;
- Stage 3's seven tests repeated for it, before any training: the observation recomputed, the reward
  equal to `hole_reward`, fence-free differing only in the fence terms, truncation at 40 decisions, and
  the cached handoff restoring the fresh one.

## 8. Training proposal (for your approval; nothing is frozen or run)

**Part XP failed its gate.** Your rule from Stage 0 is to verify that random exploration finds the target
and a valid contract before freezing a training protocol, and it did not (§6). So this is a decision
for you, between two ways forward.

**A. A bounded test of plain SAC (my recommendation).**
- The protocol below, unchanged for both conditions. Its futility rule ends a run at 300,000 decisions if
  it has never reached the target with every fence held.
- If every run stops there, the cost is about 17 hours (two batches of four), and we learn that the plain
  formulation does not discover this press.
- If some runs discover it, they continue up to the budget.
- **Either outcome is informative.** The fence-free runs see the target's reward only from presses that
  disturb the socket or the peg (§6), so they may learn exactly such a press. The main runs are
  penalized for those presses.

**B. An exploration aid first:** a curriculum on the waiting distance (as SocketPeg v2), gSDE, or
scripted episodes in the replay buffer. Each would change the learning setup, not the reward, and each
needs its own design and pre-check like this stage.

I recommend A, because it tests the formulation as it stands on the harder problem, and the futility
rule bounds the cost. B stays available with A's data in hand.

The rest of this section is the protocol for A.

**Conditions:** the same for both, apart from the reward's fence terms.

| Condition | Runs | Reward |
|---|---|---|
| With fences, the main runs | SAC seeds 0–3 | `hole_reward` with the four fences |
| Fence-free, the ablation | SAC seeds 0–3 | `hole_reward` with no fences |

**SAC (stable-baselines3 2.8.0, MlpPolicy):**
- learning starts at 10,000 decisions (250 random episodes; it was 1,000 control steps). With random
  episodes reaching the target only 0.4% of the time, 1,000 would hold almost none;
- batch 256; one gradient step per decision; buffer 1,000,000; γ 0.99; entropy coefficient automatic;
  other settings default;
- CUDA, one CPU thread.

**Scenes, none used before:** training 9000–9031 (cached handoffs); validation 9100–9119 (fresh);
test 9200–9249 (fresh); Stage 4's learned-operator extraction 9300–9309.

**Budget:** at most 1,000,000 decisions per run, which is 5,000,000 control steps. Stage 3 used 60,000
control steps per run, so this is 83 times as many.

**Validation:**
- every 25,000 decisions, on 20 scenes with fresh handoffs;
- the policy runs until the executive's stop. C_exec = the share of episodes where, at that stop, every
  fence robustly holds; a target never reached counts as a failure;
- every checkpoint is kept.

**Stopping rules, the same for all eight runs:**
- **Success:** stop after 3 consecutive validations with C_exec ≥ 0.95.
- **Futility:** stop at 300,000 decisions if no training episode has yet reached the target with every
  fence held. The run is recorded as "never discovered".
- **Budget:** otherwise stop at 1,000,000 decisions.

**Selection and test:**
- the highest validation C_exec, the earliest checkpoint among equals;
- pass mark: C_exec ≥ 0.9, as before;
- the test runs once, with the selected checkpoint.

**Stage 4**, as before, on the 50 test scenes:
- the full inverse with the complete goal G;
- stabilization (rise ≤ 1 mm);
- the learned operator extracted and put back;
- the positive-only goal;
- references: the scripted slide and press; extraction from the waiting pose with no skill.

**Time:**
- About 0.1 s per decision: 5 control steps and one gradient step.
- So about 28 hours per run for 1,000,000 decisions, validation included.
- At 4 runs at a time (the laptop's limit is 5), main runs first, about 2.5 days in all if no run stops
  early.

**The risk, stated in advance:**
- Random exploration found no valid press in 1,000 episodes (§6), and SAC begins close to random.
- With fences, the `tcp_near` term penalizes leaving the 20 cm vicinity. 95% of random episodes
  do that, so the main runs will learn early to stay near the plate. That is the frozen fence term, not
  added shaping.
- The fence-free runs get no such signal. They may explore further away, and they may fail to discover
  the press at all.
- So the comparison is no longer only about collateral damage (dragging the socket, hitting the right
  arm). It also tests whether the fences' bounds help exploration. The report will say so.

**If every run stops as "never discovered",** I would come back with a design for B, with its own
pre-check, before any further training.

## 9. Videos (local only; checksums in `video/README.md`)

Both are on evaluation scene 8100, both are SCRIPTED, and both match W's and E's records for that scene.

1. `/workspace/inverse-skills-dev/artifacts/press_reach_20261217/video/scripted_forward_inverse_seed8100.mp4`
   (16.8 s). From the reset, with the peg in the right hand:
   - the forward skill;
   - grasp → approach to the waiting pose → the scripted slide and 8 mm press → extract → withdraw;
   - the forward skill again.

   Still sheet: `.../scripted_forward_inverse_seed8100_sheet.png`.
2. `/workspace/inverse-skills-dev/artifacts/press_reach_20261217/video/unsupported_comparison_seed8100.mp4`
   (5.0 s, 2×2 grid, the lifts at half speed):
   - A: the hand at rest; the socket rises 147.09 mm;
   - B: the hand at the new waiting pose, no skill; 147.10 mm, 0.0 N of left arm–socket contact, 18–22 mm
     clearance throughout;
   - C: the old 5 mm hover, no skill; 17.99 mm, which is the passive support the revision removes;
   - D: the scripted slide and press; 0.0 mm.

   Still sheet: `.../unsupported_comparison_seed8100_sheet.png`.

Every frame shows:
- which arm acts;
- the six scores;
- the press force;
- the left arm–socket contact force;
- the socket's rise, shift and tilt;
- the arm's clearance from the plate.

## 10. Limits and points for your review

1. **`tcp_near`'s meaning has changed.** In the paper it should read "within the socket's working
   vicinity (20 cm)", not "at the press point". Its value at the forward skill's start, and so the
   restoration goal, is unchanged.
2. **The `pressing` reading still drops during the lift while the socket stays down,** as in SocketPress.
   It is the reason `pressing` after `extract` is only reported (§4).
3. **The clearance is checked with axis-aligned bounding boxes,** which overstate the arm's size. W2a's
   contact check is the direct evidence.
4. **The waiting pose's 20 mm clearance and 165 mm offset were set on debugging scenes 8000–8004 and
   scene 6000's geometry,** and then held on all 50 evaluation scenes (21.6–22.3 mm).
5. **The scripted stand-in in X reads the true positions;** it shows that the interface can do the
   press, not that a policy will learn it.
6. **The evaluation shows the new learning problem is not trivial,** but nothing here says SAC will solve
   it. §8's futility rule bounds the cost of finding out.
