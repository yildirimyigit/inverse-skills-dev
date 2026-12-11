# Bimanual (SocketPeg-v1): status, the frozen values, and the direct baseline's cost

First written 2026-12-10, revised twice the same day.

**Approved (2026-12-10).** §3 is approved **except the layout (§3.4)**: the physics, numerics,
geometry, predicate thresholds, learning specification, training protocol and evaluation criteria.
The layout waits for the confirmed FR3 arrangement. If the layout changes, the physical and symbolic
feasibility are revalidated before the protocol is frozen and the four seeds are trained.

Nothing is trained yet. The refused holes and the direct baseline are not to be built for now.

**Correction (2026-12-10).** The first version's §4 called both refused contracts "close to
unsatisfiable". A follow-up check shows that one of them, {¬in_socket(peg)}, can be met by a
two-arm controller (10/10). See `BIMANUAL_REFUSED.md`, which replaces that section.

## 1. Built (new files; the Method and the earlier domains untouched)

Committed in 00aebf7 and 936bcfa.

**`src/inverse_skills/envs/`:**
- `socket_env.py`: the scene;
- `socket_predicates.py`: 8 predicates, all relative to the objects;
- `socket_primitives.py`: the scripted library; one hand moves, the other holds where it is;
- `socket_domain.py`: the symbolic library;
- `socket_skill_io.py`: what the securing skill observes and how it acts;
- `socket_executive.py`: as Stow's;
- `socket_hole_env.py`: as Stow's, with cached handoffs for training and fresh ones for validation
  and test.

**Scripts and tests:**
- `scripts/`: `socket_stage0_gate.py`, `socket_stage1_extract.py`, `socket_stage2_plan.py`;
- `tests/test_socket_domain.py`: 6 tests.

## 2. Results so far

- **Stage 1:** the frozen extractor gives exactly the designed goal (8 signed literals).
- **Stage 2:** on every scene the plan is
  approach(socket,left) → HOLE[secured(socket,left)] → extract → place → retreat(right) → release(socket,left).
  - With the library alone there is no plan.
  - With the scripted grasp added, the full plan is found without a hole.
- **End to end:** the scripted reference, acting through the skill's own interface, restored the
  complete goal. The hole's target held at step 16 of 40.
- **Stage 0, confirming run** (`artifacts/socket/stage0_gate_calibrated.json`):
  - unsecured extraction moved the socket off home in 10/10 scenes;
  - secured and then extracted, the scene was restored in 10/10;
  - at ManiSkill's default numerics, 0/3.
- **Does `secured` predict a successful extraction?** 288 extractions from imperfect grips:

  | `secured` verdict | Extractions | Extraction succeeded |
  |---|---|---|
  | robustly true | 153 | **153** |
  | uncertain (the 4–6 N band, where the physics is itself borderline) | 62 | 58 |
  | robustly false | 73 | 24 |

  No failing grip is ever robustly secured, and contact alone never makes it true. These grips are
  scripted. §3.7 re-checks the same relation on the learned grips.
- **The refused holes:** see `BIMANUAL_REFUSED.md`. Neither is physically impossible.
  - Physically, the right arm alone cannot extract the peg without lifting the socket.
  - The two-arm alternatives fail only through the derived fences, judged where the target first
    holds:
    - {¬in_socket(peg)}: met 10/10 by a release-first controller;
    - {in_region(peg,src)}: 0/10 at the stop, on gripper_open(right) alone, although the same
      controller restores the complete goal 10/10.
  - Nothing is claimed about how hard either would be to learn.

## 3. The values to freeze: please approve

Robust thresholds follow from the score 0.5(1 + tanh(margin/T)): robustly true at margin ≥ 0.693 T
(score ≥ 0.8), robustly false at margin ≤ −0.693 T (score ≤ 0.2).

### 3.1 Physics (`socket_env.py`)

| Parameter | Value |
|---|---|
| Friction, pads and walls against the peg (static = dynamic; restitution 0) | 0.5 |
| Friction, socket base against the table | 0.5 |
| Socket mass | 0.4 kg (weight 3.9 N) |
| Pad spring, each of 2 pads | 5000 N/m, damping 20 N·s/m, force limit 1000 N |
| Pad preload | 2 mm, so about 10 N per pad. Measured: 9.5 N |
| Clip retention, 2μ·k·preload | 10 N, **2.5 times the socket's weight** |
| Pad travel | −4 to +3 mm (left) and −3 to +4 mm (right); joint friction 0 |
| Peg | 20 × 20 × 120 mm with a 10 mm-radius rounded tip, density 1000 kg/m³ (48 g) |

### 3.2 Numerics, and the frequency sensitivity to report

| Parameter | Value |
|---|---|
| Simulation | 500 Hz, 50 solver position iterations, CPU |
| Control | 20 Hz (25 simulation steps per control step), `pd_ee_delta_pos` for both arms, ManiSkill's default gains |

**Sensitivity, reconciled (2026-12-10).** Each table has one denominator per setting, and each
number has a recorded source:
- `sensitivity.py` and `sensitivity.json`;
- the earlier version of this table, which mixed 6, 16 and 20, is replaced.

**The frozen environment, the same 10 scenes (0–9) at each setting; only the frequency and the
iterations change:**

| Setting | Peg robustly inserted | Pad force on the peg | Unsecured extraction lifts the socket (≥ 10 mm) | Secured extraction succeeds (peg robustly out, socket robustly home) | Secured: largest rise |
|---|---|---|---|---|---|
| 100 Hz / 15 iterations (ManiSkill default) | 10/10 | 1.0–1.1 N | **0/10** | 10/10 | 0.3 mm |
| **500 Hz / 50 iterations (frozen)** | 10/10 | 9.4–9.6 N | **10/10** | 10/10 | 2.6 mm |
| 1000 Hz / 100 iterations | 7/10 | 9.9–10.1 N (0 N in the scene where the peg never reached the pads) | 9/10 | 9/10 | 7.7 mm |

- The nominal pad force is k × preload = 10 N.
- **At 1000 Hz, the scripted insertion was tuned at 500 Hz:**
  - it left the peg robustly inserted in 7 scenes, partly inserted but gripped by the pads in 2, and
    not inserted in 1;
  - wherever the pads gripped the peg, the unsecured lift happened (9/9).
- **The 1000 Hz secured failure (scene 3) depends on the episode before it, not on the setting:**
  - run with the scene rebuilt (`reconfigure`), the same extraction succeeds;
  - see "the reset" below.

**The feasibility spike's environment, the same 6 configurations (3 socket positions × 2 seeds) at
each setting** (`spike_*.json`, re-tabulated; nothing rerun):

| Setting | Unsecured extraction lifts the socket | Secured extraction, functional* | Secured: largest rise |
|---|---|---|---|
| 100 Hz / 15 | **0/6** | 6/6 | 1.0 mm |
| 500 Hz / 50 | 6/6 | 6/6 | 3.4 mm |
| 1000 Hz / 100 | 6/6 | 6/6 | 4.1 mm |

\*Functional: the peg came out, the socket rose less than 10 mm and ended within 5 mm of home.

**What to say in the paper:**
- **At ManiSkill's default numerics the solver has not converged.** The light pads press with about
  1 N of their 10 N, the clip barely grips, and the unsecured lift disappears (0/10). This is a solver
  artifact, not physics.
- **At 500 Hz / 50 the pad force is within 6% of the spring's.** The outcomes agree with 1000 Hz / 100
  wherever the peg was inserted: the unsecured lift, the secured success, and the pad force within
  0.7 N.
- **500 Hz / 50 is the lowest setting tested at which this holds.** Report the setting and both
  tables.
- **Wording changes:**
  - "the results equal those at 1000 Hz" becomes "the outcomes agree";
  - "the pad force matches the spring" becomes "within 6%".

### 3.3 Geometry (`socket_env.py`)

| Part | Value |
|---|---|
| Socket | 60 × 60 mm base, 10 mm floor, walls up to 45 mm, a hole of 44 (x) × 24 (y) mm |
| Pads | capsules of radius 4 mm, 16 mm long along y, centred 30 mm above the base |
| Rack | fixed (kinematic); 2 mm clearance around the peg; walls 5 mm thick and 40 mm high |

### 3.4 Placement and layout: pending your FR3 arrangement

| Parameter | Value |
|---|---|
| Robot bases, layout "facing" | left (0, −0.75, 0) facing +y; right (0, +0.75, 0) facing −y |
| Socket position | x uniform in [−0.08, 0.08] m, y uniform in [0, 0.05] m |
| Rack position | the socket + (0, 0.15) m, each axis ± 0.01 m (uniform) |
| Left arm start | joints (0, 0.6, 0, −2.3, 0, 3.7, π/4), gripper open |
| Left grasp point | the socket's origin + (0, −12, 27.5) mm |
| Left approach | along (0, 0.707, −0.707), so 45° down; the pre-grasp is 6 cm back along it |

### 3.5 Predicates (`socket_predicates.py`, calibrated on Stage 0)

| Predicate | Margin, over its temperature | Robustly true | Robustly false |
|---|---|---|---|
| in_socket(peg) | min( (5 mm − tip's offset from the socket's axis) / 2 mm, (the walls' top − tip height) / 4 mm ) | offset ≤ 3.6 mm and tip ≥ 2.8 mm below the walls' top | offset ≥ 6.4 mm, or tip ≥ 2.8 mm above the walls' top |
| in_region(peg,src) | min( (6 mm − tip's offset from the rack's centre) / 2 mm, (15 mm − tip height) / 5 mm ) | offset ≤ 4.6 mm and tip ≤ 11.5 mm | offset ≥ 7.4 mm, or tip ≥ 18.5 mm |
| in_region(socket,home) | (20 mm − largest per-axis shift from home) / 10 mm | shift ≤ 13.1 mm | shift ≥ 26.9 mm |
| secured(socket,left) | min( (25 mm − left hand's distance from the grasp point) / 5 mm, (weaker finger's pinch − 5 N) / 1.5 N ) | distance ≤ 21.5 mm **and** both fingers ≥ 6.0 N | distance ≥ 28.5 mm, or a finger ≤ 4.0 N |
| tcp_near(socket,left) | (80 mm − distance from the grasp point) / 10 mm | ≤ 73.1 mm | ≥ 86.9 mm |
| tcp_near(peg,right) | (50 mm − distance from the peg's grasp point, 20 mm below its top) / 10 mm | ≤ 43.1 mm | ≥ 56.9 mm |
| gripper_open(left), gripper_open(right) | (opening − 70 mm) / 4 mm | ≥ 72.8 mm | ≤ 67.2 mm |

### 3.6 The securing skill's learning problem

Derived by the planner (`artifacts/socket/hole_spec.json`).

| Item | Value |
|---|---|
| Target | secured(socket,left) |
| Fences | in_region(socket,home), in_socket(peg) |
| Prefix | forward insertion; then approach(socket,left), so the left hand starts at the pre-grasp |
| Handoff conditions (robust) | true: gripper_open(left), in_region(socket,home), in_socket(peg), tcp_near(socket,left); false: secured(socket,left) |
| Invalid handoff | re-rolled at seed + 10,000·k, at most 5 tries |
| Reward | restoration.hole_reward, unchanged: (2V_secured − 1) + Σ over fences of min(0, 2V_fence − 1) |
| Observation, 10-D | target margin/T; left hand's offset from the grasp point / 5 cm (3); opening / 8 cm; the two pinch forces / 20 N; the socket's shift from home / 2 cm (3) |
| Action, 4-D | left hand Δxyz, at most 2.5 cm per step; gripper command in [−1, 1] (continuous, so partial grips are possible); the right arm holds |
| Episode | 40 steps in training. In execution the skill stops when the target robustly holds, at most 40 steps; up to 3 attempts |

**The action space is our design decision, not the planner's.**
- **What the planner derives:** the target, the start, the fences and the handoff conditions. It does
  not decide which actuators the skill may use.
- **What we chose:**
  - We gave the securing skill the left arm only, the arm named in its target literal.
  - The right arm holds its position throughout.
- **To state in the paper:** this is an experimental design choice, alongside the observation.
- **Its consequence for the refused holes:** a skill for either of them would need both arms, by the
  physics of BIMANUAL_REFUSED §1, so it would need a different, two-arm interface.

### 3.7 Training and evaluation: frozen before training

**Training (the Drawer grasp protocol, as in Round 2):**
- SAC (stable-baselines3 2.8.0): learning starts at 1,000; batch 256; one gradient step per step;
  other settings default;
- SAC seeds 0–3, 30,000 interactions each, at most 4 runs at once;
- scenes: training 0–31 (cached handoffs); validation 500–519; test 1000–1049 (fresh handoffs).
  - Validation, test and the extraction seeds below have never been used for this task.
  - The training scenes include Stage 0's scripted gate scenes 0–9, as Drawer's did.
  - Already used: 0–9, 100–105, 200–209, 300–304, 400–409;
- validation every 2,500 interactions, with a checkpoint kept at each;
- **selection:** the highest validation contract at the stopping point (target and fences robust
  where the executive stops), the earliest among equals. Complete restoration on validation is
  recorded at every checkpoint and is never used for selection.

**Evaluation on the test scenes 1000–1049, by the selected policy of each seed:**

| Measure | Pass mark (Stow's) |
|---|---|
| Stage 3: the skill's contract at the stop | selected validation contract ≥ 0.9 |
| Stage 4, "full": the planned inverse with the learned securing, complete goal robust | ≥ 0.8 |
| Stage 4, "relearned": the learned operator extracted (seeds 600–609) and planned with no hole | ≥ 0.8, and its extracted effects contain secured |
| Stage 4, "library only" | reported (expected: no plan) |
| Stage 4, "scripted grasp" | reported, as the reference |
| **Does `secured` predict extraction, for learned grips?** For every learned securing the executive accepts: is the peg out and the socket robustly home after extract? Also the count of learned grips that end uncertain | reported; any failure after a robustly secured grip is flagged in the report |
| Learning efficiency | the first validation ≥ 90%, for the contract and for complete restoration |
| Physical checks | the socket's largest shift during securing; the peak pinch force |

**Expected cost:**
- training: about 0.5 h per seed, all 4 together in about 1 h;
- Stage 4 and the complete-restoration curves: about 2 h.

### 3.8 Approval status

1. The physics and numerics (§3.1–3.2): approved 2026-12-10.
2. The predicate thresholds (§3.5): approved.
3. The learning problem, training protocol and evaluation (§3.6–3.7): approved.
4. The layout (§3.4): **kept as "facing"** (your decision, 2026-12-11: the simulation proceeds
   independently of any real-robot transfer). The feasibility recheck after the reset fix passed, and
   the protocol is frozen in `socketpeg_20261211/PROTOCOL.md`.

### 3.9 The reset: to fix when the protocol is frozen (found 2026-12-10)

**The problem.** `socket_primitives.reset` calls `env.reset(seed)` without rebuilding the scene. The
contact solver's caches therefore carry over from one episode to the next, and an episode can depend
on the one before it. Drawer met the same problem in October and fixed it with `reconfigure`
(`motion.reset`).

**Evidence** (scratch checks, nothing recorded as a result):

| Setting | Episode order | Secured extraction after an unsecured one, same scene | Outcome changed? |
|---|---|---|---|
| 1000 Hz / 100 | not rebuilt | scene 3: socket off home (0.05) | **yes**: rebuilt, home 0.97 |
| 500 Hz / 50 (frozen) | not rebuilt / rebuilt | scenes 0–4 | **no**: every score within 0.001 |

**The fix, before training:**
- `socket_primitives.reset` passes `reconfigure`, as Drawer does. Every validation and test episode
  then depends only on its seed.
- Rerun Stage 0's confirming checks and Stage 2 (about 30 min) under the fixed reset, as part of the
  freeze, together with the layout revalidation.
- The committed Stage 0–2 records stay as they are.
- No approved value changes.

**Status (2026-12-11): the fix is applied, approved by you.** `socket_primitives.reset` now passes
`reconfigure`. Regression test: `tests/test_socket_reset.py`.
- The test runs scene 3 on a fresh environment, then again after a different episode (scene 7,
  insertion and an unsecured extraction). It compares the full simulator state right after the
  reset and after the same insertion.
- **On the old reset it fails.** The state right after the reset was identical, but after the
  insertion it differed by up to 9 mm.
- **On the fixed reset** both states are bitwise identical.
- **Still to do, after the layout is confirmed:** rerun Stage 0's confirming checks and Stage 2.
- **Training is not affected.** It restores cached handoffs from saved simulator states without a
  reset. Those episodes may still depend on the episode before, but deterministically, given the
  training seed.

## 4. Decisions taken (2026-12-10)

- **Chosen hole:** §3 approved; 4 seeds once the layout is confirmed (and revalidated, if it
  changes).
- **Refused holes:** not trained. Their feasibility is in `BIMANUAL_REFUSED.md`.
- **The direct baseline:** not to be built for now; its cost is estimated in §5.

## 5. A fair direct bimanual baseline: design and cost (not built)

**Design (as Round 2's direct baseline, with both arms):**
- **What it learns:** the hole the planner picks without the preference, {in_region(peg,src)}, which
  is the whole inverse. It has **no fences**, so the socket may be held and then released, as you
  asked.
- **Reward:** (2V(in_region(peg,src)) − 1) + 1[complete goal robust], every step (Round 2's B′).
- **Action:** 8-D, both hands' Δxyz (2.5 cm per step) and both grippers.
- **Observation:** about 22-D:
  - each hand's offset from its object's grasp point;
  - openings and pinch forces;
  - the peg tip's offset from the rack and from the socket;
  - the socket's shift from home;
  - the target margin.
- **Episode:** 150 steps. A learned inverse needs at least about 60–80 steps; the scripted release-first
  controller takes about 350 slow ones. The episode ends with 10 still steps, then the goal is judged.
- **Same as the targeted runs:** scenes, numerics, judged goal.

**Measured costs, on this laptop:**
- one two-arm control step at 500 Hz: 11–12 ms;
- one SAC update with an 8-D action: 6.3 ms;
- so about 18 ms per interaction, about 40–55 interactions per second per run;
- each validation pass: about 100 s (20 scenes of about 5 s each).

| Budget per seed | Wall-clock, 4 seeds in parallel |
|---|---|
| 1 M interactions | about 7–8 h (one night) |
| 3 M interactions | about 1 day |

- **Development:** about 1–1.5 days. That covers:
  - the environment wrapper;
  - a pre-check: a reference controller through the same interface, and random actions;
  - the training and evaluation scripts.

**The risk (an expectation; untested):**
- The reward is flat until the peg nears its rack.
- Before any reward appears, the policy must secure, pull within the clip's geometry, carry and place.
  Random actions will essentially never do this. For comparison, Drawer's simpler direct task found
  1 grasp in 32 random episodes.
- We expect an unshaped run to stay at 0% within 1 M, and possibly within 3 M. This is a
  forecast, not a result.
- Shaping it would add task knowledge the targeted method does not get, which is unfair the other
  way.
- **So a 0% result would be honest but weak:** it shows a budget, not an impossibility.

**Recommendation:** do not build it now. If a reviewer asks, it costs about 1.5 days plus one or two
nights, and it would be reported as a baseline limited by its budget.
