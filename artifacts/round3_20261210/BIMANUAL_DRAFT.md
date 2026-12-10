# Bimanual (SocketPeg-v1): status, the values to freeze, and the direct baseline's cost (draft)

First written 2026-12-10, revised the same day after your decisions:
- train only the chosen hole, with four seeds, after you approve §3;
- do not train the refused holes; document them instead;
- estimate the direct baseline's cost before deciding whether to run it.

Nothing is trained. Nothing here is frozen until you approve §3. The layout also waits for your
confirmation of the FR3 arrangement.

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
- **The refused holes:** see `BIMANUAL_REFUSED.md`.
  - The right arm alone is physically impossible.
  - Of the two-arm alternatives:
    - {¬in_socket(peg)} can meet its contract, but only through a narrow coordinated sequence;
    - {in_region(peg,src)} cannot meet its contract at the executive's stop, although the same
      controller restores the complete goal.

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

**Sensitivity** (`artifacts/feasibility_20261209/bimanual/spike_numerics.json`, 3 positions × 2 seeds):

| Setting | Unsecured extraction lifts the socket | Secured extraction works | Secured: largest rise |
|---|---|---|---|
| 100 Hz / 15 iterations (ManiSkill default) | **0/6** | 6/6 | 1.0 mm |
| **500 Hz / 50 iterations (frozen)** | 19/20 (nominal set) | 16/16 within reach | 3.4 mm |
| 1000 Hz / 100 iterations | 6/6 | 6/6 | 4.1 mm |

- **Why the default fails:** the solver has not converged, so the light pads press with about 1 N of
  their 10 N. That is a solver artifact, not physics.
- **Why 500 Hz / 50:** it is the lowest setting at which the pad force matches the spring and the
  results equal those at 1000 Hz / 100.
- **For the paper:** state the setting, the sensitivity, and that every run shows the unsecured lift.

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

### 3.8 To approve

1. The physics and numerics (§3.1–3.2).
2. The predicate thresholds (§3.5).
3. The learning problem, training protocol and evaluation (§3.6–3.7).
4. The layout (§3.4), after your FR3 arrangement.

## 4. Decisions taken (2026-12-10)

- **Chosen hole:** 4 seeds, after §3 is approved.
- **Refused holes:** not trained. Their feasibility is in `BIMANUAL_REFUSED.md`.
- **The direct baseline:** secondary; its cost is estimated in §5.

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

**The risk:**
- The reward is flat until the peg nears its rack.
- Before any reward appears, the policy must secure, pull within the clip's geometry, carry and place.
  Random actions will essentially never do this. For comparison, Drawer's simpler direct task found
  1 grasp in 32 random episodes.
- An unshaped run will most likely stay at 0% within 1 M, and possibly within 3 M.
- Shaping it would add task knowledge the targeted method does not get, which is unfair the other
  way.
- **So a 0% result would be honest but weak:** it shows a budget, not an impossibility.

**Recommendation:** do not build it now. If a reviewer asks, it costs about 1.5 days plus one or two
nights, and it would be reported as a baseline limited by its budget.
