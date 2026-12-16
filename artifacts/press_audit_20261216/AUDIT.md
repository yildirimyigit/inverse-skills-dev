# SocketPress audit, 2026-12-16

Read from the committed code at 04ca356, not from the assessment. Nothing in the Method, the
environment or the Stage 0/0b results was changed. This folder only adds two scripts and their
outputs:
- `symbolic_audit.py` → `symbolic_audit.json`: the frozen planner on the committed domain; no
  simulation.
- `support_comparison.py` → `support_comparison_seed6300.json` and `video/`: scripted runs only.

Line numbers refer to 04ca356.

## 0. Bottom line

- **The shared Method code is unchanged.**
  - The planner, extractor, literals, hole reward and predicate base have no diff since 63c6e9b
    (Round 1).
  - The two SocketPress commits only add files: 2902 lines added, 0 removed. The one exception is a
    single registration line in `src/inverse_skills/envs/__init__.py`.
- **The only reward computed for SocketPress is the unchanged `hole_reward`.** The scene's own reward
  is zero. There is no shaping, bonus or penalty.
- **Not yet as the Method requires, or not implemented:**
  1. **No forward operator has been extracted from demonstrations.** Stage 0/0b planned with a
     hand-written goal equal to the designed precondition (`scripts/press_stage0b_common.py:37-38`).
     Extraction is Stage 1.
  2. **There is no training environment.** No observation, no gym env, no termination rule, no SAC
     script and no fence-free switch exist for SocketPress. Only the action interface exists, as a
     draft.
  3. **Model versus world.** The model says `extract` leaves `pressing` true. The measured
     `pressing` ends uncertain in 12/50 runs (E2) and 14/50 (E8), while the socket stays down. This
     is your pending decision 1.
- **In this domain every reward term happens to be a positive literal.** Negative literals do work in
  the goal and in planning (¬`in_socket`, ¬`pressing`, ¬`tcp_near`), not in this hole's reward.

## 1. Predicate registry (`src/inverse_skills/envs/press_predicates.py`)

**How a score is computed:**
- Score V = ½(1 + tanh(m/T)) (`src/inverse_skills/predicates/base.py:32`).
- **Boolean** true at V ≥ 0.5, that is, m ≥ 0.
- **Robustly true** at V ≥ 0.8, that is, m/T ≥ 0.693.
- **Robustly false** at V ≤ 0.2, that is, m/T ≤ −0.693.
- A two-term predicate divides each term by its own temperature and takes the smaller, with T = 1.

| Predicate | Physical meaning | Margin m | Temperatures | Boolean true | Robustly true | Robustly false |
|---|---|---|---|---|---|---|
| `in_socket(peg)` | the peg is engaged in the hole | min((5 mm − ℓ)/T₁, d/T₂). ℓ = the tip's horizontal offset from the socket's axis; d = the tip's depth below the walls' top | 2 mm, 4 mm | ℓ < 5 mm and d > 0 | ℓ ≤ 3.6 mm and d ≥ 2.8 mm | ℓ ≥ 6.4 mm, or the tip ≥ 2.8 mm above the walls' top |
| `above(peg,socket)` | the tip is over the hole, clear of the walls | min((10 mm − ℓ)/T₁, (h − 10 mm)/T₂). h = the tip's height above the walls' top | 3 mm, 4 mm | ℓ ≤ 10 mm and h ≥ 10 mm | ℓ ≤ 7.9 mm and h ≥ 12.8 mm | ℓ ≥ 12.1 mm or h ≤ 7.2 mm |
| `in_region(socket,home)` | the socket is where the reset put it | 20 mm − the largest of \|shift\| along x, y and z | 10 mm | ≤ 20 mm | ≤ 13.1 mm | ≥ 26.9 mm |
| `grasped(peg,right)` | the right hand holds the peg | min((15 mm − r)/T₁, (P − 5 N)/T₂). r = the right TCP's distance from the peg's axis; P = the weaker finger's pinch force | 4 mm, 1.5 N | r ≤ 15 mm and P ≥ 5 N | r ≤ 12.2 mm and P ≥ 6.0 N | r ≥ 17.8 mm or P ≤ 4.0 N |
| `pressing(socket,left)` | the left hand pushes the socket down at the press point | min((20 mm − z)/T₁, (F − 17.21 N)/T₂). z = the left TCP's horizontal distance from the press point; F = min(last 3 step-mean forces, mean force over the last 10 ms) | 5 mm, 3.24 N | z ≤ 20 mm and F ≥ 17.2 N | z ≤ 16.5 mm and F ≥ 19.5 N | z ≥ 23.5 mm or F ≤ 15.0 N |
| `tcp_near(socket,left)` | the left hand is at the press point, or within hover distance of it | 60 mm − the left TCP's 3-D distance from the press point | 10 mm | ≤ 60 mm | ≤ 53.1 mm | ≥ 66.9 mm |

**Further definitions:**
- **The press point** is the socket's origin + (0, −120, +20) mm. That is where the left TCP is when
  the closed fingertips touch the plate (`PRESS_OFFSET`, `press_env.py:82`).
- **The force** is measured at 500 Hz. After each physics substep, the environment adds up the
  vertical contact impulse from the left hand's links on the socket. That sum divided by the step's
  duration is the step mean; the last 5 substeps (10 ms) give the end value (`press_env.py:282-305`).
- **Robot-relative predicates:** `grasped`, `pressing`, `tcp_near`.
- **Calibration.** Stage 0b set the values marked CALIBRATED on scenes 6000–6029 only, by rules fixed
  before any measurement. The file's sha256 was frozen before evaluation.

**Differences from SocketPeg-v1 (`socket_predicates.py`):**

| | Predicates |
|---|---|
| Identical, constants copied | `in_socket(peg)`, `in_region(socket,home)` |
| Changed | `tcp_near(socket,left)`: measured to the press point instead of the grasp point, and 60 mm instead of 80 mm |
| New | `above(peg,socket)`: the forward skill's start, in place of the rack's `in_region(peg,src)` |
| New | `grasped(peg,right)`: its pinch term uses SocketPeg's `secured` constants (5 N, T 1.5 N); its reach term is 15 mm to the peg's axis, with T 4 mm |
| New | `pressing(socket,left)`: replaces `secured(socket,left)`. It is the only predicate in the project that reads a time window. |
| Removed | `in_region(peg,src)`, `secured(socket,left)`, `tcp_near(peg,right)`, `gripper_open(left)`, `gripper_open(right)`, and the unscored bookkeeping atom `holding(peg,right)` |
| Domain facts | mutex {`in_socket`, `above`}; implication `pressing` ⇒ `tcp_near(socket,left)`. SocketPeg had two mutexes and no implication. |

## 2. Operators, goal and plan

### 2.1 Forward operator: not extracted

There is no SocketPress Stage 1 script, and the extractor (min_max) has never run on SocketPress
demonstrations. What exists:

- **The designed operator** (assessment §3.2):
  - Pre: `grasped(peg,right)`, `above(peg,socket)`, `in_region(socket,home)`, ¬`in_socket(peg)`,
    ¬`pressing(socket,left)`, ¬`tcp_near(socket,left)`.
  - Effects: +`in_socket(peg)`, ¬`above(peg,socket)`, ¬`grasped(peg,right)`.
- **The measured evidence, E1 on 50 fresh scenes:**
  - At the start, all six Pre literals are robust in 50/50.
  - After the forward skill, `in_socket` and `home` are robustly true and the other four are robustly
    false, in 50/50.
  - This is what the extractor will be given. Whether min_max returns exactly this operator is
    Stage 1's check, not yet done.
- **The forward skill** (scripted, `press_primitives.py:247`) runs four phases:
  - It carries the peg's tip over the hole, with four corrections.
  - It pushes down, the set-point at most 15 mm ahead, until the tip is within 3 mm of the floor.
  - It opens the gripper.
  - It rises to 0.25 m.
  - The left arm does not move.

### 2.2 The restoration goal used now: hand-written, equal to the designed Pre

`press_stage0b_common.py:37-38`: G = {`grasped(peg,right)`, `above(peg,socket)`,
`in_region(socket,home)`, ¬`in_socket(peg)`, ¬`pressing(socket,left)`, ¬`tcp_near(socket,left)`}.

### 2.3 The library (`press_domain.py:38-45`) and how each action runs (`press_primitives.py`)

| Action | Pre, positive | Pre, negative | Add | Delete | What the primitive does |
|---|---|---|---|---|---|
| `grasp(peg,right)` | `in_socket` | `grasped` | `grasped` | — | Opens to 40 mm, goes to 0.25 m over a point 20 mm below the peg's top, descends at half speed (to within 3 mm), closes. The left set-point does not change. |
| `extract(peg,right)` | `grasped`, `in_socket`, `pressing` | — | `above` | `in_socket` | Moves the right set-point 150 mm straight up at half speed, then holds 10 steps. Only the right arm moves. The left set-point stays where the press left it (the set-point rule), so a press continues. |
| `approach(socket,left)` | — | `tcp_near` | `tcp_near` | — | Moves the closed left hand to 30 mm above the press point (at most 100 steps, tolerance 3 mm). |
| `withdraw(left)` | `tcp_near` | — | — | `tcp_near`, `pressing` | Raises the left hand 60 mm, then returns it to rest at (0, −0.40, 0.25). |

**Not in the library:** `press(socket,left)`, Stage 0's scripted reference (pre `tcp_near`, add
`pressing`).
- It lowers the left set-point 1 mm per step until the step-mean force exceeds 0.5 N.
- It then puts the set-point D below the touch point and holds 20 steps.
- It is used only as a stand-in for the learned skill (E2, E4, E8) and in the comparison video.

**How the symbols match the physics, and where they do not:**
- **`extract` needs `pressing`.** This is the honest physical requirement: without support the
  socket lifts 147 mm (E3 i, 50/50; condition A in §5).
- **`extract` does not delete `pressing`** (a frame assumption).
  - Physically the press holds: the socket rose at most 0.01 mm in every scripted run.
  - The reading, however, falls to uncertain in 12/50 runs (E2) and 14/50 (E8).
  - The executive checks only a step's modelled effects, so it does not stop. The monitor's Boolean
    state still agrees: the score after `extract` was at least 0.64 in every run.
  - This is the open mismatch (decision 1).
- **`grasp` needs `in_socket`.** The primitive is validated only on the inserted, upright peg.
- **`withdraw` deletes `pressing`.** This always holds physically, because the hand leaves.
- **The implication `pressing` ⇒ `tcp_near` holds by geometry.** `pressing` needs the TCP within
  about 23 mm horizontally, at plate height, and `tcp_near` allows 60 mm.

### 2.4 Plans (`symbolic_audit.json`)

**Start**, as measured in 50/50 scenes: {`in_socket(peg)`, `in_region(socket,home)`}.

- **With the upstream preference** (the frozen default):
  `grasp(peg,right) → approach(socket,left) → HOLE[pressing(socket,left)] → extract(peg,right) → withdraw(left)`.
  The cost is (1, 0, 1, 1, 5), with no ties.
- **Without it:** the cheapest minimal hole set is {`above(peg,socket)`}, giving
  `grasp(peg,right) → HOLE[above(peg,socket)]`, at cost (1, 0, 2).
  - The preference refuses it because `pressing(socket,left)` is upstream of `above`: `extract`
    needs `pressing` to produce `above`.
  - Within the budget of 2 there are only these two minimal sets.
- **What HOLE[`above`] asks for:** a skill that ends with the peg robustly above the socket, the
  socket home and the peg held. The planner does not say which arms that skill uses.
  - Right-arm-only extraction is one way, and it fails the 1 mm criterion in 50/50 (E3 ii).
  - A two-arm skill that presses and lifts is another. It is untested and may well be learnable.
  - The two must not be equated.

### 2.5 The derived hole spec (`hole_planner.hole_spec`, `hole_planner.py:668`)

| | Literals | Why |
|---|---|---|
| Target | `pressing(socket,left)`, positive | The hole the plan above chose. |
| Fences, kept true | `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)`, `tcp_near(socket,left)` | `extract` needs the first two, the goal needs `home`, and `withdraw` needs `tcp_near`. |
| Fences, kept false | none | No atom that is false before the hole is needed false later without a later step making it so. |
| Handoff conditions | the four fences hold, and `pressing` is absent | |
| Prefix and suffix | `grasp`, `approach`; then `extract`, `withdraw` | |

## 3. The RL formulation

### 3.1 Reward: implemented and unchanged

R(s) = V̂_target(s) + Σ_{f ∈ fences} min(0, V̂_f(s)), where V̂ = 2V − 1 for p and 1 − 2V for ¬p.
The code is `restoration.py:14-29` and `literals.py:68`.

- **Here:** R = (2V_pressing − 1) + Σ over the four fences of min(0, 2V_f − 1).
- **Range:** −5 to +1. At the handoff R ≈ −1, since the target is robustly false and the fences
  hold.
- **Where it is used now:** only in the K5/E7 exploration (`press_stage0b_common.py:118`), with the
  spec's own target and fences.
- **No other reward:**
  - The scene's own reward is zero (`press_env.py:335`).
  - No other reward, shaping, bonus or penalty appears in any SocketPress file. I checked with
    grep.

### 3.2 What exists and what does not

| Part | Status | Value |
|---|---|---|
| Action | **Implemented, draft** (`press_skill_io.py:31`) | 3 numbers in [−1, 1]. The left set-point moves by a ⊙ (5, 5, 25) mm, then is kept within 8 mm (Euclidean) of the left TCP. The gripper stays closed, and the right arm holds its set-point. 20 Hz, `pd_ee_target_delta_pos`. |
| Observation | **Not implemented** | Proposed in the assessment (§6), 8 numbers: the target's signed margin over T; the left TCP's offset from the press point (3), in units of 5 cm; a press force (scale to be fixed); the socket's shift from home (3), in units of 2 cm. Which force reading to observe is still open. |
| Environment (reset to the handoff, caching) | **Not implemented** | Will follow `socket_hole_env.py`: the prefix is run by the executive, the handoff is checked robustly, and an invalid one is re-rolled (at most 5 times). |
| Termination | **Not implemented** | Proposed as in SocketPeg: a fixed 40-step horizon, truncation only, no termination on success. At execution, the executive stops at the first robust target (40 steps, 3 attempts). |
| Fence-free ablation | **Not implemented** | Will follow `socket_hole_env.py:148`: the same `hole_reward` with an empty fence set. Fences are still evaluated and reported. Only the fence terms are removed. |
| SAC | **Not implemented** | Proposed: SB3 2.8.0 SAC with `MlpPolicy` and SocketPeg's settings (`socket_stage3_train.py:61`): learning_starts 1000, batch 256, train_freq 1, gradient_steps 1. SB3 defaults otherwise: learning rate 3e-4, buffer 1e6, γ 0.99, τ 0.005, automatic entropy, two hidden layers of 256. A budget of 60k interactions, 4 main + 4 fence-free seeds, no curriculum. The checkpoint is selected by the validation contract rate at the stop. |

### 3.3 Derived automatically versus designed by hand

- **Derived by the frozen planner** from the domain and the goal:
  - which literal is learned, and its sign;
  - the fences and the handoff conditions;
  - the prefix and suffix;
  - therefore every term of the reward.
- **Designed by hand (domain-specific):**
  - the six predicates and their forms;
  - the thresholds, set by calibration rules fixed in advance;
  - the four actions and their preconditions and effects;
  - the mutex and the implication;
  - the set-point rule;
  - the plate and the press point;
  - the hover height;
  - the action interface (axes, step sizes, lead);
  - the observation, the horizon and the SAC settings, which are proposed but not built.
- **The goal** is hand-written for now, until Stage 1 extracts it.

## 4. Method integrity

- **The shared Method code has no diff since 63c6e9b.**
  - `git diff 63c6e9b HEAD -- src/inverse_skills/operators src/inverse_skills/predicates src/inverse_skills/core`
    is empty.
  - In the working tree, only the egg-info metadata has changed under `src/`.
- **The SocketPress commits 0a04f3c and 04ca356** touch 18 files: 2902 lines added, 0 removed.
  - The only edit to an existing source file is one import line in `envs/__init__.py`, which
    registers SocketPress-v1.
  - No SocketPeg file changed.
- **`press_executive.py` against `socket_executive.py`:** the logic is the same, line for line by
  diff. That covers the robust precondition check, the effect check, the 3 retries, the fence report,
  the monitor and the goal check. The differences:
  - the action bindings and the registry;
  - `run_learned`, which calls `policy(obs)` on the raw observation and steps through the set-point
    rule. SocketPeg's version calls `policy.predict(observe(...))` with a fixed hold.

  This difference has to be closed in Stage 3, when the observation is fixed.
- **The planner, extractor, literals and `hole_reward`** are imported, never copied or edited.
- **The tests:** the full suite passes, 360 of 360, on 2026-12-16 at 04ca356.
- **Domain choices to state in the paper.** These are not Method changes:
  - the set-point rule;
  - `pressing` reading a time window;
  - the `extract` frame mismatch;
  - the hand-written goal, until Stage 1.

## 5. Visual verification. Everything shown is SCRIPTED; no learned behaviour exists yet

| File | What it shows |
|---|---|
| `artifacts/press_stage0b_20261216/video/socketpress_scripted_seed6300.mp4` (17 s) | Scene 6300, all scripted. The forward skill, then the inverse from the library with the 8 mm reference press in the hole (grasp → approach → press → extract → withdraw), then the forward skill again. |
| `artifacts/press_stage0b_20261216/video/socketpress_scripted_seed6300_sheet.png` | The end of each phase of that video. |
| `artifacts/press_audit_20261216/video/support_comparison_seed6300.mp4` (4 s, three panels) | One scene and the same `extract`; only the left hand differs: A no support, B passive support, C active press. |
| `artifacts/press_audit_20261216/video/support_comparison_seed6300_sheet.png` | Each panel at the end of the lift. |

The three conditions, on scene 6300. They match Stage 0b's records of that scene exactly.

| | Left hand | Force at the handoff | `pressing` at the handoff | Socket's largest rise | Largest tilt | Restored (symbolic) | Stabilized (≤ 1 mm) |
|---|---|---|---|---|---|---|---|
| A | at rest | 0 N | 0.00 | 147.4 mm, lifted with the peg | 1.4° | no | no |
| B | resting on the plate, set-point at the touch | 0 N | 0.00 | 3.9 mm, then drops back | 1.0° | **yes** | no |
| C | set-point 8 mm below the plate | 30 N | 1.00 | 0.0 mm | 0.0° | yes | yes |

**B is the case that symbolic restoration alone would miss.** The end state is correct, but the
socket rose 3.9 mm and fell back. The stabilization criterion is what separates B from C. On 50
scenes: E3 ii restored 50/50 and stabilized 0/50.

## 6. Stage 0c: proposed, not started

**Kept, as decided:**
- a 5 mm hover, with the 8 mm lead;
- the press zone and the symbolic model unchanged;
- the mismatch reported, not modelled.

**Only one primitive constant changes:** `HOVER` in `approach`.

**Fresh scenes 6500+; the gates are frozen before the run.**

- **New: supports from the 5 mm hover** (50 scenes, each condition then `extract`):
  - (a) the hand left hovering 5 mm above the plate;
  - (b) the hand resting on the plate at 0 mm;
  - (c) the 8 mm reference press.

  Gate: (a) and (b) must fail the 1 mm criterion in ≥ 49/50, and (c) must pass it in ≥ 49/50.
  Restored and stabilized are reported separately.

  Why this matters: at 5 mm the hovering hand could act as a passive stop. A socket that rises
  about 4 mm would then touch it. If (a) stabilizes, the press would no longer be the missing
  capability from that hover, and we stop and report.
- **E7, random exploration from the 5 mm hover.** A valid contract at the stop in ≥ 10% of episodes
  and contact in ≥ 50%. From those stops, restored and stabilized ≥ 98% each.
- **E2 and E8 again**, since the handoff changes. The repeat forward pass stays in E2.

**Compute:** about 50 minutes. No training.
