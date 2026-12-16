# SocketPress Stages 3 and 4: the frozen protocol (2026-12-16)

**Status:** FROZEN 2026-12-16, before any training. The file hashes are in `frozen.json`.

**Approved by you (2026-12-16):**
- Stages 3 and 4, with the frozen signed target-and-fence reward;
- 4 SAC seeds with fences and 4 without fence penalties, under the same interfaces, initialization,
  training settings and evaluation;
- 60,000 interactions per seed, no curriculum;
- validation-based checkpoint selection, and test scenes not used before;
- evaluation of target achievement, contract satisfaction, complete symbolic restoration, physical
  stabilization, and learned-operator extraction and reintegration;
- videos of the learned execution, compared with the scripted reference and an unsupported extraction.

**Everything else follows the audit's proposal** (`press_audit_20261216/AUDIT.md` §3) and SocketPeg's
frozen protocol (`socketpeg_20261211/PROTOCOL.md`).

**The Method stays frozen:**
- the exact planner, the min_max extractor and signed literals;
- robust judging: true at 0.8 or more, false at 0.2 or less;
- `hole_reward`, the press executive, the predicates and the domain.

No shared Method file changes.

## 1. The learning problem

`artifacts/press_stage12_20261216/hole_spec.json` is the spec the planner derived in Stage 2 from the
goal extracted in Stage 1. It is unchanged.

| | |
|---|---|
| Target | `pressing(socket,left)`, positive |
| Fences, all kept true | `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)`, `tcp_near(socket,left)` |
| Handoff | the four fences robustly hold; `pressing` robustly false |
| Prefix, then suffix | `grasp`, `approach`; then `extract`, `withdraw` |

## 2. The training environment (`src/inverse_skills/envs/press_hole_env.py`)

**Reward:** `restoration.hole_reward(target, fences, scores)`, unchanged:

  R = (2V_pressing − 1) + Σ over the four fences of min(0, 2V_f − 1)

- **Fence-free:** the same call with no fences, so R = 2V_pressing − 1.
- **No other term:** no shaping, bonus or penalty. The scene's own reward is zero.

**Observation, 8 numbers** (designed by hand; the audit left the force reading open, and it is fixed
here):

| Index | Value | Unit |
|---|---|---|
| 0 | the target's margin over its temperature: min(zone, force) of `pressing`, each over its temperature | 1 |
| 1–3 | the left TCP minus the press point, x, y, z | 5 cm |
| 4 | the force `pressing` reads (`sustained_press`) | 20 N |
| 5–7 | the socket minus home, x, y, z | 2 cm |

**Action, 3 numbers in [−1, 1]:** `press_skill_io.act`, unchanged.
- The left set-point moves by a ⊙ (5, 5, 25) mm and is kept within 8 mm of the left TCP.
- The gripper stays closed, and the right arm holds its set-point.

**Episode:**
- 40 steps;
- `terminated` is always False, and `truncated` becomes True at step 40;
- no stop on success, as in SocketPeg. The executive, not the environment, stops a skill at its first
  robust target.

**Handoff:** the forward skill, then the prefix, run by the press executive.
- It is valid if every prefix step met its model and the handoff conditions robustly hold.
- An invalid handoff is re-rolled at seed + 10,000 k, at most 5 tries.
- **Training** restores a cached handoff per scene. The cache holds:
  - the simulator state;
  - the arm controllers' targets, which `set_state_dict` does not restore;
  - each arm's set-point and gripper command;
  - home;
  - the press-force record.
- **Validation and test** run every handoff afresh.

**Derived automatically by the frozen planner:** the target and its sign, the fences, the handoff
conditions, the prefix and the suffix, and so every term of the reward.

**Designed by hand:**
- the observation;
- the action interface (Stage 0b–0c);
- the 40-step horizon;
- the SAC settings;
- the scenes.

## 3. Checks before training (done; results in §8)

`tests/test_press_hole_env.py`, 7 tests, on debugging scene 6000:
- the spec's target and fences;
- the handoff is valid;
- the observation equals the table above, recomputed from the raw scene, and its first entry gives the
  target's score;
- the reward equals `hole_reward` at every step;
- the fence-free condition gives the same observations, information and truncation for the same
  actions, and its reward is the target's term alone. The two rewards differ by exactly the fence
  terms, checked through a reached target and a broken fence;
- no termination; truncation at step 40;
- a cached handoff restores the fresh one: the observation, the controller targets, the set-points,
  the gripper commands, the press record and home.

## 4. Stage 3: training (`scripts/press_stage3_train.py`)

| Condition | Runs | Reward |
|---|---|---|
| **with fences**, the main runs | SAC seeds 0–3 | `hole_reward` with the spec's four fences |
| **fence-free**, the ablation | SAC seeds 0–3 | `hole_reward` with no fences |

**Identical in both:**
- **SAC (stable-baselines3 2.8.0), `MlpPolicy`:** learning starts at 1,000; batch 256; one gradient
  step per interaction; other settings default; 60,000 interactions; CUDA; one CPU thread.
- **Scenes, none used before:**
  - training 7000–7031, with cached handoffs;
  - validation 7100–7119, with fresh handoffs;
  - test 7200–7249, with fresh handoffs;
  - extraction (Stage 4) 7300–7309.
- **Validation:** every 2,500 interactions. Every checkpoint is kept.
  - The policy runs for 40 steps from a fresh handoff, and is judged at the first state where the
    target robustly holds (the executive's stop; one execution, no retries).
  - **C_exec:** at that stop, every fence robustly holds. A target never reached fails.
- **Selection:** the highest C_exec, the earliest checkpoint among equals.
- **Test:** once, by the selected checkpoint.
- **Pass mark:** selected validation C_exec ≥ 0.9, as in Stow and SocketPeg. It is reported for every
  run.

**The one difference** is the fence terms of the reward. Two things are stated in advance:
- **Both rewards are equal wherever every fence's score is at least 0.5,** since min(0, 2V − 1) is
  zero there. The training records count the steps where they differ (`fence_penalty_steps`).
- **Selection uses the contract,** so the fences still take part in selecting the fence-free
  checkpoint. Every checkpoint's fence breaches are recorded.

**Compute:**
- the 4 main runs first, then the 4 fence-free runs;
- at most 4 at once. One run peaked at 2.1 GB in the smoke run, so I start fewer if free memory is
  short.

## 5. Stage 4: execution (`scripts/press_stage4_execute.py`)

**Every episode:**
1. Reset the scene, run the forward skill, and check that it happened. The forward operator's signed
   effects must robustly hold, and the measured state must equal Stage 2's. If not, the scene is
   re-rolled at seed + 10,000 k (at most 5 tries), and the re-roll is recorded.
2. Plan from the measured state with the frozen planner.
3. Run the plan with the press executive, unchanged. A learned step stops at its first robust target,
   with at most 40 steps and 3 attempts.
4. Judge the end against the complete signed goal G (robust; Boolean beside it) and against G+.

**Conditions, on the test scenes 7200–7249:**

| Condition | Runs | What |
|---|---|---|
| full | all 8 | planned with G, the hole filled by the learned press |
| positive_only | all 8 | planned with (G+, nothing), the same press |
| relearned | all 8 | the learned press modelled from its own executions on 7300–7309 with the min_max extractor, added to the library as `LEARNED[pressing]`; planned with G and no hole |
| scripted | once | Stage 0's scripted press added to the library, with G |
| scripted_positive_only | once | the same, with (G+, nothing) |
| library_only | once | no plan exists; the planned steps without the hole are run, to show where they stop |
| unsupported | once | primitives directly, bypassing the executive: grasp, extract. No left hand. |
| hover_only | once | primitives directly: grasp, approach (the 5 mm hover), extract, withdraw. No press. |

**Measured in each episode:**
- **Complete symbolic restoration:** G robustly met at the end, with the Boolean result beside it. G+
  is also judged, and "concealed" counts the episodes where G+ is met and G is not.
- **Physical stabilization:** during the first `extract`, the socket rises at most 1 mm. It is reported
  separately from restoration, and **success** means both.
- **Right after the first `extract`:**
  - the peg robustly out, the socket robustly home, the peg robustly held;
  - what `pressing` read during the lift (lowest score; robust throughout or not).
- **The learned step:**
  - attempts, and attempts ending uncertain;
  - target at the end;
  - every fence's robustly broken and not-robustly-held steps;
  - the socket's largest shift and rise;
  - the force and the hand's offset at the stop.
- **"full" only:** if G is met, the forward skill runs again and its effects must robustly hold.
- **relearned:**
  - the extracted operator in full;
  - whether its effects contain `pressing(socket,left)`;
  - the plan it gives.

**Pass marks (main runs, set before training):**
- **full:** G robustly met in ≥ 40/50, which is SocketPeg's mark.
- **full, stabilization:** stabilized in ≥ 40/50. This mark is new here, and it is reported separately
  from restoration.
- **relearned:** G robustly met in ≥ 40/50, and the extracted effects contain the target.

The fence-free runs are reported with the same measures and no pass mark.

**How Stage 4 records what the executive does not:** while an episode runs, it wraps two of the
executive's entries, the `extract` primitive (watched with Stage 0b's `watching`) and `run_learned`.
Both pass everything through unchanged, and no executive file changes.

## 6. Videos (local; hashes in `video/README.md`)

The choice is fixed now, before any result:
- **Learned forward–inverse:** the main run with SAC seed 0, its selected checkpoint, test scene 7200.
  It shows the forward insertion, then the planned inverse with the learned press, then the forward
  again. It is shown whatever the outcome.
- **Comparison on scene 7200, side by side:**
  - unsupported extraction (scripted, no left hand);
  - the scripted press (SCRIPTED);
  - the learned press, with fences, seed 0 (LEARNED);
  - the learned press, fence-free, seed 0 (LEARNED).
- **The captions show:**
  - which arm acts;
  - the scores of `pressing` and of the fences;
  - the press force;
  - the socket's rise, sideways shift and tilt.

## 7. Reporting, and when to stop

**Reporting:**
- per seed and per condition, with medians and ranges over the 4 seeds, and no significance claims;
- every run is evaluated, whatever its Stage 3 result;
- everything is reported whatever it shows;
- checkpoints and logs stay local. Their SHA-256 are in each run's `summary.json`, and Stage 4 checks
  them before loading.

**Stop and report if:**
- the plan at the Stage 2 start differs from the spec's (Stage 4 refuses to run);
- a frozen file's hash differs from `frozen.json`;
- a correctness problem needs a new decision.

**A crashed run** is rerun with the same seed into a new folder, and the crash is recorded.

## 8. Results of the checks before training

- **`tests/test_press_hole_env.py`:** 7 passed.
- **Cached versus fresh handoff** (scratch probe, debugging scenes; not a result):
  - The cache restores the handoff to within 3·10⁻⁶ in observation units, and the controller target to
    within 2·10⁻⁷ m.
  - A fresh handoff is bitwise reproducible.
  - Over 40 steps of pressing, the cached and fresh runs drift apart by up to 7 mm and 27 N. A fresh
    run whose first action is changed by 10⁻⁶ drifts just as far (5 mm, 22 N), so the drift is the
    contact's sensitivity, not missing state.
  - The scripted straight-down press on 20 scenes, cached versus fresh:
    - target reached with the contract held: 20/20 in both;
    - stop at step 5: 20 fresh, 19 cached (one at step 6);
    - force at the stop: 20.6–33.7 N fresh, 20.5–32.3 N cached.
  - **Conclusion:** training on cached handoffs is sound, and validation and test use fresh ones.
- **Smoke runs** (3,000 interactions; debugging scenes 6000–6004 only, so no test scene was touched):
  - both conditions ran end to end, and the saved checkpoint reproduced its validation record;
  - the two conditions gave identical results, and their policy weights were bitwise identical at
    every checkpoint: no fence's score fell below 0.5 in those interactions;
  - so training is deterministic, and a with-fences run and a fence-free run with the same SAC seed
    are an exact pair. They can only diverge from the first step at which a fence term is not zero;
  - about 25 ms per interaction with SAC updates; about 50 minutes per full run.
