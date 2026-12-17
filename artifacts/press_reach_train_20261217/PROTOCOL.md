# SocketPress with a reaching handoff: the training protocol, option A (2026-12-17)

**Status:** FROZEN 2026-12-17, before any training run. The file hashes are in `frozen.json`.

**Approved by you (2026-12-17):**
- option A of `../press_reach_20261217/REPORT.md` §8: plain SAC, 4 seeds with fences and 4 fence-free;
- the 1,000,000-decision budget, with the success and futility stops;
- if plain SAC does not learn reliably across the four main seeds, option B without further approval: a
  gradual waiting-distance curriculum in training only, following SocketPeg v2. It gets its own protocol,
  frozen before its training (§7);
- checkpoints, and resuming interrupted runs.

**Unchanged:**
- the outside-plate handoff (`press_reach.py`, frozen in d1a819d);
- the Method: the exact planner, the min_max extractor, signed literals, robust judging (true at 0.8 or
  more, false at 0.2 or less), `hole_reward` and the press executive;
- the learning problem, which the planner derived (`../press_reach_20261217/stage12/hole_spec.json`).

No shared Method file and no SocketPress file changes.

## 1. The learning problem (derived by the frozen planner; unchanged)

| | |
|---|---|
| Target | `pressing(socket,left)`, positive |
| Fences, all kept true | `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)`, `tcp_near(socket,left)` (20 cm) |
| Handoff | the four fences robustly hold; `pressing` robustly false |
| Prefix, then suffix | `grasp`, `approach` (to the waiting pose, 165 mm before the press point); then `extract`, `withdraw` |

## 2. The training environment (`src/inverse_skills/envs/press_reach_env.py`)

`PressReachEnv` is SocketPress's `PressHoleEnv` (frozen, unchanged) with the reaching handoff's bindings:
- **Predicates:** `press_reach.registry()`, so `tcp_near` is the 20 cm vicinity everywhere: in the
  fences, the reward and the handoff check.
- **Prefix:** run by the press executive inside `press_reach.bound()`, so `approach` ends at the waiting
  pose.
- **One step is one decision:** `press_reach.act`, the action held for 5 control steps (25/25/10 mm per
  control step; lateral lead 25 mm, vertical lead 8 mm; the gripper stays closed; the right arm keeps its
  set-point).
- **Episode:** 40 decisions. `terminated` is always False; `truncated` is True at decision 40. The
  executive, not the environment, stops a skill at its first robust target.

Everything else is `PressHoleEnv`'s own code:

**Reward**, `restoration.hole_reward(target, fences, scores)`, at every decision:

  R = (2V_pressing − 1) + Σ over the four fences of min(0, 2V_f − 1)

- **Fence-free:** the same call with no fences, R = 2V_pressing − 1. Nothing else differs.
- **No other term:** no shaping, bonus or penalty. The scene's own reward is zero.

**Observation, 8 numbers** (as SocketPress Stage 3):

| Index | Value | Unit |
|---|---|---|
| 0 | the target's margin over its temperature: min(zone, force) of `pressing` | 1 |
| 1–3 | the left TCP minus the press point, x, y, z | 5 cm |
| 4 | the force `pressing` reads | 20 N |
| 5–7 | the socket minus home, x, y, z | 2 cm |

At the waiting pose, entries 1–3 are about (0, −3.3, +0.1).

**Handoff:** valid if every prefix step met its model and the handoff conditions robustly hold; an invalid
one is re-rolled at seed + 10,000 k, at most 5 tries. Training restores a cached handoff per scene (the
simulator state, the controllers' targets, the set-points, the gripper commands, home and the press
record). Validation and test run every handoff afresh.

**Added records** (for §4's records and futility rule; they do not touch the reward): per episode,
`contract_at_first_target` (at the first decision where the target robustly holds, does every fence
robustly hold?) and `return`.

**Derived automatically:** the target and its sign, the fences, the handoff conditions, the prefix and
suffix, and so every reward term. **Designed by hand:** the observation (SocketPress's), the action
interface and horizon (feasibility study §6), the SAC settings, the budget and stopping rules, the scenes.

## 3. Checks before training (done; §9)

`tests/test_press_reach_env.py`, 9 tests, on debugging scenes 8000–8001:
- the spec's target, fences and prefix; the 20 cm `tcp_near`; 40 decisions;
- the handoff is valid and is the waiting pose;
- the observation equals §2's table, recomputed from the raw scene, at every decision of an episode that
  slides, presses, drags and leaves the vicinity;
- the reward equals `hole_reward` at every decision;
- fence-free: the same observations, information and truncation for the same actions; its reward is the
  target's term alone; the two rewards differ by exactly the fence terms, through a reached target and
  a broken `tcp_near`;
- no termination; truncation at decision 40;
- a cached handoff restores the fresh one;
- one step is one decision (5 control steps), and SocketPress's binding is restored afterwards;
- the added records.

## 4. Stage 3: training (`scripts/press_reach_train.py`)

| Condition | Runs | Reward |
|---|---|---|
| **with fences**, the main runs | SAC seeds 0–3 | `hole_reward` with the four fences |
| **fence-free**, the ablation | SAC seeds 0–3 | `hole_reward` with no fences |

**Identical in both:**
- **SAC (stable-baselines3 2.8.0), `MlpPolicy`:** learning starts at 10,000 decisions; batch 256; one
  gradient step per decision; buffer 1,000,000; other settings default (γ 0.99, automatic entropy
  coefficient, learning rate 3·10⁻⁴); CUDA; one CPU thread.
- **Scenes, none used before:** training 9000–9031 (cached handoffs); validation 9100–9119 (fresh);
  test 9200–9249 (fresh); Stage 4's extraction 9300–9309.
- **Validation every 25,000 decisions**, on the 20 validation scenes. The policy (deterministic) runs 40
  decisions from a fresh handoff and is judged at the executive's stop, the first decision at which the
  target robustly holds. **C_exec:** at that stop, every fence robustly holds; a target never reached
  fails. This is SocketPress Stage 3's judging, imported unchanged (`press_stage3_train.py`).
- **Saved at every validation:** the checkpoint (all kept), the replay buffer and the records, so an
  interrupted run resumes from its last validation.
- **The scripted reference** (the scripted stand-in: slide, then press, in the same interface) runs once
  per run on the validation scenes.

**Stopping rules, the same for all eight runs:**
- **Success:** stop after 3 consecutive validations with C_exec ≥ 0.95.
- **Futility:** at the 300,000-decision validation, stop if no training episode so far has reached the
  target with every fence robustly held at that moment. The run is recorded as "never discovered".
- **Budget:** otherwise stop at 1,000,000 decisions.

**Selection and test:**
- the highest validation C_exec, the earliest checkpoint among equals;
- the selected checkpoint is run again on the validation scenes and must reproduce its record;
- the test runs once, with the selected checkpoint, on 9200–9249;
- **pass mark:** the selected validation C_exec ≥ 0.9, as before. It is reported for every run.

**The one difference** between the conditions is the fence terms of the reward. The feasibility study
(§6 there) found them nonzero in 987 of 1,000 random episodes, so the two conditions will diverge early.
Selection uses the contract in both conditions, so the fences still take part in selecting the
fence-free checkpoint; every checkpoint's fence breaches are recorded.

**Recorded at every validation**, for the learning curves: C_exec, the share reaching the target, the
fences broken during and at the stop, the socket's shift and rise; and, for the training episodes since
the previous validation, how many reached the target, how many with the contract held, their mean
return, how many had a fence penalty or a broken fence, and the socket's largest shift.

## 5. Compute and order

- At most 4 runs at once (the laptop's limit is 5 simulation processes; the fifth slot is left for
  Stage 4 and checks). `scripts/press_reach_queue.py` runs them from a jobs file in order: the 4 main
  runs first, then the 4 fence-free runs. It resumes an interrupted run from its last validation.
- **Time** (smoke run, one process): about 72 ms per decision with SAC updates, so about 24 hours per run
  that goes to the budget, validation included; about 8 hours to the futility stop.
- **A crash or reboot:** the run is resumed from its last validation, and the resume is recorded in its
  summary. The decisions after that validation are redone; the random streams are reseeded with
  seed + decisions, so a resumed run is not bitwise the interrupted one.

## 6. Stage 4: execution (`scripts/press_reach_stage4.py`)

SocketPress Stage 4 (`press_stage4_execute.py`), with every episode inside `press_reach.bound()`. On the
test scenes 9200–9249:

| Condition | Runs | What |
|---|---|---|
| full | all 8 | planned with G, the hole filled by the learned skill; if G is met, the forward skill runs again |
| positive_only | all 8 | planned with (G+, nothing), the same skill |
| relearned | all 8 | the learned skill modelled from its own executions on 9300–9309 (min_max, this domain's predicates), added to the library, planned with G and no hole |
| scripted | once | the scripted slide and 8 mm press as `press(socket,left)`, with G |
| scripted_positive_only | once | the same, with (G+, nothing) |
| library_only | once | no plan exists; the planned steps without the hole are run |
| unsupported | once | grasp, extract: the left hand at rest |
| waiting_only | once | grasp, approach (the waiting pose), extract, withdraw: no press |

**Measured in each episode** (as SocketPress Stage 4):
- **complete symbolic restoration:** G robustly met at the end, with the Boolean result beside it; G+
  also, and "concealed" (G+ met, G not);
- **physical stabilization:** during the first `extract`, the socket rises at most 1 mm; reported apart
  from restoration;
- right after the first `extract`: peg out, socket home, peg held; what `pressing` read during the lift;
- **the learned skill:** attempts, decisions, target at the end; each fence's robustly broken and not
  robustly held decisions; the socket's largest shift and rise; the force and hand offset at the stop;
- **relearned:** the extracted operator, whether its effects contain `pressing(socket,left)`, its plan.

**Pass marks (main runs, set before training):**
- full: G robustly met in ≥ 40/50;
- full, stabilization: stabilized in ≥ 40/50, reported apart;
- relearned: G robustly met in ≥ 40/50, and the extracted effects contain the target.

The fence-free runs are reported with the same measures and no pass mark. Every run is evaluated,
whatever its Stage 3 result.

## 7. When option B runs

**The rule, fixed now:** plain SAC "learns reliably" if at least 3 of the 4 main runs meet the Stage 3
pass mark (selected validation C_exec ≥ 0.9). Otherwise option B runs. B is decided as soon as the rule's
outcome is certain; for example, two main runs stopped as "never discovered" already decide it.

**Option B, as approved** (its details and pre-check go in `PROTOCOL_B.md`, frozen before its training):
- **A start-state curriculum in training episodes only,** as SocketPeg v2: after the cached handoff, the
  left hand moves along the segment from the hover above the press point (u = 0) to the waiting pose
  (u = 1), and stops at u, drawn uniformly from [0, p]. p rises linearly from 0 to 1 over the first part
  of training, then stays at 1. The motion is the scripted slide, stopped part-way.
- **A start that fails a handoff condition** falls back to the handoff itself, and the fallback is
  counted.
- **Validation, test and Stage 4 always start from the full, outside-plate handoff.**
- **The same for both conditions:** the same scenes, SAC settings, budget, validation, selection,
  pass marks and Stage 4. The success and budget stops are unchanged; the futility stop is restated for
  episodes from the full handoff, since curriculum episodes start nearer.
- **Option A's runs and results stay in the record unchanged,** and its fence-free runs run to the end.

## 8. Reporting, and when to stop

- Per seed and per condition, with medians and ranges over the 4 seeds; no significance claims.
- Everything is reported whatever it shows.
- Checkpoints, replay buffers, resume records, per-episode training records and logs stay local; their
  SHA-256 are in each run's `summary.json` (apart from the replay buffer and `progress.json`, which only
  serve resuming).
- **Videos** (local; hashes in `video/README.md`), chosen now, shown whatever the outcome: the main run
  with SAC seed 0, its selected checkpoint, test scene 9200: the learned forward–inverse execution; and a
  comparison on scene 9200 of unsupported extraction, waiting only, the scripted slide and press, and the
  learned skill with fences and fence-free. If option B runs, the same videos for B.

**Stop and report if:** a frozen file's hash differs from `frozen.json`; the plan at the Stage 2 start
differs from the spec's; or a correctness problem needs a change to the frozen Method.

## 9. Results of the checks before training

- **`tests/test_press_reach_env.py`:** 9 passed. The full suite: 385 passed.
- **Smoke runs** (scratch, debugging scenes 8000–8004 only, so no training, validation, test or
  extraction scene was touched; budget 2,000 decisions, validation every 500, futility at 1,000,
  learning starts at 200):
  - with fences, SAC seed 0: ran end to end. The scripted stand-in on the two validation scenes reached
    the target with every fence held, in 7 decisions. Training stopped at 1,000 decisions as "never
    discovered". The selected checkpoint reproduced its validation record, and the test ran.
  - fence-free, SAC seed 0, **interrupted** 20 s after its first validation and **resumed**: it continued
    from 500 decisions with its checkpoint, replay buffer (499 transitions: SB3 stores a decision's
    transition after the callback) and records, stopped at 1,000 as "never discovered", and its summary
    records the resume. The first resume attempt failed on my own check, which expected 500
    transitions; I corrected the check, and nothing else changed.
  - **Time:** about 500 decisions a minute with two validation scenes, so about 72 ms per decision.
- **Stage 4 smoke** (debugging scene 8004; extraction on 8002–8003), all three modes ran:
  - policy (the untrained smoke checkpoint): the skill never reached the target, in 3 attempts of 40
    decisions, and the executive stopped at the hole;
  - scripted: complete goal met, rise 0.0 mm; positive-only: G+ met, G not ("concealed"); library only:
    stopped at `extract`, whose precondition `pressing` is unmet;
  - unsupported and waiting only: the socket rose 147.1 mm; G not met.
