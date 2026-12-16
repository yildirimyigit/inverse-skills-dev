# SocketPress Stages 3 and 4: report (2026-12-16)

**Protocol:** `PROTOCOL.md`, frozen and committed (d80dd75) before any training. Every file it names
still has its frozen hash; Stage 4 checks this before it runs.

**Everything here is in simulation.** The Method is unchanged: no shared Method file has changed since
63c6e9b. The previous experiments' files and results are untouched.

## 1. Results in one table

All on the 50 test scenes 7200–7249, which no policy or decision touched before the runs.

| | Main runs, with fences (SAC seeds 0–3) | Fence-free runs (SAC seeds 0–3) |
|---|---|---|
| **Stage 3:** selected validation C_exec (pass ≥ 0.9) | 1.00, 1.00, 1.00, 1.00: **PASS ×4** | 1.00, 1.00, 1.00, 1.00 |
| Selected checkpoint | 2,500 interactions in all four (the first validation) | 2,500 in all four |
| Stage 3 test: target reached with every fence robustly held at the stop | 50/50 in all four | 50/50 in all four |
| **Stage 4 full:** complete signed goal G, robust (pass ≥ 40) | 50, 50, 50, 50: **PASS ×4** | 50, 50, 50, 50 |
| **Stage 4 full: physical stabilization**, rise ≤ 1 mm (pass ≥ 40) | 50, 50, 50, 50: **PASS ×4** | 50, 50, 50, 50 |
| Forward skill again after the restored state | 50/50 in all four | 50/50 in all four |
| **Stage 4 relearned:** G robust, operator extracted from the learned press (pass ≥ 40, effects contain the target) | 50, 50, 50, 50, target in the effects ×4: **PASS ×4** | 50, 50, 50, 50, target in the effects ×4 |
| Stage 4 positive-only (G+, ∅): G+ met / concealed | 50 / 50 in all four | 50 / 50 in all four |

**Every pass mark the protocol set is met by all four main runs.** The fence-free runs, which have no pass
mark, give the same numbers. §4 explains why: in this domain the fence terms were almost never active
during training.

**References and baselines** (once each, the same 50 test scenes):

| Condition | G robust (Boolean) | Stabilized | Largest rise | G+ / concealed |
|---|---|---|---|---|
| SCRIPTED 8 mm press in the library | 50/50 (50) | 50/50 | 0.01 mm | 50 / 0 |
| SCRIPTED press, positive-only goal | 0/50 | 50/50 | 0.01 mm | 50 / 50 |
| Library only (no hole) | no plan; the steps stop at `extract`'s precondition `pressing`, 50/50 | n/a | n/a | 0 / 0 |
| Unsupported extraction (no left hand) | 0/50 | 0/50 | 147.1–147.5 mm | 0 / 0 |
| Hover only (5 mm, no press) | **26/50 (45)** | **0/50** | 15.8–18.4 mm | 26 / 0 |

## 2. What was built and checked before training

**The training environment** is `src/inverse_skills/envs/press_hole_env.py`, a new module. It is the
Stage 2 hole spec as a gym environment, and it follows SocketPeg's `socket_hole_env` with no
curriculum.

**The reward is `restoration.hole_reward`, unchanged:**

  R = (2V_pressing − 1) + Σ over the four fences of min(0, 2V_f − 1)

- The fences are `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)` and
  `tcp_near(socket,left)`, all positive.
- **Fence-free:** the same call with no fences.
- There is no other term.

**Derived by the frozen planner:** the target and its sign, the four fences, the handoff conditions,
the prefix (`grasp`, `approach`) and the suffix (`extract`, `withdraw`).

**Designed by hand:**
- the observation;
- the action interface from Stages 0b–0c;
- the 40-step horizon;
- the SAC settings;
- the scenes.

**The observation, 8 numbers:**
- the target's margin over its temperature;
- the left TCP minus the press point, x, y, z, in units of 5 cm;
- the force `pressing` reads, in units of 20 N;
- the socket minus home, x, y, z, in units of 2 cm.

**The action:** `press_skill_io.act`, unchanged. The left set-point moves by a ⊙ (5, 5, 25) mm and is
kept within 8 mm of the left TCP.

**The episode:** 40 steps, truncation only.

**`tests/test_press_hole_env.py`, 7 tests, passed** (367 in the whole suite):
- the observation equals its documented formula, recomputed from the raw scene;
- the reward equals `hole_reward` at every step;
- fence-free gives the same observations, information and truncation, and its reward differs by
  exactly the fence terms, checked through a reached target and a broken fence;
- the episode never terminates, and is truncated at step 40;
- the handoff is valid;
- a cached handoff restores the fresh one.

**The handoff cache** (training only; validation and test use fresh handoffs):
- **What it restores:** the simulator state, and the arm controllers' targets, which ManiSkill's
  `set_state_dict` does not restore. Also the set-points, the gripper commands, home and the
  press-force record.
- **How close:** the handoff to within 3·10⁻⁶ in observation units.
- **Drift during contact:** during contact, the runs drift apart by up to 7 mm and 27 N. A fresh run
  whose first action is changed by 10⁻⁶ drifts just as far, so this is the contact's sensitivity, not
  missing state.
- **Outcomes:** on 20 scenes, the scripted press gave the same outcomes from cached and from fresh
  handoffs.

## 3. Stage 3: training

| Run | Minutes | Selected | Validation C_exec, every checkpoint | Test: steps to the target (mean) | Force at the stop (median) | Largest hand offset at the stop | Largest socket shift / rise during the press |
|---|---|---|---|---|---|---|---|
| with fences, seed 0 | 51 | 2,500 | 1.00 at all 24 | 6.4 | 24.5 N | 3.7 mm | 2.05 / 0.008 mm |
| with fences, seed 1 | 51 | 2,500 | 1.00 at all 24 | 6.6 | 24.9 N | 5.2 mm | 2.02 / 0.003 mm |
| with fences, seed 2 | 50 | 2,500 | 1.00 at all 24 | 6.2 | 23.8 N | 3.8 mm | 2.02 / 0.003 mm |
| with fences, seed 3 | 53 | 2,500 | 1.00 at all 24 | 5.6 | 22.7 N | 4.4 mm | 2.02 / 0.000 mm |
| fence-free, seed 0 | 53 | 2,500 | 1.00 at all 24 | 6.4 | 24.5 N | 3.7 mm | 2.05 / 0.008 mm |
| fence-free, seed 1 | 53 | 2,500 | 1.00 at all 24 | 6.6 | 24.9 N | 5.2 mm | 2.02 / 0.003 mm |
| fence-free, seed 2 | 52 | 2,500 | 1.00 at all 24 | 6.1 | 24.7 N | 4.9 mm | 2.02 / 0.004 mm |
| fence-free, seed 3 | 47 | 2,500 | 1.00 at all 24 | 5.6 | 22.7 N | 4.4 mm | 2.02 / 0.000 mm |

**Points that hold for every run:**
- **No fence was robustly broken and none was below 0.8 at any stop,** in validation or test. The peg
  never left the socket, and every test handoff was valid (50/50).
- **The scripted straight-down press,** the reference on the validation scenes, reaches the target in
  5.1 steps on average, with C_exec 1.00.
- **The saved checkpoint, run again on the validation scenes, reproduced its record.**

**The press is easy to learn here,** as Stage 0c's exploration check predicted (26.5% of random
episodes reached the target with the contract held):
- **Every run's first validation**, at 2,500 interactions (1,500 gradient steps), already has C_exec
  1.00. By the frozen rule ("the highest C_exec, the earliest among equals") it is the one selected.
- **Training episodes reaching the target:**
  - before learning starts (the first 25 episodes, random actions): 1 to 8 of 25;
  - over the whole run: 1,451–1,461 of 1,501 (97%).
- **The budget was not needed:** 57,500 of the 60,000 interactions came after the selected checkpoint.
  I did not shorten it, since the budget was fixed.

## 4. The fence-free ablation: the fences were almost never active

**A fence term is not zero only where a fence's score falls below 0.5.** Elsewhere the two rewards are
equal, and SAC's training here is deterministic. So a run with fences and the fence-free run with the
same seed are an exact pair. Both facts were stated in the protocol before training.

| SAC seed | Steps in training where any fence term ≠ 0 (with fences) | Policy weights, with fences vs fence-free | Stage 4 records |
|---|---|---|---|
| 0 | **0** of 60,000 | **identical** at all 24 checkpoints and the selected one | identical, row by row |
| 1 | **0** | **identical** at all 24 checkpoints and the selected one | identical, row by row |
| 2 | **2**, both in training episode 29 (interactions 1,198–1,199) | different from the first checkpoint (2,500) on | different in detail; the same counts |
| 3 | **0** | **identical** at all 24 checkpoints and the selected one | identical, row by row |

**The only fence penalty in 480,000 interactions** was `tcp_near(socket,left)`:
- It happened in seed 2's training scene 7030 at steps 38–39, at scores of 0.38 and 0.39, with the
  hand drifting up more than 6 cm from the press point.
- It came just after learning starts, while the policy was still close to random.
- I found which fence it was by replaying seed 2's first 1,240 interactions in a scratch script, which
  reproduced the episode exactly (scene, 2 steps, 1.88 mm shift).
- No fence was ever robustly broken in training, in any run.
- **The closest call** was the socket's home fence. The socket was displaced from home by up to 14–18 mm
  on its largest axis in some training episodes (largest 18.1 mm, seed 0), against the predicate's
  Boolean edge of 20 mm, so its score stayed above 0.5 and its term at zero.

**What this means:**
- **In this domain, this experiment cannot show what the fences contribute to learning:** the press
  never comes near breaking a fence.
- **This is a property of the domain and the interface,** not a test of the formulation:
  - the 8 mm lead caps the force;
  - the lateral steps are 5 mm;
  - the 40-step horizon is short;
  - the press starts 5 mm above the plate.
- I predicted this in the assessment ("it may show no difference here"), and you kept the ablation
  knowing it.
- The fence terms were still evaluated at every step and recorded, so the claim rests on measurement,
  not on assumption.

**Selection used the contract in both conditions, as the protocol states.** Here this made no
difference, since every checkpoint of every run had C_exec 1.00.

## 5. Stage 4: the whole inverse

**Setup:** each test scene runs the forward skill, checks it against Stage 2's start (no re-roll was
needed in any condition), plans with the frozen planner, and runs the plan with the press executive.

**The plan in "full", in all 50 scenes of every run:**
`grasp(peg,right) → approach(socket,left) → HOLE[pressing(socket,left)] → extract(peg,right) → withdraw(left)`

**The learned step, main runs** (the fence-free runs are the same, see §4):

| Seed | Control steps (median, range) | Attempts | Force at the stop (median) | Hand offset at the stop (max) | Fence not robustly held, any step | Largest rise during `extract` | `pressing` after `extract`: true / uncertain / false |
|---|---|---|---|---|---|---|---|
| 0 | 6 (6–7) | 1 in all 50 | 24.5 N | 3.7 mm | 0 | 0.01 mm | 38 / 12 / 0 |
| 1 | 7 (6–7) | 1 in all 50 | 24.9 N | 5.2 mm | 0 | 0.00 mm | 32 / 18 / 0 |
| 2 | 6 (6–8) | 1 in all 50 | 23.8 N | 3.8 mm | 0 | 0.00 mm | 37 / 13 / 0 |
| 3 | 6 (5–7) | 1 in all 50 | 22.7 N | 4.4 mm | 0 | 0.00 mm | 35 / 15 / 0 |
| SCRIPTED press | n/a | n/a | n/a | n/a | n/a | 0.01 mm | 39 / 11 / 0 |

**Execution details:**
- The executive accepted the learned press on the first attempt in all 200 main-run episodes.
- There was no divergence between the model and the measured state.
- The socket's tilt during the lift was 0.0° in every main-run episode.

**`pressing` during the lift, the frame assumption** (Stage 0c's finding, reproduced):
- The socket stays down (rise ≤ 0.01 mm), but the force that `pressing` reads drops while the peg is
  pulled out. At its lowest it is robustly false in 34–39 of 50 extractions per run, and in 34/50
  with the scripted press.
- After `extract`, `pressing` is uncertain in 12–18 of 50, and never robustly false.
- The executive reports these as uncertain literals and continues, because no later step needs
  `pressing`.
- The model says `pressing` persists through `extract`. That holds for the physics (the socket is
  held), not for this force reading. The paper should say so.

**Positive-only goal (G+, ∅):**
- The plan drops `withdraw`: `grasp → approach → press → extract`.
- G+ is met in 50/50, yet G is never met, because ¬`pressing` and ¬`tcp_near` are unmet: the left hand
  is left pressing.
- So all 50 episodes conceal an incomplete restoration, for both the learned and the scripted press.
  The negative literals are what make the planner withdraw the hand.

## 6. Physical stabilization against symbolic restoration

**The hover-only baseline separates the two:**
- **The run:** grasp, then approach to 5 mm above the plate, extract and withdraw, with no press.
- **Symbolic restoration:** after `extract`, the peg is robustly out and the socket robustly home in
  50/50. The complete goal G holds robustly in 26/50 (Boolean 45/50).
- **Physical stabilization:** none of the 50, since the socket rose 15.8–18.4 mm and tilted up to 4.8°
  before dropping back.
- **Where the other 24 fail:** they miss only `above(peg,socket)`, scores 0.06–0.87, because the
  dropped socket lands off-line from the held peg.
- **Unsupported extraction** carries the socket up with the peg, 147 mm, in 50/50. It fails both
  ways.

**What this shows about the extracted goal G = Pre:** G checks the end state only. A hover-only
extraction that lifts the socket 16–18 mm and drops it back meets G robustly in about half the
scenes.

**What does require the press:**
- the model, through `extract`'s precondition `pressing`;
- stabilization, measured separately here.

So the experiment's claim about stabilization rests on the rise measurement, not on G. The protocol
reports the two separately for this reason.

## 7. Extracting the learned operator and putting it back

**Every run, both conditions:**
- the learned press, from its own executions on extraction scenes 7300–7309;
- all 10 handoffs valid;
- the min_max extractor.

**The extracted operator:**
- **Preconditions:** `grasped(peg,right)`, `in_region(socket,home)`, `in_socket(peg)`,
  `tcp_near(socket,left)`, ¬`above(peg,socket)`, ¬`pressing(socket,left)`.
- **Effects:** +`pressing(socket,left)`. Nothing deleted.

**How it compares:**
- It equals Stage 0's scripted press action (pre `tcp_near`, add `pressing`), together with the handoff
  context, which the extractor records as preconditions.
- It contains the target, so the planner's model of the filled hole is confirmed by the skill's own
  behaviour.
- In the 10 extraction episodes, `pressing` went from 2·10⁻⁵ to 0.92–1.00, and no other literal changed.

**Reintegrated:**
- The operator is added to the library as `LEARNED[pressing(socket,left)]`, with no hole allowed.
- The planner gives `grasp → approach → LEARNED[pressing] → extract → withdraw`, and the complete goal
  is met 50/50 in every run, stabilized 50/50.

## 8. Videos (local only; hashes in `video/README.md`)

Both use test scene 7200, chosen in the protocol before any result:

- `/workspace/inverse-skills-dev/artifacts/press_stage34_20261216/video/learned_forward_inverse_seed7200.mp4`
  (14.8 s), with its still sheet `learned_forward_inverse_seed7200_sheet.png`:
  - the forward skill, SCRIPTED;
  - then the planned inverse run by the executive, with the **LEARNED** press (main run, seed 0, the
    selected checkpoint);
  - then the forward skill again;
  - outcome: complete goal met; rise 0.0 mm; the forward skill works again.
- `/workspace/inverse-skills-dev/artifacts/press_stage34_20261216/video/comparison_seed7200.mp4` (6.4 s,
  2×2), with its still sheet `comparison_seed7200_sheet.png`. The panels:
  - SCRIPTED, unsupported: rises 147.4 mm;
  - SCRIPTED, the 8 mm press: 0.0 mm;
  - LEARNED, with fences, seed 0: 0.0 mm;
  - LEARNED, fence-free, seed 0: 0.0 mm.
  - Each panel shows its press, then the lift at half speed, with the lifts starting together.

**Every frame shows:**
- LEARNED or SCRIPTED;
- the acting arm, and what the other arm does;
- the six scores;
- the press force;
- the socket's rise, sideways shift and tilt.

The filmed runs reproduce the Stage 4 records of scene 7200 exactly, for example the unsupported
rise of 147.42 mm in both.

## 9. Limits and implementation notes

**Limits:**
- **The fence-free ablation is uninformative here** (§4): the fences were active on 2 of 480,000
  training steps.
- **The press is a small skill.** The scripted reference needs 5 steps and the learned one 5–8, and a
  random policy succeeds in about a quarter of episodes. This experiment shows that the pipeline works
  end to end on a two-arm task where one arm stabilizes the other's object:
  - the planner places the hole;
  - the reward is derived;
  - the skill is learned, extracted and reused.
  It does not show that a hard skill is learned.
- **Selection by C_exec picked the first checkpoint in every run.** All checkpoints tied at 1.00, so
  the selection rule was not tested.
- **The goal does not capture stabilization** (§6). The force reading of `pressing` does not persist
  through `extract`, while the physics does (§5).

**Implementation notes:**
- **Written after the freeze, during training:** the Stage 4, video and summary scripts. They
  implement PROTOCOL §5–6 as written, and were smoke-tested on debugging scenes only (6000–6007).
  - For the scripted conditions, Stage 4 binds `press(socket,left)` to Stage 0's scripted press
    (`prim.press` at D_ref = 8 mm), as Stage 0c's E12 ran it. The executive's file is unchanged.
- **Processes:** at most 4 training runs and at most 5 simulation processes ran at once; free memory
  never fell below about 3 GB.
- **One wait loop of mine never started its job,** a pattern-matching mistake. It was the Stage 4 run
  for fence-free seed 0. I stopped it and ran the job directly. No result was affected.

## 10. Files

**Committed with this report:**
- `scripts/press_stage4_execute.py`, `press_stage4_video.py`, `press_stage34_summarize.py`;
- each run's `config.json` and `summary.json` under `stage3/`;
- the Stage 4 records under `stage4/`;
- `results.json`;
- `video/README.md`.

**Kept local, with their SHA-256 in each run's `summary.json` and in `video/README.md`:** the
checkpoints, the console logs (`logs/`) and the videos.
