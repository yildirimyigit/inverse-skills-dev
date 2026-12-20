# SocketPress with a reaching handoff, option A: report (2026-12-20)

**Protocol:** `PROTOCOL.md`, frozen and committed (eb50ce7) before any training. Stage 4 checked every
frozen file against `frozen.json` before each of its runs. Option B's protocol (`PROTOCOL_B.md`,
6da274c) was frozen before option A's outcome was known; it did not run (§8).

**Everything here is in simulation.** The Method is unchanged: no file under
`src/inverse_skills/{core,operators,predicates}` has changed since 63c6e9b. The previous experiments'
files and results are untouched.

**Numbers:** `A/results.json`, written by `scripts/press_reach_summarize.py` from each run's
`summary.json` and the Stage 4 records. Every count below is out of 50 test scenes (9200–9249) unless
it says otherwise.

## 1. Results in one table

| | Main runs, with fences: SAC seeds 0, 1, 2, 3 | Fence-free runs: SAC seeds 0, 1, 2, 3 |
|---|---|---|
| Stop | success, budget, success, success | budget ×4 |
| Decisions trained | 325k, 1M, 775k, 550k | 1M ×4 |
| Selected checkpoint | 225k, 850k, 600k, 225k | 25k ×4 (the first validation) |
| **Stage 3:** selected validation C_exec (pass ≥ 0.9) | 1.00 ×4: **PASS ×4** | 0.10, 0.10, 0.30, 0.40 |
| Stage 3 test: target with every fence robustly held at the stop | 50, 40, 48, 38 | 12, 4, 14, 18 |
| **Stage 4 full:** complete signed goal G, robust (pass ≥ 40) | **50, 13, 48, 5** | 4, 1, 3, 4 |
| **Stage 4 full: stabilized**, rise ≤ 1 mm (pass ≥ 40) | **50, 39, 48, 38** | 9, 4, 8, 18 |
| G met and stabilized | 50, 13, 48, 5 | 3, 1, 2, 4 |
| Forward skill again after the restored state | 50, 13, 48, 3 | 3, 0, 3, 4 |
| **Stage 4 relearned:** G robust (pass ≥ 40); target in the extracted effects | **50, 13, 48, 5**; yes ×4 | 4, 1, 0, 0; yes, yes, **no, no** |
| Positive-only goal (G+, ∅): G+ met / concealed | 50/50, 13/13, 48/48, 5/5 | 4/4, 1/1, 3/3, 4/4 |
| **Every Stage 4 pass mark** | **seeds 0 and 2 pass; seeds 1 and 3 fail** | no pass mark |

- **Two of the four main runs pass everything.** Seeds 0 and 2 restore G in 50 and 48 of 50, the socket
  held down each time.
- **Seeds 1 and 3 pass Stage 3 but fail Stage 4.** Their presses meet the derived contract in 40 and 38
  test scenes, and the extraction then fails in most of them. §6 shows why: the contract does not
  guarantee that `extract` can work. This is a limit of the domain's `in_region(socket,home)`, not of the
  learning.
- **No fence-free run comes close.** Their best checkpoints restore G in 1–4 scenes. §4 separates two
  causes: damage to the scene, and a collapse of training.

**References and baselines** (once each, on the same 50 test scenes):

| Condition | G robust (Boolean) | Stabilized | Largest rise | G+ / concealed |
|---|---|---|---|---|
| SCRIPTED slide and 8 mm press in the library | 50/50 (50) | 50/50 | 0.01 mm | 50 / 0 |
| SCRIPTED press, positive-only goal | 0/50 | 50/50 | 0.01 mm | 50 / 50 |
| Library only (no hole) | no plan; the steps stop at `extract`'s precondition `pressing`, 50/50 | n/a | n/a | 0 / 0 |
| Unsupported extraction (left hand at rest) | 0/50 | 0/50 | 147.3–147.5 mm | 0 / 0 |
| Waiting pose, no skill | 0/50 | 0/50 | 147.3–147.5 mm | 0 / 0 |

The waiting pose gives no support: from it, the socket lifts with the peg exactly as with the hand at
rest.

## 2. What ran

- **8 runs:** 4 with the four fences in the reward (main) and 4 without (ablation), SAC seeds 0–3, the
  same settings, scenes, validation and selection (PROTOCOL §4). No run crashed or was resumed.
- **Time:** 11–36 hours per run, 4 at once, from 2026-12-17 19:19 to 2026-12-20 09:26. Stage 4 took 7–11
  minutes per run.
- **Discovery:** every run's training episodes found a press with the contract held within the first
  19,160 decisions. Random actions alone had found none in 1,000 episodes (feasibility study, XP).
- **The futility stop never fired.**

## 3. Training (`A/learning_curves.png`, `A/training_return.png`)

**Main runs.**
- Validation C_exec rose from 0–15% at 25k decisions to 90% or more by 175k–225k in all four.
- Seeds 0, 2 and 3 met the success stop (3 validations in a row at 95% or more) at 325k, 775k and
  550k. Seed 1 never strung three together and used the budget; it reached 100% at 850k.
- Training return rose to about +27 per episode and stayed there in all four.

**The validation–test gap.** Every main run's selected checkpoint scored 20/20 on validation and
reproduced it, but on the 50 test scenes the contract held in 50, 40, 48 and 38. Selection takes the best
of 13–40 checkpoints on 20 scenes, so the selected score is biased upward. Seeds 1 and 3, with the larger
gaps, are also the runs that push the socket furthest (median shift at the stop 8.7 and 9.4 mm against
1.2 and 3.2 mm), close to where `in_region(socket,home)` stops being robustly true (13.1 mm).

## 4. The fence-free ablation

The fence terms are the only difference (PROTOCOL §2; tested before training). This time they matter.

**What the fence-free presses do** (their selected checkpoints, all at 25k):
- In Stage 4 they reach the target in 41–50 test scenes, but leave every fence robustly held in only
  4–18.
- They push the socket further: in the Stage 3 test, the median shift at the stop is 12.7–18.9 mm
  (main runs 1.2–9.4 mm). In Stage 4 the largest shift is 33–52 mm, apart from 2 scenes in which seed 1
  knocked the socket about 0.8 m away.
- The executive then refuses `extract` in 20–39 scenes, because `in_socket(peg)` or `grasped(peg,right)`
  no longer robustly holds. The contract catches the damage before the lift.

**Three of the four fence-free runs collapsed in training** (`A/training_return.png`):
- Seeds 1, 2 and 3 first learned to press, seed 2 only in part: training return rose to +26, −1 and
  +27 per episode.
- Then each fell to −40, the reward's minimum, at about 125k, 150k and 275k decisions, and stayed there
  to the end of the budget. The left hand moves away from the socket (0.26–1.09 m from the press point
  at the last validation) and never presses.
- This is a failure of the optimisation, not what the fence-free reward prefers: pressing earns more,
  and these runs had found it.
- Fence-free seed 0 did not collapse. It presses in every episode (return about +31) but shoves the
  socket, so its contract almost never holds; its best validation was 10%, at 25k.

**A possible reason for the collapse, not tested.** Away from the press, the fence-free reward is a flat
−1 per decision, so nothing pulls a drifting policy back. In the main runs the `tcp_near` fence
penalizes leaving the socket's vicinity. If so, the fences did two things here: they kept the press from
damaging the scene (seed 0 shows this alone), and they may have kept the policy near the task.

**Unequal training at the selected checkpoints.** Every fence-free run's best checkpoint is its first
(25k), before any collapse; the main runs' are at 225k–850k. The Stage 4 comparison is between those
checkpoints, as the protocol's selection rule gives them.

## 5. Stage 4: the whole inverse

`grasp → approach → HOLE[pressing] → extract → withdraw`, run by the frozen press executive, with the
learned press in the hole.

Where each episode first failed:

| Run | All steps, G met | All steps, G unmet | `extract` refused (precondition) | `extract` effect `above(peg,socket)` not measured | The press failed |
|---|---|---|---|---|---|
| Main 0 | 50 | 0 | 0 | 0 | 0 |
| Main 1 | 13 | 2 | 0 | 35 | 0 |
| Main 2 | 48 | 0 | 2 | 0 | 0 |
| Main 3 | 5 | 2 | 9 | 34 | 0 |
| Fence-free 0 | 4 | 1 | 36 | 9 | 0 |
| Fence-free 1 | 1 | 2 | 39 | 5 | 3 |
| Fence-free 2 | 3 | 1 | 27 | 16 | 3 |
| Fence-free 3 | 4 | 9 | 20 | 8 | 9 |

- "All steps, G unmet": in every such episode the only unmet literal is `in_region(socket,home)`, left
  uncertain (0.34–0.79) at the end.
- The executive never hides a failure: it retries `extract` up to 3 times, reports, and stops.

## 6. The home/extraction mismatch

**The press's contract can hold while the next step cannot work.**

| Run | Contract held at the press's end | ...and G met | ...and G not met |
|---|---|---|---|
| Main 0 | 50 | 50 | 0 |
| Main 1 | 40 | 13 | **27** |
| Main 2 | 48 | 48 | 0 |
| Main 3 | 38 | 5 | **33** |
| Fence-free 0 | 12 | 4 | 8 |
| Fence-free 1 | 4 | 1 | 3 |
| Fence-free 2 | 14 | 3 | 11 |
| Fence-free 3 | 18 | 4 | 14 |

- **Why:** `in_region(socket,home)` stays robustly true up to 13.1 mm from home. The right hand lifts the
  peg straight up from where it holds it, but `above(peg,socket)` needs the peg's tip within about 8 mm
  of the socket's axis. A press that leaves the socket 6–13 mm away meets its contract, and the lift then
  misses `above`, or the peg stays in.
- **The socket also keeps moving during the lift.** The left hand keeps its set-point, so a press that
  ends with a sideways lead drags the socket further. In the comparison video's fence-free panel, the
  socket is 8.0 mm from home at the press's end and 11.8 mm at the largest rise.
- **Shift alone does not separate success from failure.** For main seed 1, G was met with shifts of
  5.8–10.7 mm before `extract` and missed with 5.9–18.8 mm. Direction and the set-point's lead probably
  matter too.
- **The forward skill shows the same gap.** In 4 restored scenes (main seed 3: 9218, 9237; fence-free
  seed 0: 9208; fence-free seed 1: 9215), G was robustly met with `in_region(socket,home)` at 0.83–0.85,
  and the forward skill run again then failed to insert the peg. G is the forward skill's precondition,
  so a met G should let it run.
- **In seeds 1 and 3 the executive also ran `extract` when the contract did not hold** (10 and 12 scenes):
  `in_region(socket,home)` is a fence only because the goal contains it, and it is not one of
  `extract`'s preconditions.
- **What this is:** a modelling limit of this domain. The derived contract preserves what the goal and the
  suffix's preconditions name, and nothing names "the socket is close enough for a straight lift". The
  frozen Method did what it specifies. The investigation of whether tightening `in_region(socket,home)`
  alone closes the gap is in `../press_home_20261218/`.

## 7. Physical stabilization and symbolic restoration

Reported apart, as before.
- **Main runs:** the socket rose at most 0.53, 2.0, 0.8 and 1.78 mm in the first lift. Every episode
  that met G was also stabilized. Seeds 1 and 3 have 11 and 3 lifts above 1 mm, all in episodes that
  failed G; seed 3's other 9 unstabilized episodes are those in which `extract` was refused, so no lift
  ran.
- **`pressing` during the lift:** its force reading dips while the socket stays down, as found in Stage 0c.
  At its lowest it was robustly false in 21, 48, 40 and 37 of the main runs' lifts. The executive checks
  between steps only, so this does not affect execution; the frame assumption holds for the physics, not
  for this reading.

## 8. Option B did not run

The rule fixed before training (PROTOCOL §7): option B runs if fewer than 3 of the 4 main runs meet the
Stage 3 pass mark (selected validation C_exec ≥ 0.9). All four met it. B's protocol and pre-check stay in
the record unused. Stage 4's failures for seeds 1 and 3 come from the mismatch in §6, which a curriculum
would not address.

## 9. The learned operator, put back

- **Main runs:** the operator extracted (min_max) from 10 runs of each learned press on scenes 9300–9309
  has `+pressing(socket,left)` as its only effect, and the four fences and `¬pressing`, `¬above` as its
  preconditions. With it in the library the planner finds the full plan with no hole, and the results
  equal the "full" condition: 50, 13, 48 and 5.
- **Fence-free seeds 2 and 3:** in 1 and 3 of their 10 runs `pressing` ended uncertain (0.54 and
  0.39 at worst), so the extractor keeps no effect, the planner finds no plan, and "relearned" restores 0.
  This is the extractor working as specified: an unreliable skill is not modelled as achieving the press.

## 10. Videos (local only; hashes in `video/README.md`)

Chosen before any result (PROTOCOL §8): the main run with SAC seed 0, its selected checkpoint, test scene
9200.
- `/workspace/inverse-skills-dev/artifacts/press_reach_train_20261217/video/learned_forward_inverse_seed9200.mp4`:
  the forward skill, the planned inverse with the LEARNED press, the forward skill again. G met, rise
  0.0 mm.
- `/workspace/inverse-skills-dev/artifacts/press_reach_train_20261217/video/comparison_seed9200.mp4`:
  five panels: unsupported (147.3 mm rise), waiting pose (147.3 mm), SCRIPTED press (0.0 mm), LEARNED main
  (0.0 mm), LEARNED fence-free (0.71 mm, G not met: the mismatch of §6).
- Each has a still sheet (`_sheet.png`) beside it. Every number in the videos matches the Stage 4 record of
  scene 9200.

Seed 0 is the best main run; the protocol fixed it before the results. The failure mode of seeds 1 and 3
appears in the fence-free panel, not in a main-run video.

## 11. Limits and notes

- **Selection bias:** §3. Test results, not validation, are what the pass marks use.
- **The fence-free comparison is confounded by the collapse** (§4) and by the unequal checkpoints.
- **No significance claims;** 4 seeds per condition.
- **Written after the freeze, while training ran:** `scripts/press_reach_summarize.py` (this report's
  numbers and figures) and `stage4_runner.sh` (starts Stage 4 when a run finishes). Neither touches a
  frozen file or changes a result. The video script was written after option A's freeze, as B's freeze
  records.
- **My watcher missed one event** (main seed 0's end, 2026-12-18 06:44) because of a bug in its event
  count. The runs and Stage 4 were unaffected; the runner started that Stage 4 on time.

## 12. Files

In git: this report; `A/results.json`; `A/learning_curves.{png,pdf}`, `A/learning_curves_data.csv`,
`A/training_return.{png,pdf}`; each run's `config.json` and `summary.json`; the Stage 4 records
(`A/stage4/*.json`, `stage4/references_*.json`); `jobs_a.jsonl.events`; `stage4_runner.sh`;
`video/README.md`; `scripts/press_reach_summarize.py`.

Local only, with SHA-256 in each `summary.json` or `video/README.md`: checkpoints, replay buffers,
`progress.json`, per-episode training records, logs, videos.
