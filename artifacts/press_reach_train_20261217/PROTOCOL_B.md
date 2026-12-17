# SocketPress with a reaching handoff: option B, the waiting-distance curriculum (2026-12-17)

**Status:** FROZEN 2026-12-17 with its pre-check (§2), file hashes in `frozen_b.json`. That is before any
option B training run and before option A's outcome is known (A's main runs were at their first
validations). It applies only if PROTOCOL.md §7's rule calls for option B.

**Approved by you (2026-12-17):** "If plain SAC fails to learn reliably across the four main seeds, you
are authorized to proceed with option B without waiting for further approval: introduce a gradual
waiting-distance curriculum during training only, following the SocketPeg precedent. Freeze the
curriculum protocol before training, apply it equally to both conditions, and preserve the original
attempt's results. All validation and final evaluation must start from the full, outside-plate handoff."

**Option A stays in the record unchanged:** PROTOCOL.md, its runs in `A/`, and its Stage 4. Its
fence-free runs run to the end.

**Not changed from option A** (PROTOCOL.md):
- the Method, the predicates, the learning problem, the reward and its fence-free ablation;
- the environment's observation, action interface, 40-decision episode and handoff cache
  (`PressReachEnv`, unchanged; the curriculum is a subclass);
- the SAC settings, the scenes (training 9000–9031, validation 9100–9119, test 9200–9249, extraction
  9300–9309), the 1,000,000-decision budget, validation every 25,000 decisions, the success stop, the
  selection rule, the pass mark, Stage 4 and its pass marks.

The test scenes are the ones option A uses. Each option's selection is final before its test runs, and
no choice in B depends on A's test results.

## 1. What changes, and only this

**1. A start-state curriculum, in training episodes only** (`press_reach_curriculum.PressReachCurriculumEnv`,
tested in `tests/test_press_reach_curriculum.py`):
- **Where an episode starts:** after the cached handoff, the left hand slides to

  start = g + u · (h − g)

  where g is the hover point, 5 mm above the press point (SocketPress's old handoff); h is the hand at the
  handoff, the waiting pose 165 mm back at the same height; and u is drawn uniformly from [0, p] at each
  training episode's reset.
- **The schedule:** p = min(1, t / 200,000), where t is the number of decisions so far. After 200,000
  decisions the starts are uniform over the whole segment, from the hover (u = 0) to the waiting pose
  (u = 1). 200,000 is 20% of the budget, as SocketPeg v2's 30,000 of 150,000.
- **The motion:** the scripted slide's own (`prim.move` at the slide's speed, tolerance 3 mm), stopped at
  the start. The gripper stays closed; the right arm keeps its set-point.
- **A safeguard:** if a start fails any handoff condition robustly, the episode starts from the handoff
  itself, and the fallback is counted. §2 checks that this does not happen.
- It cannot be combined with `exact_handoff`, so **validation, the test and Stage 4 always start from the
  full, outside-plate handoff.**

**2. The futility stop, restated for the full handoff.** Option A's rule (no training episode yet
reached the target with every fence held) would be met at once by curriculum episodes that start above
the press point. So: **at the 500,000-decision validation, stop if no validation so far has had
C_exec > 0** ("never discovered from the handoff"). 500,000 is the 200,000 the curriculum needs to reach
the full range, plus option A's 300,000.

**3. More is recorded,** without changing what is selected: for the training episodes since the
previous validation, p, the mean u, the fallbacks, and the target and contract reached from starts with
u ≥ 0.9.

**Scripts:** `scripts/press_reach_train_curriculum.py` imports option A's settings and pieces from
`press_reach_train.py`, and the judging and selection from `press_stage3_train.py`, so they are
identical. Stage 4 and the videos use option A's scripts unchanged.

## 2. Before training: the pre-check (`scripts/press_reach_curriculum_check.py`)

On the training scenes 9000–9031 (cached handoffs), u set directly:
- **starts:** every scene × u ∈ {0, 0.25, 0.5, 0.75, 1}, 160 in all;
- **exploration:** uniform random actions, as SAC's first 10,000 decisions, for 40 decisions: 10 episodes
  per scene at u = 0, 5 at u = 0.25, 0.5 and 0.75 (800 in all).

**Gates, fixed in the script before it ran:**
- **G1:** every start valid (160/160), and the socket's shift from home within 1 mm of its shift at the
  handoff;
- **G2:** at u = 0, at least 1% of random episodes reach the target with every fence held. Option A's
  full handoff gave 0 of 1,000 (feasibility study, part XP).

**Results** (`B_precheck/precheck.json`, 58 minutes, run 2026-12-17 while option A's main runs trained):

| | Result |
|---|---|
| Starts valid (every handoff condition robustly held, no fallback) | 160/160 |
| Hand at its start, from the nominal point on the segment | at most 4.6 mm |
| Socket's shift changed by the slide | at most 0.04 mm |
| **G1** | **PASS** |

| Random episodes from u | Episodes | Target reached | With every fence held | A fence broken |
|---|---|---|---|---|
| 0 (the hover) | 320 | 6 | **3 (0.9%)** | 304 |
| 0.25 | 160 | 2 | 1 (0.6%) | 150 |
| 0.5 | 160 | 2 | 0 | 155 |
| 0.75 | 160 | 1 | 0 | 156 |
| 1 (the handoff; feasibility study XP) | 1,000 | 4 | 0 | — |

**G2: FAIL** (0.9% at u = 0; the mark was 1%).

**What this means:**
- **Even from the hover, uniform random actions rarely press validly** in this interface. A random
  lateral action moves the hand up to about 45 mm in one decision, so the hand rarely stays inside the
  20 mm press zone, and in 95% of episodes it leaves the 20 cm vicinity.
- **The curriculum's easy end is still easier than the handoff** for random exploration: 3 of 320 against
  0 of 1,000.
- **Random exploration understates what SAC finds.** Option A's four main runs, at their first
  validation (25,000 decisions, all from the full handoff), had already reached the target with every
  fence held in 6, 41, 7 and 15 of their 625 training episodes. Two of them validated at C_exec 10% and
  15%.

**Decided now, before option A's outcome is known:** if PROTOCOL.md §7 calls for option B, it runs as
written here, and the report states that G2 failed and why. The failed gate does not change B's design.
I would only stop and ask you if a problem needed a change to the frozen Method.

## 3. Training, and the order of the runs

| Condition | Runs | Reward |
|---|---|---|
| **with fences**, the main runs | SAC seeds 0–3 | `hole_reward` with the four fences |
| **fence-free**, the ablation | SAC seeds 0–3 | `hole_reward` with no fences |

**Stopping rules, the same for all eight runs:** success (3 consecutive validations with C_exec ≥ 0.95);
futility (§1.2); budget (1,000,000 decisions).

**Order:** the queue keeps at most 4 runs at once. Once option B is decided, its four main runs go
ahead of any option A run that has not started; option A's remaining runs follow, then B's fence-free
runs. The order changes no run: each run depends only on its own seed and condition.

## 4. Stage 4, videos and reporting

As PROTOCOL.md §6 and §8, with option B's runs, written to `B/stage4/` and `video_B/`.

**The video script** (`scripts/press_reach_learned_video.py`, used for options A and B) was written after
option A's freeze, while A trained, and is frozen here. It follows PROTOCOL.md §8's choice (scene 9200;
SAC seed 0 of each condition; unsupported, waiting only, scripted, learned with fences, learned
fence-free) and was smoke-tested only on debugging scene 8004 with the untrained smoke checkpoints. The pass marks are
the same. The report gives options A and B side by side, per seed and per condition, and states that B's
training episodes started nearer than the handoff while its validation, test and Stage 4 did not.
