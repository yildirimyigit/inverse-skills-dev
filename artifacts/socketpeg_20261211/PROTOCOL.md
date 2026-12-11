# SocketPeg (bimanual): the frozen protocol (2026-12-11)

**Status:** FROZEN 2026-12-11, before any training, after the feasibility recheck of §1. It collects decisions
that were already approved. Nothing in it is new except the details in §6, which follow from them.

**Sources, all approved by you:**
- `round3_20261210/BIMANUAL_DRAFT.md` §3, approved 2026-12-10, except the layout;
- **the layout:** your decision of 2026-12-11 to keep the validated facing-arm layout (§3.4), with
  no real-robot considerations;
- **the reset fix:** d7753a7, approved 2026-12-11;
- **P4:** `p4_ablations_20261211/PLAN.md` §A2 (SocketPeg's positive-only plan) and §B (the fence-term
  ablation), approved 2026-12-11.

**The Method stays frozen:**
- the exact planner (fe374f0), the min_max extractor and signed literals;
- robust judging (true at 0.8 or more, false at 0.2 or less);
- `hole_reward`, the executive and the predicates;
- the domain, the scene and every value in BIMANUAL_DRAFT §3.

## 1. Feasibility after the reset fix

**Rerun:** Stages 0–2, with the same scripts, scenes and arguments as the committed records, into
`F_feasibility/`. `F_feasibility/compare.py` compares them scene by scene and writes `compare.json`.

**Pass marks, set before the rerun:**
- **Stage 0:**
  - the inverse with the scripted securing grasp restores the start in 10/10, with no
    model-versus-world difference;
  - the unsecured extraction lifts the socket off home in 10/10;
  - no grip that is robustly secured fails to extract;
  - at ManiSkill's default numerics the lift disappears (0/3);
- **Stage 1:** the same signed goal;
- **Stage 2:** the same plan, the same hole sets and the same learning problem (hole spec).

### 1a. Results: every pass mark met

**Record:** `F_feasibility/compare.json`.

| Check | Committed (before the fix) | After the fix |
|---|---|---|
| Stage 0 A: the inverse with the scripted grasp restores the start | 10/10, no difference | **10/10**, no difference; largest final-score change 0.016 |
| Stage 0 B: the unsecured extraction lifts the socket off home | 10/10 (137–138 mm) | **10/10** (137–138 mm) |
| Stage 0 C: robustly secured grips that extract successfully | 153/153 | **153/153** |
| Stage 0 C: uncertain grips that do | 58/62 | 57/61 |
| Stage 0 C: robustly unsecured grips that do | 24/73 | 28/74 |
| Stage 0 D: default numerics, the socket leaves home | 0/3 | **0/3** |
| Stage 1: the signed goal | 8 literals | **identical** |
| Stage 2: plan, library only, with the scripted grasp, hole sets, hole spec | — | **identical**; passes |

**The 5 of 288 sweep grips whose outcome changed:**
- all five are light grips (2.5 N or 0 N) that `secured` judges robustly false (scores 0.001–0.037), so
  the robust thresholds hold in both directions;
- four failed before and succeed now, one the reverse;
- their secured scores are unchanged (one moved by 0.0003);
- only the borderline pull came out differently. That is where the old reset let an outcome depend on
  the episode before.

**The freeze therefore goes ahead,** with the committed hole spec `artifacts/socket/hole_spec.json`,
whose rerun is byte-for-byte equal.

## 2. What is trained

| Condition | Runs | Reward | Script |
|---|---|---|---|
| **with fences**: the main runs | SAC seeds 0–3 | `hole_reward` with the spec's fences: R = V̂_secured + Σ min(0, V̂_fence) | `scripts/socket_stage3_train.py --reward with_fences` |
| **target only**: P4 B | SAC seeds 0–3 | the same function with no fences: R = V̂_secured | `scripts/socket_stage3_train.py --reward target_only` |

**Identical in both, as BIMANUAL_DRAFT §3.6–3.7 fixes them:**
- **the learning problem:** `artifacts/socket/hole_spec.json`. The target is secured(socket,left); the
  fences are in_region(socket,home) and in_socket(peg); the prefix is the forward insertion, then
  approach(socket,left);
- **the observation (10-D) and the action (4-D):** the left hand only; the right arm holds;
- **the episode:** 40 steps;
- **SAC (stable-baselines3 2.8.0):** learning starts at 1,000; batch 256; one gradient step per
  interaction; other settings default; 30,000 interactions;
- **scenes:** training 0–31 (cached handoffs); validation 500–519 and test 1000–1049 (fresh
  handoffs); extraction 600–609;
- **validation:** every 2,500 interactions, keeping a checkpoint each time;
- **selection:** the highest validation contract at the stop, C_exec, the earliest checkpoint among
  equals;
- **the executive:** contract verification and termination. It stops a learned step when its target
  first robustly holds, at most 40 steps and 3 attempts.

**The one difference** is the reward's fence terms. `SocketHoleEnv(fence_reward=False)`;
`tests/test_socket_fence_free.py` checks that the same actions give the same observations,
information and fence scores, and only the reward differs.

**Stated, from PLAN.md §B:** selection uses the contract, so the fences still take part in selecting the
"target only" checkpoint. Every checkpoint's fence breaches are recorded, so the effect can also be
read without the selection.

**Compute:** at most 4 runs at once. The 4 main runs first, then the 4 "target only" runs.

## 3. Evaluation

**On the test scenes 1000–1049, by each run's selected checkpoint:**

| Measure | Runs | Where | Pass mark or use |
|---|---|---|---|
| **Stage 3:** the contract at the stop, C_exec (one execution, no retries) | all 8 | the training script, after selection | selected validation C_exec ≥ 0.9 (Stow's); reported for every run |
| **Stage 4 "full":** the planned inverse, the hole filled by the learned skill, complete signed goal, robust (Boolean beside) | all 8 | `scripts/socket_stage4_execute.py policy` | ≥ 0.8 for the main runs |
| **Stage 4 "relearned":** the learned operator modelled from the skill's own executions on 600–609, planned with no hole | the 4 main | the same | ≥ 0.8, and the extracted effects contain secured(socket,left) |
| **Stage 4 "positive only"** (P4 A2): planned with (G+, ∅) | the 4 main | the same | reported: G+ and G, robust and Boolean, and the literals left unmet against the planner's prediction ¬tcp_near(peg,right) |
| **Stage 4 "scripted"** and **"scripted, positive only":** the scripted securing grasp added to the library | once | `socket_stage4_execute.py scripted` | the reference |
| **Stage 4 "library only"** | once | the same | reported (expected: no plan; the steps without the hole stop at extract's precondition) |
| **Does secured predict extraction?** Every learned securing the executive accepts: after the first extract, are the peg out and the socket robustly home? And how many attempts end uncertain? | all 8 | from Stage 4 "full" | reported; any failure after a robustly secured grip is flagged |
| **Learning:** the first validation checkpoint at ≥ 90% C_exec | all 8 | training | reported |
| **Learning:** complete restoration on validation 500–519 at every checkpoint ("full"); never used for selection | the 4 main | `socket_stage4_execute.py curve` | the first checkpoint at ≥ 90% |
| **Physical:** the socket's largest shift during securing; the peak pinch force | all 8 | Stage 3 test and Stage 4 "full" | reported |

**The P4 B measures, per seed, both conditions** (PLAN.md §B):
1. target achievement at the stop;
2. fence violations at termination: each fence robustly broken where the skill stops;
3. fence violations throughout execution, at every control step the skill runs, counted in episodes
   and in steps:
   - robustly broken (score ≤ 0.2) is the measure; not robustly held (< 0.8) is recorded beside it;
   - also the socket's largest shift from home, and whether the peg left the socket;
   - from the Stage 3 test (one execution, to the stop) and from Stage 4 "full" (every attempt);
4. complete restoration: Stage 4 "full".

## 4. Reporting

- Per seed and per condition, with medians and ranges over the 4 seeds. No significance claims
  beyond what 4 seeds support.
- **No gate:** every run is evaluated, whatever its Stage 3 result.
- **Reported whatever they show,** including any result that does not favour the method.
- Checkpoints and logs stay local; their SHA-256 are in each run's `summary.json`, and Stage 4 checks
  them before loading.

## 5. Stop and report if

- the feasibility recheck (§1) fails any pass mark;
- the plan at the Stage 2 start differs from the one in the hole spec (Stage 4 refuses to run);
- a correctness problem needs a new decision.

## 6. Details fixed at the freeze

They follow from the approved protocol. They are written here so that they are not chosen after
the results.

- **Validation and Stage 3 test episodes:**
  - the policy runs for the full 40-step horizon from a fresh handoff;
  - they are judged at the first state where the target robustly holds, the executive's stop. A
    target never reached fails;
  - the "throughout execution" measures cover the steps up to that stop (all 40 if never reached).
- **Stage 4's forward skill:** checked as in Stow. The forward operator's signed effects must robustly
  hold, and the measured state must equal Stage 2's. If not, the scene is re-rolled at
  seed + 10,000 k (at most 5 tries) and the re-roll is recorded.
- **"After the first extract":** the scene right after the first call of extract(peg,right). A retry
  would start from a different scene.
- **How Stage 4 records what the executive does not:**
  - it wraps two of the executive's entries for the duration of an episode, the extract primitive
    and run_learned;
  - they record scenes and pass everything else through. No source file of the executive changes.
- **The scripted reference in training:** `socket_skill_io.scripted_secure`, on the validation scenes
  once per run, as Stow's training did.
