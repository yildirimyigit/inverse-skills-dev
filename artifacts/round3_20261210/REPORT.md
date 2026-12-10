# Round 3, StowCube: the chosen hole against the refused hole

Protocol: PLAN.md, written before training, with two dated corrections. Neither changes the
protocol: a score curve in the description, and the reproduction criterion. Records:
`results.json` (from `summarize.py`), `R2_eval/`, `R1_training/`, and the figure
`paper/learning_curves.{png,pdf}`.

## Checks

| Check | Result |
|---|---|
| Evaluator regression: Round 2's policy through the new evaluator | 50/50 of Round 2's Stage 4 "full" rows reproduced, row for row |
| Retrained chosen seed 0 against Round 2 | all 32 policy tensors identical (selected and final); validation history identical; same selected checkpoint (116k) |

## 1. Complete restoration on the test scenes (PLAN §4.1)

Stage 4's "full" plan on scenes 5000–5049, robust signed goal:

| SAC seed | Chosen | Refused |
|---|---|---|
| 0 | 48/50 | 48/50 |
| 1 | 48/50 | 48/50 |
| 2 | 48/50 | 31/50 |
| 3 | 48/50 | 37/50 |
| median (range) | 48 (48–48) | 42.5 (31–48) |

- **Two failures are common to all 8 policies:** scenes 5006 and 5037. There the prefix's pick(B)
  fails before any hole runs; these are the two invalid-handoff scenes of Round 2.
- **On the 48 valid scenes:** the chosen hole restores 48/48 with every seed; the refused hole
  48/48, 48/48, 37/48 and 31/48.
- The Boolean verdicts agree, except refused seeds 2 and 3 (33 and 38).

## 2. Learning efficiency (PLAN §4.2)

Validation scenes 4000–4019, a checkpoint every 4,000 interactions:

| | Chosen | Refused |
|---|---|---|
| skill contract ≥ 90%, first reached | 4k in all 4 seeds | 12k, 24k, 12k, 16k |
| complete restoration ≥ 90%, first reached | 4k in all 4 seeds | 32k, 24k, 60k, 32k |
| after first reaching 90%, the lowest skill contract | 0.8–1.0 | 0.0, 0.0, 0.0, 0.85 |
| after first reaching 90%, the lowest complete restoration | 0.85–1.0 | 0.0, 0.0, 0.0, 0.80 |
| complete restoration at the selected checkpoint | 1.0 in all 4 | 1.0, 0.95, 0.65, 0.80 |
| Stage 3 (selected C_exec ≥ 0.9), skill test C_exec on 5000–5049 | pass in 4/4; 1.00 in all | pass in 4/4; 1.00, 0.98, 1.00, 0.98 |

- **Speed.** The chosen hole reaches 90% complete restoration at the first checkpoint. The refused
  hole needs 6–15 times as many interactions.
- **Stability.** Three of the four refused runs later collapse to 0% for stretches of training
  (figure); none of the chosen runs does.
- **Selection.** Selection on the skill's own contract picks refused checkpoints whose complete
  restoration is as low as 65%. The refused skill can meet its own contract and still hand over a
  state the library handles badly. For the chosen skill the two measures agree.

## 3. Downstream failures (PLAN §4.3)

- **During the hole, neither hole broke a fence** at its stopping point, in any test episode.
- **Every extra refused failure is downstream,** after the learned step:

  | | Seed 2 | Seed 3 |
  |---|---|---|
  | B found off its source at the end | 15 | 9 |
  | place(A) fails | 1 | 2 |
  | pick(A) fails | 1 | — |

  This is the composition cost the feasibility study found with scripted controllers. The library
  pick(A), started from the hand's pose after a long drag, can knock A into B.
- **The two refused policies that restore 48/48 (seeds 0 and 1)** learned endings that compose
  well. So the cost depends on the policy; it is not certain.

## 4. What this supports, and what it does not

- **Supported.** Under identical conditions — the same registry, reward formula, fences, prefix,
  suffix, interface and protocol, with only the target literal different — the capability the planner
  selected:
  - learns 6–15 times faster to 90% complete restoration;
  - stays there (3 of 4 refused runs collapse);
  - restores more often at test (48/48 on valid scenes in 4/4 seeds, against 2/4).
- **Not supported.** That the upstream preference is needed to choose it in this task. In Stow the
  two hole sets tie on planning cost, and the planner's tie order would also return the chosen set.
  The bimanual task is where the preference overrides the cost order.
- **Sample size.** 4 seeds per hole. These are descriptive comparisons, without significance tests.

## Supplementary: reuse (feasibility study, 2026-12-09)

The Round 2 policy, unchanged, restored a different forward task ("stow A only"), planned with the
learned operator and no holes, in 16/16 scenes with a valid handoff.
