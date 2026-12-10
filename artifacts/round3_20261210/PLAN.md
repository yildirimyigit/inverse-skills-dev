# Round 3, StowCube: the chosen hole against the refused hole

Written 2026-12-10, before any code change or training for this round. Approved scope (2026-12-10):
train the refused hole with four seeds and the chosen hole with three more, under the Round 2
protocol. Evaluate complete restoration, learning efficiency and downstream library failures. Keep
the registry, reward and evaluation protocol unchanged, and report the cost tie.

## 1. What this shows, and what it does not

- **The claim.** Under identical conditions, the capability the planner selected,
  clear_of_walls(A), gives better restoration than the capability it refused,
  in_region(A, src_a).
- **The cost tie.** In Stow the two sets tie on planning cost (1, 0, 7), and without the upstream
  preference the planner's tie order would return the chosen set anyway (feasibility report §1.1).
  So this comparison shows the benefit of the selected capability, not the benefit of switching the
  preference on. The bimanual task, where the preference overrides the cost order, is the place for
  that claim.

## 2. The two learning problems

| | Chosen | Refused |
|---|---|---|
| Spec | `artifacts/signed_literals_20261111/E2_stage2/stow_hole_spec.json` (sha256 e29e878f…) | `artifacts/feasibility_20261209/stow/refused_hole_spec.json` (sha256 50a75966…) |
| Target | clear_of_walls(cube_a) | in_region(cube_a, src_a) |
| Plan | pick(B), place(B,src_b), approach(A), **HOLE**, pick(A), place(A,src_a), retreat_to_safe | the same, with the refused hole |

- **What is identical:** fences {in_region(B,src_b), ¬in_region(B,mouth)}, prefix, suffix, start,
  registry, reward formula (`hole_reward`), the 2-D action, the 4-D observation, horizon 40.
- **What differs:** the target, and one extra handoff condition, ¬in_region(A, src_a), which is true
  at every handoff.
- **Where the refused spec comes from:** the planner's own uniform-cost search, given the refused
  set. Of its two equally cheap plans, the one with the chosen plan's steps is used; the other parks
  B on A's source, which is physically impossible.
- **Known before training (pre-registered):**
  - The refused target's score stays below 0.02 for the first 7 of its 13 cm. Its reward is nearly
    flat there; the chosen target's score moves from the first millimetre.
  - Scripted references needed about 3 times the steps for the refused hole (12–26 against 4–16).
  - The complete goal was lower with perfect scripted execution (10–13/20 against 18–19/20), because
    the library pick(A) knocks A into B after the long drag.

## 3. Training (unchanged from Round 2 §1.4)

- **Script:** `scripts/stow_stage3_train.py`, with the Round 2 settings:
  - 120,000 interactions, validation every 4,000, curriculum over 60,000;
  - training scenes 0–31, validation 4000–4019, test 5000–5049.
- **Runs:** SAC seeds 0–3 for both holes, 8 runs.
  - The chosen hole's seed 0 is retrained, so that its 30 checkpoints exist for §4.2.
  - It must reproduce Round 2's selected and final weights byte for byte (sha256 7743f814… and
    afdfb6ae…). If it does not, I stop and report.
- **The one code change:** an opt-in `--keep-checkpoints` flag. It saves every validated checkpoint
  as `ckpt_<interactions>.zip`. It is off by default, so earlier commands behave exactly as before.
- **Selection, per run, unchanged:** the highest C_exec, then the highest P10, then the latest.
- **No gate.** The Stage 3 pass criterion (C_exec ≥ 0.9) is reported, but every run is evaluated.
- **Compute:** at most 4 runs at once.

## 4. Measures

### 4.1 Primary: complete restoration on the test scenes

For each of the 8 selected policies, on test scenes 5000–5049:
- **The run:** Stage 4's "full" condition, using Stage 4's own functions — the forward skill with its
  re-roll, `execute_plan`, and the executive unchanged (40 steps, up to 3 attempts).
- **The plan:** planned in every episode from the measured state.
  - Chosen: the planner's plan.
  - Refused: the planner's cheapest plan for the refused set with the chosen plan's steps, as in §2.
- **The judgement:** the complete signed goal, robustly, with the Boolean verdict beside it.
- **Regression first.** Before any new policy is evaluated, the new evaluator must reproduce Round 2's
  "full" rows on 5000–5049 for Round 2's policy, row for row.

### 4.2 Learning efficiency

- **The skill:** C_exec on validation per checkpoint, from training as before. Reported per run:
  - the first checkpoint at ≥ 0.9;
  - whether it stays at ≥ 0.9.
- **The system:** every saved checkpoint runs the full plan of §4.1 on validation scenes 4000–4019.
  Reported per run:
  - the curve;
  - the first checkpoint at ≥ 90% complete goal, or that it never gets there.

  Never used for selection.

### 4.3 Downstream failures

For every failed test episode, the first failing step and why:
- the hole: target not reached in 3 attempts, or a fence broken during the hole;
- a library step: which one, and its measured postcondition;
- or the goal literals unmet at the end.

Model–world divergences are recorded as in Stage 4.

### 4.4 Also reported

- The skill test from training: C_exec on 5000–5049.
- The scripted references from the feasibility study, as context.

## 5. Reporting

- Per seed and per hole.
- Medians and ranges over the 4 seeds.
- No significance claims beyond what 4 seeds support.
- The cost tie stated with the result.
- Records in this folder. Large checkpoints stay local and are listed by sha256.

## Correction, 2026-12-10, after training started (no protocol change)

§2 described the score with the logistic curve. The registry's score is 0.5·(1 + tanh(margin/T)),
which I checked against the registry itself. Corrected:
- the refused target scores 0.000 from 130 mm down to about 45 mm, and 0.018 at 40 mm;
- its reward is therefore flat for about the first 9 of the 13 cm, not 7;
- it holds robustly within ±13 mm of src_a, a 26 mm window, not the 12 mm the feasibility report
  stated;
- the chosen target scores 0.119 at the start and 0.88 by 90 mm.

## Correction 2, 2026-12-10, after batch 1 (the criterion, not the result)

§3 asked for the retrained seed 0 to reproduce Round 2's checkpoints "byte for byte (sha256)". That
was the wrong test. A Stable-Baselines3 zip also stores wall-clock data, and Round 2's own
`weights_check.py` says the files' sha256 differ between identical runs, so it compares the policy
tensors. Applied here:
- all 32 policy tensors of the selected and the final checkpoints are identical to Round 2's;
- only the zip members `data` and `system_info.txt` differ;
- the 30-checkpoint validation history is identical in every measure;
- the same checkpoint, 116,000, is selected.

Reproduction holds. The criterion is now the tensors, in `evaluate_all.py` too.

## 6. Stop and report if

- the retrained chosen seed 0 does not reproduce Round 2's weights;
- the evaluator regression fails;
- a correctness issue appears that needs a new decision.
