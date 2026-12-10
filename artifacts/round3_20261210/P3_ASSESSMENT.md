# P3, skill reuse: assessment and recommendation (2026-12-10)

No implementation. Requested: reuse at unseen positions or configurations; a learned operator in a
genuinely different plan; reuse without retraining; an audit of the extracted operator's
applicability that separates policy generalization from symbolic reuse.

## Two kinds of reuse, kept apart

- **Symbolic reuse.** The planner puts the learned operator into a plan because its extracted
  preconditions hold there. This depends only on the operator's Pre/Eff and the vocabulary.
- **Policy generalization.** The policy achieves the operator's effect in states it was not trained
  in. This depends on the policy and its observation.

A scenario tests one cleanly only if it holds the other fixed:
- A **new plan with the same handoff** tests symbolic reuse.
- **New positions with the same plan** test policy generalization.

## What exists

| | Stow | Drawer |
|---|---|---|
| Learned skill's observation | target margin; hand offset from the cube | target margin; hand offset from the handle (world axes); opening; finger pinch forces |
| Library primitives | slots are fixed (pocket, mouth) | handle-relative: approach_handle uses the handle's grasp point; pull_open pulls along −x from the hand |
| Can positions change without changing a predicate? | **No.** clear_of_walls is an absolute x threshold. Moving the pocket changes a predicate and needs retraining | **Yes, by translation.** Cabinet placement is ±5 mm in training. A rotation breaks pull_open and the observation's world axes |
| Extracted learned operator | yes (Stage 4). Its Pre includes the incidental in_region(B,src_b) | not yet extracted. Stow's Stage 4 procedure applies unchanged |
| Different plans available | the same plan or a sub-plan only ("stow A only", 16/16 valid, done) | none: the library has only approach_handle and pull_open |

## Candidates

| | Scenario | Tests | New work | Strength |
|---|---|---|---|---|
| S1 | **Drawer at unseen positions.** The cabinet is translated well beyond the ±5 mm of training, inside the arm's reach. The 4 Round 2 targeted policies run unchanged through Stage 4 | policy generalization; no retraining; applicability audit | a cabinet-offset option (off by default); the learned operator extracted from executions at training positions; one evaluation script. About 1 day | strong and clean |
| S2 | **Drawer with an object.** A cube in the drawer. The forward task places it, then closes the drawer. The inverse plan is k = 0 with LEARNED[handle_grasped], then retrieve the cube | symbolic reuse in a genuinely different plan, with the same handoff | a cube, two predicates (cube at source, cube in drawer), pick and place for the drawer geometry, Stages 0–2 for the new task. About 2–4 days | strong for "different plan" |
| S3 | Stow at new pocket positions | (would test positions) | a pocket-relative clear_of_walls means a registry change and retraining | **reject**: not reuse without retraining |
| S4 | Stow, structurally different plan | (would test plans) | occupancy constraints and a new slot or object | **reject**: domain changes for weak evidence |

**The audit, for S1 and S2.**
- Every test scene falls in one cell of a 2 × 2 table: is the operator's extracted Pre robustly
  satisfied at the handoff, and does the policy achieve its effect?
  - *Pre holds, effect achieved:* reuse that works.
  - *Pre holds, effect not achieved:* the operator's applicability is overestimated, a
    policy-generalization failure the symbolic level cannot see.
  - *Pre fails:* a safe refusal.
- The audit also lists each Pre literal as causal or incidental (true in all executions but
  irrelevant, as Stow's in_region(B,src_b)), because incidental preconditions are what limit
  symbolic reuse.
- A translation test should show Pre holding everywhere, because the vocabulary is object-relative.
  The test then measures the policy alone. Optional: a small rotation sweep shows where the
  observation stops being invariant, a stated limit of the representation, not of the Method.

## Recommendation

1. **S1 now.** It is the simplest defensible scenario: no retraining, existing policies, a one-flag
   environment change. It is decisive for positions and for the audit.
2. **S2 only if "a genuinely different plan" is essential for the paper.** It is the only
   economical way to get one: Stow cannot without domain changes, and the bimanual task is no
   longer asked to. Otherwise report Stow's "stow A only" result as supplementary and state the
   limit.
3. Neither touches the Method: the learned operator is extracted and planned exactly as in Stow's
   Stage 4.
