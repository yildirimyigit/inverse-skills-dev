# SocketPress Stages 1 and 2: protocol

Written on 2026-12-16, while the Stage 0c evaluation was running and before any of its results.
Stages 1 and 2 run only if Stage 0c passes every gate (user's instruction, 2026-12-16).

Both stages use the Method as frozen:
- the min_max extractor (`OperatorExtractor`, default config);
- the exact hole planner with the upstream preference (`hole_planner.plan`, default mode);
- `hole_planner.hole_spec`.

No Method file changes. The domain model (`press_domain.py`) and the predicates are Stage 0c's
frozen files.

**The change from Stage 0/0b/0c:** the restoration goal is no longer written by hand. It is the
extracted operator's restoration goal, G = Pre, read from the operator's `inverse_target_terms`, as
SocketPeg's `goal_from_operator` does.

No training environment is built and nothing is trained.

## Stage 1: extract the forward operator from demonstrations

**Demonstrations:** 20 fresh scenes, 6700–6719. Each demonstration spans the whole forward skill:
- the first scene is the reset, with the peg already in the right hand above the socket and the
  left arm at rest;
- the last scene is the world the forward skill leaves: the peg inserted, the right hand open and
  risen.

The forward skill is `press_primitives.forward`, unchanged.

**Extraction:** the min_max rule with robust thresholds (true at ≥ 0.8, false at ≤ 0.2).
- A literal is a precondition when every demonstration shows it at the start.
- It is an effect when every demonstration shows the change.
- The restoration goal is G = Pre.

**The designed effects** (from the assessment, §3.2) are used only for comparison:
+`in_socket(peg)`, ¬`above(peg,socket)`, ¬`grasped(peg,right)`.

**Gates:**
1. The extracted effects are exactly the designed effects.
2. Every effect's complement is a precondition (the strict rule).
3. The restoration goal is Pre.

**Reported, not gated:**
- **The extracted preconditions, in full,** against the designed ones (assessment §3.2:
  `grasped(peg,right)`, `above(peg,socket)`, `in_region(socket,home)`, ¬`in_socket(peg)`,
  ¬`pressing(socket,left)`, ¬`tcp_near(socket,left)`). The Method never takes preconditions from
  an expected set (`stage1_checks.py`). Whether they give the intended plan is Stage 2's gate.
- **Every predicate's score range** at the start and the end, and any predicate with no
  precondition (uncertain at some start).
- **`stage1_checks`' check `no_robot_relative_effects`.**
  - It is expected to be **false** here, and that is by design, not a defect.
  - The forward skill releases the peg, so ¬`grasped(peg,right)` is one of its designed effects,
    and `grasped` is robot-relative.
  - In Stow and Drawer, a robot-relative effect meant a demonstration cut mid-contact. Here the
    demonstrations span the whole skill.

## Stage 2: plan from the extracted goal

1. **The plan from the measured state.** On 10 fresh scenes, 6800–6809:
   - run the forward skill;
   - read the measured Boolean state;
   - plan against the extracted goal;
   - replay the plan with the transition model.
2. **The learning problem:** the hole spec derived from the first scene's state.
3. **For comparison,** all from the same state:
   - every subset-minimal hole set within the budget of 2, with its cost, whether the upstream
     preference admits it, its plan and its spec;
   - the plan without the preference, which is the cheapest minimal set;
   - the library alone, with no hole;
   - the library plus Stage 0's scripted press as an action;
   - the positive-only goal G+.

**Gates:**
1. Every scene gets the same plan, and it replays to the goal with no problem.
2. **The intended result, from the extracted goal:**
   - the plan is `grasp(peg,right) → approach(socket,left) → HOLE[pressing(socket,left)] → extract(peg,right) → withdraw(left)`;
   - the target is +`pressing(socket,left)`;
   - the fences are exactly `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)` and
     `tcp_near(socket,left)`, all positive, with no negative fence;
   - the handoff conditions are those four held, with `pressing` absent.

   These are the plan and spec of Stage 0b's hand-written goal (audit §2.4–2.5). The spec derived
   from the extracted goal is also compared field by field with the spec derived from the
   hand-written goal.
3. The library alone has no plan, because the press is missing.

**Reported:**
- whether the cheaper set {`above(peg,socket)`} exists and is refused by the upstream preference;
- the plan with the scripted press;
- the plan for G+.

**If a gate fails,** the stage is reported as failed with what differs. Nothing is changed to make
it pass.

## Outputs

All outputs are never overwritten.
- `stage1_operator.json`: the demonstrations' scenes, the operator, the signed summary, every
  predicate's score ranges, and the gates.
- `stage2_plan.json`: each scene's state, plan and replay; the comparisons; and the gates.
- `hole_spec.json`: the hole's learning problem, for Stage 3 later.
