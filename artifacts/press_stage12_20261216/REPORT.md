# SocketPress Stages 1 and 2: report

Run on 2026-12-16 under `PROTOCOL.md`, which was written while Stage 0c was still running. Stage 0c
had passed every gate (commit 6c95d18).

The Method is unchanged: the min_max extractor, the exact planner with the upstream preference, and
`hole_spec`. The predicates and the domain model are Stage 0c's frozen files. No training
environment was built and nothing was trained.

## 1. Bottom line

**Both stages pass every gate.**
- **Stage 1:** the operator extracted from 20 demonstrations is exactly the designed one.
- **Stage 2:** from that operator, the frozen planner produces the intended plan, target, fences and
  handoff. The goal is no longer hand-written, and the derived hole spec is identical, field by
  field, to the one from Stage 0b's hand-written goal.

## 2. Stage 1: the forward operator, extracted (`stage1_operator.json`)

**Demonstrations:** 20 fresh scenes, 6700–6719. Each spans the whole forward skill: from the reset
(the peg in the right hand above the socket) to the end of the forward skill (peg inserted, hand
open and risen).

**Rule:** min_max (true at ≥ 0.8, false at ≤ 0.2).

| Predicate | Start scores (min–max) | End scores (min–max) | Precondition | Effect |
|---|---|---|---|---|
| `above(peg,socket)` | 0.987–0.997 | 0.000–0.000 | `above(peg,socket)` | ¬`above(peg,socket)` |
| `grasped(peg,right)` | 0.999–0.999 | 0.000–0.000 | `grasped(peg,right)` | ¬`grasped(peg,right)` |
| `in_region(socket,home)` | 0.982–0.982 | 0.981–0.982 | `in_region(socket,home)` | — |
| `in_socket(peg)` | 0.000–0.000 | 0.963–0.975 | ¬`in_socket(peg)` | `in_socket(peg)` |
| `pressing(socket,left)` | 0.000–0.000 | 0.000–0.000 | ¬`pressing(socket,left)` | — |
| `tcp_near(socket,left)` | 0.000–0.000 | 0.000–0.000 | ¬`tcp_near(socket,left)` | — |

**The extracted operator `insert`:**
- **Pre:** `above(peg,socket)`, `grasped(peg,right)`, `in_region(socket,home)`, ¬`in_socket(peg)`,
  ¬`pressing(socket,left)`, ¬`tcp_near(socket,left)`.
- **Eff:** `in_socket(peg)`, ¬`above(peg,socket)`, ¬`grasped(peg,right)`.
- **Restoration goal G = Pre:** the same six literals.

| Gate | Result |
|---|---|
| The effects are exactly the designed effects | yes |
| Every effect's complement is a precondition | yes |
| The goal is Pre | yes |

**Reported, not gated:**
- **The preconditions equal the designed ones** (assessment §3.2): yes. Nothing is missing and
  nothing extra.
- **No predicate is uncertain at any start.** Every score was robust in all 20 demonstrations.
- **`no_robot_relative_effects` is false,** as the protocol predicted. ¬`grasped(peg,right)` is a
  designed effect: the forward skill releases the peg. It is not the cut-demonstration defect this
  check was written for.

## 3. Stage 2: planning from the extracted goal (`stage2_plan.json`, `hole_spec.json`)

**The extracted goal is the hand-written goal of Stage 0/0b:** `goal_equals_the_hand_written_goal`
is true.

**Plan.** On 10 fresh scenes (6800–6809), the measured Boolean state after the forward skill is
{`in_socket(peg)`, `in_region(socket,home)`}, and the plan is the same on every scene:

    grasp(peg,right) → approach(socket,left) → HOLE[pressing(socket,left)] → extract(peg,right) → withdraw(left)

Its cost is (1, 0, 1, 1, 5), there are no ties, and it replays to the goal in 10/10.

**The derived learning problem (`hole_spec.json`):**

| | Literals |
|---|---|
| Target | +`pressing(socket,left)` |
| Hole's start | `tcp_near(socket,left)` |
| Fences, kept true | `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)`, `tcp_near(socket,left)` |
| Fences, kept false | none |
| Handoff | those four held, `pressing(socket,left)` absent |

| Gate | Result |
|---|---|
| Same plan on every scene, and it replays | yes |
| The plan is the intended plan | yes |
| Target, fences and handoff are the intended ones | yes |
| The spec equals the spec from the hand-written goal | yes, field by field |
| The library alone has no plan | yes |

**Comparisons, from the same state:**

| | Plan |
|---|---|
| Library + Stage 0's scripted press, no hole | `grasp → approach → press → extract → withdraw` |
| Positive-only goal G+ | `grasp → approach → HOLE[pressing] → extract`. No `withdraw`: the left hand is left pressing. |
| Without the upstream preference: the cheapest minimal set {`above(peg,socket)`} | `grasp(peg,right) → HOLE[above(peg,socket)]`, cost (1, 0, 2). **Refused:** `pressing` is upstream of `above`. |
| The admissible set {`pressing(socket,left)`} | the plan above, cost (1, 0, 5) |

There are only these two minimal hole sets within the budget of 2.

## 4. A finding on the refused alternative

`hole_spec` for the refused {`above`} hole gives:
- **target** `above(peg,socket)`;
- **fences kept true:** `grasped(peg,right)`, `in_region(socket,home)`;
- **fences kept false:** ¬`pressing(socket,left)`, ¬`tcp_near(socket,left)`;
- **handoff:** `grasped`, `in_socket` and `home` held; `above`, `pressing` and `tcp_near` absent.

The negative fences follow from the goal. After `grasp`, the left hand is away and not pressing, and
the goal needs it to end that way. No later step re-establishes that, so the hole must preserve it.

So, as the Method would pose that learning problem, **its reward penalizes the left hand at every
step where it is near the socket or pressing it.**
- **It is not strictly right-arm-only.** A two-arm skill could still press, paying the fence
  penalty for as long as it does. Which arm the hole's skill controls is a choice of interface that
  the planner does not make.
- **But it is not a neutral "learn to extract with any arms" problem either.** This sharpens the
  audit's §2.4, which did not show this spec.

The comparison to state remains a two-way one:
- right-arm-only extraction, which fails physically (S0 here, E3 in Stage 0b);
- a two-arm direct skill, which is untested, and whose derived reward discourages the left arm.

## 5. Files

- `PROTOCOL.md`, `stage1_operator.json`, `stage2_plan.json`, `hole_spec.json`.
- **Code:** `scripts/press_stage1_extract.py` and `scripts/press_stage2_plan.py`. No module
  changed: the goal is read from the operator inside the Stage 2 script, as SocketPeg's
  `goal_from_operator` does.
- **To rerun:** the commands are at the top of each script. Nothing is overwritten.
