# Bimanual: the two refused holes, and why they fail (2026-12-10)

**Decision (2026-12-10):** the refused holes are not trained. This note documents their feasibility
from the derived specs and scripted controllers. Nothing here is learned. So nothing here says how
hard either hole would be **to learn**: that would need training evidence, and there is none.

**Records:**
- `artifacts/socket/stage2_plan.json`: the derived specs;
- `refused_contracts.{py,json}`: the obvious controllers;
- `refused_release_first.{py,json}`: the strongest controller we found.

Revised the same day, at your request:
- the causes are now separated into three kinds;
- statements that could read as claims about learning difficulty have been removed.

## The short answer

| | Physically impossible? | Can its contract be met at the executive's stop? |
|---|---|---|
| Either hole, with the right arm alone | **Yes.** The clip grips the peg with about 10 N of friction; the socket weighs 3.9 N, and the table can only push up. Any quasi-static pull lifts the socket: 10/10 in Stage 0, and 20/20 here | no |
| {¬in_socket(peg)}, both arms | no | **Yes, 10/10**, by one sequence (below). The obvious sequence fails: 0/10 |
| {in_region(peg,src)}, both arms | no. The same controller restores the **complete goal in 10/10** by the end of its motion | **No, 0/10.** Only gripper_open(right) fails, at the moment the target first holds |

Neither refused hole is physically impossible.

## Three different causes

### 1. A physical constraint: the clip, against the socket's weight

- The clip's friction is more than the socket weighs, so pulling the peg lifts the socket unless
  something holds the socket down. The only other actuator is the left arm.
- So **any** controller that extracts the peg without moving the socket must use the left arm. This
  follows from the force balance, whatever the planner or the fences say.
- It is the one cause that would remain under any execution model.
- The fence that expresses it is in_region(socket,home). It is a goal literal, so complete
  restoration needs it too.

### 2. Preservation fences: what the plan relies on across the hole

**How fences arise.** A fence is a literal true before the hole that a later step, or the goal,
needs, with no step in between re-establishing it (`hole_planner.derive_fences`). Two consequences:
- The refused plans contain no left-arm step at all: HOLE → pick → place → retreat(right), and the
  HOLE alone.
- So the goal's left-arm literals become fences of the hole. The cheapest plan is the hole alone,
  so every goal literal true at its start becomes a fence, the right arm's included.

| Fence | Of which hole | Does complete restoration need it? | Why it is a fence of this hole |
|---|---|---|---|
| in_region(socket,home) | both, and the chosen hole | **yes**: a goal literal, and the physical constraint of §1 | a goal literal no later step restores |
| gripper_open(left), ¬secured(socket,left), ¬tcp_near(socket,left) | both | **only at the end.** The forward task started with the left hand open and away | no left-arm step follows the hole |
| gripper_open(right), ¬tcp_near(peg,right) | {in_region(peg,src)} only | **only at the end** | the hole is the whole plan |

**What restoration needs, and what the fences add:**
- Restoration needs the arm literals at the end. The fences make them conditions on the state the
  hole hands over.
- The reward also charges a broken fence at every step: R = V̂_target + Σ min(0, V̂_fence).
- So under these specs, any use of the left arm inside the hole is penalised while it lasts. By
  §1, a satisfying controller needs exactly that use.

This is a property of the derived reward. **What it does to learning is untested.**

### 3. Target-triggered termination: where the contract is judged

The executive stops a learned skill the moment its target first robustly holds, and judges the
contract there. So every fence must already hold at that instant, not merely by the end of the
inverse.

- **{¬in_socket(peg)}:** the left hand must have let go and retreated before the peg is out. This is
  possible: between the pads releasing the tip (about 34 mm above the socket's base) and in_socket
  ceasing to be robustly true (42.2 mm) there is an 8 mm window. The release-first controller uses
  it (below).
- **{in_region(peg,src)}:** the right hand must already be fully open (at least 72.8 mm) when the peg
  first robustly stands in its rack. A released peg reaches the rack within about one control step,
  while the fingers take longer to open. So the contract fails only on gripper_open(right), even
  though the same controller then restores the complete goal.

**What decides each failure, then:**
- The right arm alone fails on **cause 1**.
- The obvious bimanual sequence for {¬in_socket(peg)} fails on **causes 2 and 3 together**: the left
  hand still grips when the target holds.
- {in_region(peg,src)} with release-first fails on **causes 2 and 3 together**: a right-arm fence,
  judged when the target first holds.
- None of the bimanual failures is caused by physics.

## What the controllers show

**Obvious controllers** (`refused_contracts.json`, scenes 400–409, judged after every motion):
- **Right arm alone:**
  - the target was reached 0/10 for each hole;
  - the socket comes up with the peg (cause 1).
- **Secure, extract, release at the end:**
  - the target was reached 10/10 for each hole;
  - the contract was met 0/10, because the left hand still grips the socket when the target first
    holds (causes 2 and 3).

**Release first** (`refused_release_first.json`, same scenes, judged after every control step).
The sequence is:
1. secure the socket;
2. pull the peg up only until its tip clears the pads but is still robustly in the socket;
3. let go and retreat the left hand;
4. finish the pull.

The release point was aimed at 36 mm; the tip was 37–41 mm above the base when the left hand let go.

| Hole | Target reached | Contract at the stop | At the end of the motion |
|---|---|---|---|
| {¬in_socket(peg)} | 10/10 | **10/10** | the contract still holds, 10/10 |
| {in_region(peg,src)} | 10/10 | **0/10**, gripper_open(right) only; all other fences held | the contract holds, and **the complete goal is met, 10/10** |

- **The socket stays home throughout.** Its largest displacement was 6–10 mm, as it rises on the
  compliant securing arm. The fence is robust up to 13 mm.
- **For {in_region(peg,src)}:** the peg is dropped the last 25 mm into its rack. gripper_open(right)
  scores 0.002 when the peg lands. We found no variant that keeps the peg upright in a rack with
  2 mm of clearance.
- **Not a held-out test.** The release point was set on scenes 400 and 401. This asks whether a
  controller exists, not how well one performs.
- **A first attempt had a bug:** an open-loop lift left the tip deep in the clip. It wrote no result;
  its log is kept (`logs/refused_release_first.attempt1_open_loop_lift.log`).

## What may be claimed, and what may not

**Do not claim:**
- that the refused holes are impossible, or their contracts unsatisfiable. The first draft's "close
  to unsatisfiable" was wrong for {¬in_socket(peg)};
- that they are harder to learn. No refused hole was trained.

**May claim (descriptive):**
- **The chosen hole:**
  - Its derived contract is met by a one-arm controller: it held at step 16 of 40.
  - Its two fences hold physically throughout.
- **The refused holes:**
  - The physics of §1 means a satisfying controller must also use the left arm.
  - The plan structure (§2) and target-triggered termination (§3) then require that use to be undone
    before the target holds: possible within an 8 mm window for {¬in_socket(peg)}, and not achieved
    for {in_region(peg,src)}.
- **The chosen skill's left-arm-only action space is our design decision.** The planner derives the
  target, the start, the fences and the handoff, not which actuators the skill may use (see
  BIMANUAL_DRAFT §3.6).
- **The cost order:** unlike Stow, the preference overrides it here. The chosen set costs (1,0,6),
  against (1,0,1) and (1,0,4) for the refused ones. Without the preference the planner would return
  {in_region(peg,src)}, the cheapest.

**Suggested wording:** "Neither refused hole is physically impossible. Pulling the peg out
requires holding the socket, so any satisfying controller must use both arms. The fences derived from
the refused plans, judged when the skill's target first holds, then require the hold to be released
first. That is possible within an 8 mm window for one hole, and was not achieved for the other, whose
controller nevertheless restored the complete goal."
