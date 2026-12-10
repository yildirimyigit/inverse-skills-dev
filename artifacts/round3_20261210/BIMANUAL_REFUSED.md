# Bimanual: the two refused holes, and why they fail (2026-12-10)

**Decision (2026-12-10):** the refused holes are not trained. This note documents their feasibility
from the derived specs and scripted controllers. Nothing here is learned.

**Records:**
- `artifacts/socket/stage2_plan.json`: the derived specs;
- `refused_contracts.{py,json}`: the obvious controllers;
- `refused_release_first.{py,json}`: the strongest controller we found.

## The short answer

| | Physically impossible? | Satisfiable under the framework's contract? |
|---|---|---|
| Right arm alone, either hole | **Yes.** The clip grips the peg with about 10 N of friction; the socket weighs 3.9 N, and the table can only push up. Any pull lifts the socket: 10/10 in Stage 0, and 20/20 here | no |
| {¬in_socket(peg)}, both arms | no | **Yes, 10/10**, but only by one narrow sequence. The obvious sequence fails: 0/10 |
| {in_region(peg,src)}, both arms | no. The same controller restores the **complete goal in 10/10** by the end of its motion | **No, 0/10.** Only one literal fails, gripper_open(right), at the moment the executive stops the skill |

So neither refused hole is physically impossible. What makes them fail comes from how the framework
derives and enforces fences, not from restoration itself.

## Three framework rules that matter here

1. **Fences are causal links.** A fence is a literal true before the hole that a later step, or the
   goal, needs, with no later step re-establishing it (`hole_planner.derive_fences`).
2. **The executive stops a learned skill the moment its target first robustly holds.** The contract
   is judged there: the target and every fence, robustly.
3. **The reward charges a broken fence at every step:** R = V̂_target + Σ min(0, V̂_fence).

## The fences, one by one

The refused plans (`stage2_plan.json`) are:
- {¬in_socket(peg)}: HOLE → pick → place → retreat(right);
- {in_region(peg,src)}: the HOLE alone.

Neither plan uses the left arm.

| Fence | Of which hole | Does complete restoration need it? | Why it is a fence of this hole | What it rules out |
|---|---|---|---|---|
| in_region(socket,home) | both, and the chosen hole | **yes**, at the end, as a goal literal; and it is the literal an unsecured extraction breaks | a goal literal no later step restores | extraction by the right arm alone. **This is the physical constraint** |
| gripper_open(left), ¬secured(socket,left), ¬tcp_near(socket,left) | both | **only at the end.** They are goal literals because the forward task started with the left hand open and away | the refused plans have no left-arm step after the hole, so the hole must already hand over the left arm as the goal wants it | holding the socket at the moment the target first holds |
| gripper_open(right), ¬tcp_near(peg,right) | {in_region(peg,src)} only | **only at the end** (goal literals) | the hole is the whole plan: every goal literal true at its start becomes a fence | still holding the peg, or still opening the hand, when the peg reaches its rack |

**The arm fences come from the execution model, not from restoration:** restoration needs those
literals at the end. They bind inside the hole for two reasons:
- these plans leave no later step to restore the arms;
- the contract is judged at the first moment the target holds.

**The socket fence is different:** it is the one real physical constraint, and it is what makes the
right arm alone fail.

## What the controllers show

**Obvious controllers** (`refused_contracts.json`, scenes 400–409, judged after every motion):
- **Right arm alone:** the target was reached 0/10 for each hole; the socket comes up with the peg.
- **Secure, extract, release at the end:**
  - the target was reached 10/10 for each hole;
  - the contract was met 0/10, because the left hand still grips the socket when the target first
    holds.

**Release first** (`refused_release_first.json`, same scenes, judged after every control step).
The sequence is:
1. secure the socket;
2. pull the peg up only until its tip clears the clip's pads but is still robustly in the socket;
3. let go and retreat the left hand;
4. finish the pull.

The release point was aimed at 36 mm; the tip was 37–41 mm above the socket's base when the left hand
let go. The usable window lies between where the pads stop touching the tip (about 34 mm) and where
in_socket stops being robustly true (42.2 mm): about 8 mm.

| Hole | Target reached | Contract at the stop | At the end of the motion |
|---|---|---|---|
| {¬in_socket(peg)} | 10/10 | **10/10** | the contract still holds, 10/10 |
| {in_region(peg,src)} | 10/10 | **0/10**, gripper_open(right) only; all other fences held | the contract holds, and **the complete goal is met, 10/10** |

- **The socket stays home throughout.** Its largest displacement was 6–10 mm, as it rises on the
  compliant securing arm. The fence is robust up to 13 mm.
- **For {in_region(peg,src)}:** the hand opens to drop the peg the last 25 mm into its rack. The peg
  lands within about a control step, while the fingers are still opening; gripper_open(right) scores
  0.002 at the stop. We found no way around this that keeps the peg upright in a rack with 2 mm of
  clearance.
- **Not a held-out test.** The release point was set on scenes 400 and 401: aiming at 39 mm, the peg
  slipped to 41–42 mm, within 1 mm of the limit. This asks whether a controller exists, not how
  well one performs.
- **A first attempt had a bug:** an open-loop lift left the tip deep in the clip. It wrote no result;
  its log is kept (`logs/refused_release_first.attempt1_open_loop_lift.log`).

## What this means for the claims

- **Do not claim** that the refused holes are impossible, or that their contracts are unsatisfiable.
  An earlier draft (BIMANUAL_DRAFT §4, before this check) said "close to unsatisfiable"; that was
  wrong for {¬in_socket(peg)}.
- **What can be claimed.** The planner's preference turns the missing capability into a one-arm
  problem: secure the socket. Its fences (socket at home, peg in the socket) hold physically
  throughout, and its reference controller meets the contract at step 16 of 40. The refused
  alternatives instead ask for:
  - **{¬in_socket(peg)}:** a two-arm skill (8-D action) that secures the socket and then undoes its own
    securing inside an 8 mm window, before its target becomes true. While it holds the socket, three
    fences are broken, so the reward is about −4 per step, against −1 for doing nothing at all. The
    only successful behaviour passes through the most penalised states.
  - **{in_region(peg,src)}:** the whole inverse in one skill. Its contract cannot be met at the point
    where the executive stops a skill, even by a controller that restores the complete goal.
- **Suggested wording:** "The refused holes are not physically impossible. Their derived contracts
  are either satisfiable only by a tightly coordinated two-arm sequence that the reward penalises, or
  not satisfiable at the point where execution stops the skill."
- **The cost tie does not arise here.** The preference overrides the cost order: the chosen hole set
  costs (1,0,6), against (1,0,1) and (1,0,4) for the refused ones. So unlike Stow, the planner without
  the preference would return a different hole: {in_region(peg,src)}, the cheapest.
