# Feasibility studies, 2026-12-09

Two limited studies, authorized 2026-12-09. The Method, the planner, the extractor, the Stow
environment and every earlier record are unchanged; all new code lives in this folder and imports
the frozen modules. Nothing was trained, committed or merged. Seeds 9000-9299 are new (unused by
every earlier record, per the Round 2 seed audit).

## 1. StowCube

### 1.1 The refused alternative, symbolically (`stow/symbolic.py`, `stow/symbolic.json`)

Inputs: the Round 2 Stage 4 inputs (signed goal, measured start, domain). The planner's plan and
hole spec reproduce Round 2's exactly.

| Minimal hole set | Planning cost (holes, displaced, length) | Preference |
|---|---|---|
| {clear_of_walls(A)} | (1, 0, 7) | admissible (chosen) |
| {in_region(A, src_a)} | (1, 0, 7) | refused: clear_of_walls(A) is strictly upstream and feasible |

- **The two sets tie on cost.** Without the preference, the planner's tie order (sorted literal
  names) would also return clear_of_walls(A). In Stow the preference decides formally but does not
  overturn the cost order.
- **The refused set has two equally cheap plans.**
  1. B is parked on src_a, then A is dragged onto it. That is physically impossible. The domain has
     no one-cube-per-slot constraint, which is a modelling gap that does not affect the chosen plan.
  2. Exactly the chosen plan's steps, with only the hole's target changed:
     `pick(B) → place(B,src_b) → approach(A) → HOLE[in_region(A,src_a)] → pick(A) → place(A,src_a) → retreat_to_safe`.
     Here pick and place of A only reopen the gripper (the library has no open action).
- **Isolation.** Plan 2's spec comes from the planner's own `hole_spec`. Checked, not assumed:
  - identical: fences, prefix, suffix, start, registry and reward function (`hole_reward`);
  - different: target, hole name, plan name and cost;
  - one handoff condition is added: ¬in_region(A, src_a), true at every handoff.
- The refused spec is saved as `stow/refused_hole_spec.json`.

### 1.2 The refused alternative, physically (`stow/physical.py --part refused`, `stow/physical_refused.json`)

**Setup.**
- Scripted reference controllers act only through the learned skill's interface: the same 4-D
  observation and the same 2-D stroke-and-press action.
- The unchanged Stage 4 executive runs them: it stops at robust truth, after 40 steps per attempt,
  with at most 3 attempts.
- The whole plan runs, and the complete signed goal is judged robustly.
- 20 new scenes (9200-9219) per cell.

| Controller | Hole target reached, chosen / refused | Steps, median, chosen / refused | Complete goal, chosen / refused |
|---|---|---|---|
| Stage 0 drag command | 19 / 19 | 6 / 20 | 19 / 12 |
| full stroke | 18 / 18 | 4 / 12 | 18 / 10 |
| full stroke, hard press | 19 / 19 | 5 / 14 | 19 / 11 |
| full stroke, then slow | 19 / 18 | 16 / 26 | 19 / 13 |

- **The refused hole is learnable in principle through the existing interface.** Every success came
  in the first 40-step attempt (at most 27 steps), and the target rates equal the chosen hole's. It
  needs about 3 times the steps, and it must be stopped inside a 26 mm window (±13 mm of src_a; corrected 2026-12-10 from "12 mm", which used the logistic curve instead of the registry's tanh score).
- Fences broke during the hole in only one scene, 9216 (B's fence): under full stroke for both
  holes, and under full-then-slow for the refused hole only.
- **It composes worse with the library.** Every complete-goal failure of the refused plan has
  in_region(B, src_b) unmet, broken after the hole, not by it. Traced (`stow/diagnose.py`): the
  library pick(A), started from the hand's pose after the long drag (A at x ≈ 1 cm, the closed hand
  pressing on it), knocks A about 9 cm toward the robot and into B.
- Scene 9202 fails at approach(A) in both plans. That is the prefix, not the hole.

### 1.3 Reuse without retraining (`stow/physical.py --part reuse`, `stow/physical_reuse.json`)

**The new forward task, "stow A only".** B is never touched.
- Its operator was extracted by the frozen extractor from 10 demonstrations (9000-9009).
- G = Pre(stow A only) equals the Round 2 goal literal for literal.
- Its extracted effects are only ¬in_region(A, src_a), because the A-only push jams at the pocket's
  arm tips in about 1 scene in 5. In the original task, B's push seats A. The jam is not fixed by
  pushing deeper, longer, or twice. The min_max rule keeps only effects every demonstration shows.

**Planning.** Every episode was planned from its measured state, with the Round 2 learned operator
in the library and no holes allowed (k = 0). 18 of 20 scenes got
`approach(A) → LEARNED[clear_of_walls(A)] → pick(A) → place(A,src_a) → retreat_to_safe`
(5 steps; Round 2's plan has 7).

**Execution.** The Round 2 policy ran unchanged.
- Complete goal met in 16 of 20.
- 16 of 16 where the handoff was valid; median 4 policy steps; no fence breaks.
- The 4 failures are scenes where the forward push left A half-seated (pocket score 0.50-0.58). The
  executive refused each at a robust precondition check: the learned step's own, or pick(A)'s.
  These are safe refusals, not policy failures.

**What Stow cannot show.**
- *Structurally different plans.* Within G = Pre(forward), Stow's other tasks give the same plan or
  a sub-plan of it (`stow/symbolic.json`, part B). A hand-written partial goal ("retrieve A, keep B
  stowed") gets an 8-step plan that pushes B through the spot where A sits after the drag. The model
  has no occupancy, and push has no executor.
- *Changed positions.* The learned operator's extracted preconditions include in_region(B, src_b),
  only because B was always there during its executions. Any reuse must put B there first. The
  pocket is fixed geometry, so positions cannot change without an environment change.

## 2. Bimanual peg extraction

### 2.1 Symbolic (`bimanual/symbolic.py`, `bimanual/symbolic.json`)

**The model.** A minimal domain written with the frozen `Action` and `Domain`, planned by the frozen
exact planner.
- Right arm: pick, extract, place, insert, retreat.
- Left arm: approach the socket, release it, retreat. Nothing secures the socket.
- `extract` needs `secured(socket,left)`.
- G is the strict-rule goal of the designed insertion demonstrations, so it includes the idle left
  arm's literals.

**The plan.**
`approach(socket,left) → HOLE[secured(socket,left)] → extract(peg,right) → place(peg,src,right) → retreat(right) → release(socket,left)`,
cost (1, 0, 6).
- Fences: in_region(socket,home), in_socket(peg).
- Handoff: the left hand is next to the socket with its gripper open.

| Minimal hole set | Planning cost | Preference |
|---|---|---|
| {in_region(peg,src)}: one skill does the whole inverse | (1, 0, 1) | refused |
| {¬in_socket(peg)}: a skill pulls the peg out | (1, 0, 4) | refused |
| {secured(socket,left)} | (1, 0, 6) | admissible (chosen) |

- **The preference decides against the cost order.** Without it, the cheapest plan would hand the
  whole inverse to one learned skill. Unlike Stow, this is a decisive case for claim B. The two
  refused alternatives are also natural baselines: a bimanual extraction skill, and a direct policy
  for the whole inverse.
- **Correction to my 18 November note.** Without a left-arm release in the library, the planner does
  not return NoPlan. It falls back to HOLE[¬in_socket(peg)], because the preference never blocks a
  plan. The intended plan still needs the release primitive.
- **The hole exists only because of the physics.** With a glued socket (extract needs nothing), the
  library alone suffices.

### 2.2 Physics spike (`bimanual/spike_env.py`, `bimanual/spike.py`)

**The scene.**
- Two Pandas face each other across the table, as in ManiSkill's two-robot tasks.
- The socket is a free spring clip: two pads on prismatic joints, each pressing the peg with
  k × 2 mm.
- The peg has a rounded tip and starts in a fixed rack.
- The left hand grips the socket's two side walls from 45° above. A top-down grip next to the peg
  collided with the right hand.
- All motions are scripted. Nothing is learned.

**Design changes made during the spike, each forced by a measured failure.** Earlier outputs are
kept as `spike_smoke*.json`; the traces are `debug*.py` and `probe.py`.
1. Numerics: 500 Hz, 50 solver iterations (see the last results table for why).
2. A rounded peg tip, because a flat end sat on the pads.
3. The 45° side grip.
4. Insertion grasps the peg lower and pushes harder (tens of newtons), stopping on measured depth.

**Numerics.** At ManiSkill's default (100 Hz, 15 iterations) the pads press with about 1 N of the
10 N their springs set (`probe.py`).

**Nominal** (`spike_nominal.json`): μ 0.5, socket 0.4 kg, k 5000 N/m. 5 socket positions spanning
16 cm × 10 cm, 4 seeds each, ±1 cm jitter.

| Trial | Result |
|---|---|
| Insertion: does the socket stay? | 20/20 never rose; slide ≤ 3.9 mm. Peg seated 16/20 (3 of the 4 misses at the farthest position) |
| Unsecured extraction: is the socket disturbed? | 19/20. It lifted 142–146 mm at the 4 reachable positions; the miss is at the farthest |
| Secured extraction, functional* | 17/20. 16/16 at the 4 reachable positions; max rise ≤ 3.4 mm, ≤ 3.8 mm from home after release |
| Secured extraction, strict (< 3 mm) | 0/20. Every rise is 3.1–3.4 mm, the simulated arm's compliance under about 6 N of net pull |

\*Functional: the peg is out, the socket rose less than the 10 mm "disturbed" line, and it ended
within 5 mm of home. This criterion was added after the smoke runs and is reported beside the
strict one, not instead of it.

The farthest position (socket about 0.80 m from the right robot's base) is beyond the right arm's
reliable reach. There it fails to extract or insert, whatever the left hand does.

**Force balance** (`spike_grid.json`): μ ∈ {0.3, 0.5, 0.8} × socket mass ∈ {0.2, 0.5, 1.0} kg ×
k ∈ {2500, 5000, 10000} N/m, 2 seeds each.
- **Unsecured lift agrees with "2μk·preload > mg" in 23/27 configurations.**
  - The 4 disagreements have retention/weight 1.02–1.22, and all are predicted lift, observed none.
  - Every configuration at ≥ 1.5 lifts; every one at ≤ 0.82 does not.
  - So the effective retention is about 75–80% of nominal, monotone and smooth.
- **Securing holds** in 30/36 runs where unsecured extraction lifts, and in 18/18 elsewhere.
  - The 6 failures are the three configurations with μ 0.8 and k 10000 (32 N retention): the socket
    rises 14–25 mm on the arm's compliance.
  - The hold's rise grows with retention: ≤ 3 mm up to about 6 N, 6–8 mm at 20 N, failure at 32 N.

**Convergence** (`spike_numerics.json`, 3 positions × 2 seeds):

| Setting | Insert | Unsecured lifts | Secured, functional | Secured max rise |
|---|---|---|---|---|
| 500 Hz / 50 it (nominal) | (above) | (above) | (above) | 3.4 mm |
| 1000 Hz / 100 it | 5/6 | 6/6 | 6/6 | 4.1 mm |
| 100 Hz / 15 it (ManiSkill default) | 5/6 | **0/6** | 6/6 | 1.0 mm |

The result is converged at 500 Hz. At the default numerics the asymmetry disappears: the peg slides
out and the socket never lifts. Any use of this task must state its numerics, and must show the
unsecured lift.

## 3. Recommendations

1. **Stow, claim B (chosen against refused hole): proceed. It is cheap and isolated.**
   - Work: train the refused spec with the Round 2 protocol (4 seeds), add 3 seeds of the chosen hole
     (4 against 4), and run Stage 4 on the same 50 test scenes.
   - Code: only an option for Stage 4 to run a given spec's plan.
   - Expect slower learning (3 times the steps, a precise stop) and a lower complete-goal rate. The
     composition loss exists even with perfect hole execution (10–13/20 against 18–19/20 scripted),
     so it is a property of the choice, not of RL.
   - State that in Stow the two sets tie on cost. Stow shows the chosen hole is the better one; it
     does not show that the planner would choose badly without the preference. The bimanual task
     shows that.
2. **Stow, reuse (P3): include only as a small result.** "Stow A only" reuses the learned operator
   unchanged (16/16 valid scenes). Stow cannot give structurally different plans or new positions,
   so the P3 claim must come from the bimanual experiment.
3. **Bimanual: proceed to building the learning-ready environment.** Its premises now hold:
   - the preference is decisive, with learnable refused alternatives;
   - the asymmetry is physical (force balance), converged, and holds over a 3 × 3 × 3 parameter grid;
   - securing is position-independent across 16 cm × 10 cm.

   Conditions:
   - **Positions:** a position set inside both arms' reliable reach. Better still, match the real
     FR3 layout before building.
   - **Numerics:** 500 Hz / 50 iterations, about 5 times the cost of the default.
   - **Clip:** retention within about 5–15 N: at least 1.5 times the socket's weight, well below
     the 32 N where holding failed.
   - **Fence:** in_region(socket,home) tolerance of 2 cm, as Stow's slots, so the 3–4 mm compliance
     is not read as breaking it.
   - **Release:** a scripted left-arm release in the library.

## Records

- **`stow/`:**
  - `symbolic.py` / `.json`;
  - `physical.py`, with outputs `physical_refused.json`, `physical_reuse.json` and
    `physical_refused_smoke.json` (2 scenes, before the full run);
  - `refused_hole_spec.json`, `stow_a_only_operator.json`;
  - `diagnose.py` (prints only).
- **`bimanual/`:**
  - `symbolic.py` / `.json`;
  - `spike_env.py`, `spike.py`, with outputs `spike_nominal.json`, `spike_grid.json`,
    `spike_numerics.json`, and `spike_smoke*.json` (the smoke runs before each fix, kept);
  - `probe.py`, `debug*.py` (print only).
- **`logs/`:** console output of every run.
- **A recording quirk:** the per-trial `ok`, `ok_functional` and `observed_lift` flags in the spike
  JSON files are the strings "True" and "False", from numpy booleans. The summaries were computed
  before saving and are correct.
