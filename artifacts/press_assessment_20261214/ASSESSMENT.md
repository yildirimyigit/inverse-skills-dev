# Simplified bimanual experiment: stabilizing the socket by pressing

2026-12-14. **Assessment and minimal design only.** No repository code was changed and nothing was
trained. The Method is unchanged. The existing SocketPeg results and files are untouched. Real-robot
questions are still postponed.

The evidence here comes from two kinds of scratch check. Neither is a result.

- **A symbolic check.** The proposed domain was planned with the frozen planner, imported unchanged.
- **Two physics probes on the existing SocketPeg-v1 scene.** They used the real forward insertion,
  the real regrasp, and a scripted left-hand press.

The probe scripts and their outputs are in `scratch/`.

## 0. Short answers

| Question | Answer |
|---|---|
| Compatible with the frozen Method? | **Yes, with no Method change.** One rule changes in the new domain's action layer: an arm keeps its last commanded position set-point until a primitive moves that arm. Gripper commands already work this way. Without this rule the press is lost (§5). |
| Minimal design | 6 predicates, a 4-action scripted library, and a forward operator whose Pre has 6 signed literals. Goal = Pre (§3). |
| Does the planner select stabilization? | **Yes:** `grasp(peg,right) → approach(socket,left) → HOLE[pressing(socket,left)] → extract(peg,right) → withdraw(left)`. There are no ties. |
| Is the upstream preference decisive? | **Yes.** Without it the planner picks a cheaper direct hole, `above(peg,socket)` (cost (1,0,2) vs (1,0,5)). That hole means "learn to extract the peg with the right arm" (§4; **corrected 2026-12-16**: the planner does not fix which arms that hole's skill would use, see the note in §4). |
| How is pressure kept during extraction? | The press is a set-point held a few mm *below* the contact surface. The position controller turns that into a spring-like push, which lasts as long as the set-point does. This needs no concurrency: `extract` moves only the right arm, and the left arm's set-point stays where the learned skill left it (§5). |
| Is learning much simpler than securing? | **Yes.** The action is 3-D (no gripper), there are about 3 cm to travel, and the only contact is a one-sided push on a flat surface. The old skill needed an open-approach-close pinch on a thin wall from 6 cm, plus a curriculum (§6). |
| Is the physical premise sound? | **Yes, with a threshold.** Without a hand the socket lifts 146 mm (5/5 scenes). A light press beside the peg (≤ 11 N) *tips* the socket about 22° and fails (0/5). A firm press (24–37 N) holds it flat and the peg comes out (5/5). So "sufficient pressure" is a real, measurable threshold. Its calibration is the main open risk, together with a sideways drag of the socket by the current 45° left hand (7–11 mm, against a 13 mm home margin) (§7.1). |
| How much is reused? | All Method code, unchanged. Roughly two thirds of the SocketPeg-specific code is reused, as is or lightly edited. The new code would go in new modules, so the old experiment stays reproducible (§8). |

## 1. The scenario as intended

**Forward skill (scripted, demonstrated).** The right hand starts holding the peg above the
movable socket. It inserts the peg, opens, and rises clear. The left arm does not move.

**Inverse task.**
1. The right hand regrasps the peg (library).
2. The left hand presses the socket down along z, with its fingers closed. It does not grasp the
   socket.
3. The right hand lifts the peg out vertically (library) while the left hand keeps pressing.
4. The left hand withdraws (library).
5. The end state matches the forward skill's start: the peg is held above the socket, the socket is
   home, and the left hand is withdrawn.

Removed from the current SocketPeg: the rack, the peg's source region, pick and place, the 45° pinch
grasp of the socket, the left gripper as an action, and the start curriculum.

## 2. Compatibility with the frozen Method

| Method part | Used as is? | Note |
|---|---|---|
| min_max extractor, signed literals | yes | Pre and effects come from scripted forward rollouts, as before. |
| Goal G = Pre (both signs) | yes | §3.3 |
| Exact planner, minimal formulation, k = 2, upstream preference | yes | The scratch check imports `exact_hole_planner` unchanged (§4). |
| Hole contexts (approach before the hole) | yes | The derived hole start is `tcp_near(socket,left)`. |
| Robust judging (≥ 0.8 true, ≤ 0.2 false) | yes | |
| `hole_reward` (target + fences) | yes | Fences: `grasped(peg,right)`, `in_socket(peg)`, `in_region(socket,home)`, `tcp_near(socket,left)`. |
| Executive (stop when the target robustly holds, ≤ 40 steps, 3 attempts, robust pre-checks, effect checks) | yes | Execution stays sequential, with no parallel actions. |

**What changes is outside the Method:**
- a new domain: registry, library, primitives and reset;
- one action-layer rule: **set-points persist** (§5).

That rule belongs to the domain's arm interface, in the same way that gripper commands already
persist. It should be stated in the paper's description of the domain.

## 3. Minimal design

### 3.1 Predicate registry (6)

| Predicate | Meaning and scoring | Status |
|---|---|---|
| `in_socket(peg)` | The peg's tip is inside the hole. | reused as is |
| `above(peg,socket)` | The peg's tip is above the wall top and its axis is over the hole (xy within about 1 cm). Mutex with `in_socket`. | new, simple geometry |
| `in_region(socket,home)` | The socket is within 20 mm of home (robust within 13 mm). | reused as is |
| `grasped(peg,right)` | min(right fingertips at the peg, both fingers pinching the peg). The same form as the old `secured`. Scored, because it is part of the goal. | new, built from existing code |
| `pressing(socket,left)` | min(the left hand is at the press zone on the wall top, the left hand's downward contact force on the socket is ≥ F*). F* is calibrated in Stage 0 (§7.1). | new |
| `tcp_near(socket,left)` | The left hand is near the socket. Its radius must cover both the hover point and the press pose. | reused |

The robot-relative predicates are `grasped`, `pressing` and `tcp_near`.

**Dropped:**
- `in_region(peg,src)` (no rack);
- `secured(socket,left)`;
- `gripper_open(left)` and `gripper_open(right)`;
- `tcp_near(peg,right)`.

The left gripper stays closed for the whole task and no action changes it, so it needs no
predicate. `grasped(peg,right)` covers the right gripper.

### 3.2 Forward operator (what the extractor should find)

- **Pre:** `grasped(peg,right)`, `above(peg,socket)`, `in_region(socket,home)`, ¬`in_socket(peg)`,
  ¬`pressing(socket,left)`, ¬`tcp_near(socket,left)`.
- **Effects:** `in_socket(peg)`, ¬`above(peg,socket)`, ¬`grasped(peg,right)`.

Each effect's complement is in Pre, as the strict rule requires. Stage 1 must confirm that the
extractor actually finds exactly this set.

### 3.3 Restoration goal

G = Pre. In words:
- the right hand holds the peg above the socket;
- the socket is home;
- the peg is not in the socket;
- the left hand is not pressing and has withdrawn.

### 3.4 Library (4 scripted primitives)

| Action | Pre | Effects | Implementation |
|---|---|---|---|
| `grasp(peg,right)` | `in_socket`, ¬`grasped` | +`grasped` | The first half of the existing `extract`: regrasp 20 mm below the peg's top. |
| `extract(peg,right)` | `grasped`, `in_socket`, **`pressing`** | +`above`, −`in_socket` | The second half of the existing `extract`: a 15 cm vertical lift. |
| `approach(socket,left)` | ¬`tcp_near` | +`tcp_near` | The closed left hand moves to 3 cm above the press point. |
| `withdraw(left)` | `tcp_near` | −`tcp_near`, −`pressing` | The left hand rises and returns to rest. |

Two further domain facts:
- **Mutex:** {`in_socket`, `above`}.
- **Implication:** `pressing` ⇒ `tcp_near(socket,left)`.

`extract` needing `pressing` is the honest precondition. Without a press the socket comes up with
the peg (§7.1). This has the same role that `secured` had in the old `extract`.

## 4. Does the planner select stabilization?

This is the scratch check in `scratch/press_symbolic.py`, run with the frozen planner.

**Start** (where the forward skill ends): `in_socket(peg)`, `in_region(socket,home)`.

**Plan:** `grasp(peg,right) → approach(socket,left) → HOLE[pressing(socket,left)] → extract(peg,right) → withdraw(left)`.
- The cost is (1, 0, 5) and there are no ties.
- Doing grasp and approach in either order reaches the same state at the same cost, so the two
  orders are merged into one plan.

**Hole spec:**
- the hole starts at `tcp_near(socket,left)`;
- it must preserve `grasped(peg,right)`, `in_region(socket,home)`, `in_socket(peg)` and
  `tcp_near(socket,left)`;
- it must make `pressing(socket,left)` true.

**Subset-minimal hole sets:**

| Hole set | Cost | Plan | Verdict |
|---|---|---|---|
| {`above(peg,socket)`} | (1, 0, 2) | grasp → HOLE[above] | **refused by the upstream preference** |
| {`pressing(socket,left)`} | (1, 0, 5) | the plan above | admissible, chosen |

**The upstream preference genuinely decides this.**
- `extract` establishes `above` without needing it, and it needs `pressing`. So `pressing` is
  upstream of `above`.
- {`above`} is refused because a replacement drawn from its upstream literals, {`pressing`}, is
  feasible within k = 2.
- Without the preference, the cost order would pick the direct hole. The right arm would then have
  to learn extraction itself, under a home fence that forbids lifting the socket. That is the same
  pattern as the current SocketPeg, where the direct hole is cheaper too.

> **Correction (2026-12-16), at your request.** The two sentences above, and the matching row in
> §0, equate the refused hole with right-arm-only extraction. That is not what the planner says.
>
> - **What the planner decides.** The hole {`above(peg,socket)`} asks a learned skill to produce
>   `above` after `grasp(peg,right)`. The planner says nothing about which arms that skill
>   controls: that is fixed by the hole environment's action interface, a design choice.
> - **Two different learning problems:**
>   - **Right arm only.** The only actuated arm pulls on a peg held in an unpressed socket, under
>     the home fence. This is probably very hard or impossible: the socket comes up with the peg.
>     It was not tested.
>   - **Both arms.** The skill would have to discover the press *and* the lift together, with a
>     larger action space and a longer horizon. It is plausibly feasible, and it is the "direct"
>     counterpart of the targeted press, like the Drawer's direct baseline.
> - **What the refusal means.** It is a statement about which missing capability the planner
>   isolates (the upstream literal, `pressing`, reusing the library's `extract`). It is not a
>   statement that the alternative cannot be learned. The paper should claim only the former.

**Variant without `above(peg,socket)`.** The choice is the same: {¬`in_socket`} at (1, 0, 2) is
refused, and {`pressing`} is chosen. However, the goal would then no longer say that the peg is held
*above the socket*. I recommend keeping `above`.

**Positive-only goal** (for the signed-literal comparison). G+ plans
`grasp → approach → HOLE[pressing] → extract`, with no `withdraw(left)`. The plan ends with the left
hand still pressing, and the complete goal fails. So the signed-literal comparison stays meaningful
here, and the failure is visible in a video, not only in a predicate.

## 5. Keeping the press during the extraction primitive

**Symbolic side.**
- `pressing` is an ordinary state literal.
- `extract` needs it and does not delete it.
- `withdraw` deletes it.
- The executive checks `pressing` robustly before `extract` starts.
- If the press were lost during the lift, the socket would come up with the peg. The checks after
  `extract` (¬`in_socket`, `above`) and the final goal check (`in_region(socket,home)`) would catch
  it, so a failure cannot pass silently.

**Physical side.** The arms are position-servoed: pd_ee_delta_pos, with a target clipped to 0.1 m
from the measured TCP. A press is therefore a **set-point held below the contact surface**. The
controller pushes in proportion to the gap, about 2 to 3 N per mm in the probe (§7.1). It is a spring,
not a force controller.

In this design:
- The learned skill already acts this way. Its action sets the left target to the measured TCP plus
  action × 2.5 cm, so pushing down sets the target below the surface.
- When the executive stops the learned step (the moment `pressing` robustly holds), the left arm's
  last set-point must **stay in force** while `extract` moves the right arm.

**The library's current hold rule loses it.** `move` and `hold` re-anchor the idle arm's target to
its *measured* position at the start of each motion. For a hand gripping something that is
harmless. For a press, it sets the target onto the surface and the push disappears. The probe
compares the two rules at the same press (§7.1).

**The change:** store each arm's last commanded set-point, in the same way `grip_cmd` stores the
gripper command. The idle arm keeps commanding that set-point, and only a primitive that moves an arm
replaces it.
- The rule is uniform: no primitive needs to know that a press is in progress.
- It is consistent with the symbolic model, in which `extract` preserves `pressing` and `withdraw`
  ends it.
- It should be written in new modules, not in `socket_primitives.py`, so the old SocketPeg results
  stay reproducible.

**A safety bound.** The press force is about k × (set-point lead). Clipping the lead (for example to
15 mm, which is about 30 to 45 N) bounds the force the left arm can apply. Without a clip, the
learned action's scale (2.5 cm per unit) allows a lead of up to 25 mm, which is roughly 50 to 70 N.

## 6. The learning problem compared with the current securing skill

| | Securing by grasping (current) | Pressing (proposed) |
|---|---|---|
| Start | pre-grasp 6 cm back from the grasp point (needed a training-only curriculum in v2) | 3 cm above the press point, after `approach` |
| Action | 4-D: left xyz + gripper | 3-D: left xyz. The gripper stays closed. A 1-D z action is possible but would make the skill trivial; I suggest keeping xyz. |
| Observation | 10-D: margin, offset to grasp point (3), gripper width, two pinch forces, socket shift (3) | 8-D: margin, offset to press point (3), press force, socket shift (3) |
| Contact | a two-finger pinch on a thin wall at 45°; it needs the open → approach → close timing | a one-sided push down on a flat wall top |
| What must be discovered | where to put both fingers, when to close, and that closing must not push the socket | to go down and keep pushing hard enough (the force threshold) |
| Failure modes seen | displacement of the socket, idle collapse (6/8 runs), knocking the peg | probably pressing too lightly; possibly a lateral push (home fence) |
| Reward | unchanged `hole_reward` | unchanged `hole_reward`. It is flat until contact, but contact is about 3 cm (2 to 3 full-scale steps) away. |

**Expected outcome.** SAC should learn this quickly and reliably, with no curriculum.

**Honest caveat.** The skill may be *too* easy. A reviewer could ask why it is learned at all, since
a scripted "go down" does it. My answer is that the experiment's claim is about *which* capability is
missing, the fact that the learned operator is reused, and what the planner and executive do with it.
The difficulty of the RL problem is not the claim. The one non-trivial thing the policy must learn is
to press firmly enough, which is the physically meaningful part. This is the trade-off you asked for,
but it should be stated plainly in the paper.

## 7. Remaining difficulties

### 7.1 Physical

**1. The press must be firm: an off-axis press tips the socket.** The right hand sits above the peg,
so the left hand cannot press at the socket's centre. It presses on the wall top beside the peg,
26 mm off the peg's axis on a 60 mm socket.

The probe on 5 scenes compares set-point depths below the touch point, with set-point hold, and
one firm press under the library's re-anchoring hold:

| Left hand during the 15 cm lift | Press force before the lift | Median force during the lift | Max socket tilt | Max socket rise | Peg out and socket home |
|---|---|---|---|---|---|
| none (first probe) | — | — | — | 146 mm | 0/5: the socket comes up with the peg |
| set-point 2 mm below the touch point | 4.6–5.4 N | 0 N | 21–32° | 51–55 mm | 0/5 |
| 5 mm | 10.4–11.3 N | 0 N | 15–24° | 11–51 mm | 0/5 |
| 8 mm | 16.1–17.0 N | 0–20 N | 1–20° | 0.6–11 mm | 4/5 |
| 12 mm | 24.3–36.7 N | 28–31 N | 0° | 0 mm | **5/5** |
| 16 mm | 42.5–45.4 N | 38–41 N | 0° | 0 mm | **5/5** |
| 12 mm, **re-anchoring hold** (the library's rule) | 24.3–36.7 N | 0 N | 21–24° | 39–41 mm | 0/5 |

All of these are scenes 0–4 of SocketPeg-v1, with the press point 26 mm off the peg's axis on the
−y wall top and the left hand closed. In none of the 30 episodes did the left hand touch the peg or
the right hand. The source files are `scratch/press_tilt_probe.py` and its `.json`. The one-scene
`press_tilt_smoke.json` came from an earlier version of the same script that had only the four
set-point depths.

Reading the table:
- The press works only above roughly 16 to 25 N.
- Below that, the socket pivots about the pressed edge and comes up tilted.
- Under the library's re-anchoring rule, even a firm press is gone by the time the lift starts.

Statics explain this. The socket's weight and the floor can only resist the peg's pull if the press
force lies well inside the footprint. A press near the edge needs a force several times the pull's
excess over the weight, or the socket pivots about the pressed edge. In the failing cases the
socket tilts about 22°.

Consequences:
- **F\*** (the force in `pressing`) must be calibrated in Stage 0 from a press sweep, with a margin
  above the tipping threshold.
- The **press zone** in `pressing` must be fixed, because the needed force depends on where the hand
  presses.
- **Fallback, if the margin across scenes proves thin:** widen the socket's base (a flat foot plate)
  so the press sits further inside the footprint. This is a geometry change and only a fallback.

The earlier single-scene smoke run looked successful at 21 mm off-axis. That result is not valid
evidence: the hand also touched the peg and the right hand (23.5 N).

**2. The hold rule** (§5). Measured in the table: under re-anchoring, the same firm press does not
survive the lift.

**3. Clearance.** At 21 mm off-axis the left hand touched the peg or the right hand. At 26 mm there
was no contact in any probe episode. The usable strip on the −y wall top is about 24 to 30 mm from
the axis. The location part of `pressing` and the approach point must keep the hand in that strip.
The current left-hand orientation (45° down) seems to help clearance.

**4. Force spikes.** At first contact the measured force can spike (88 N in one probe episode). The
executive stops a learned step at the first robust hold, so a spike could hand off a press that is
not yet firm. The `pressing` score should use a force averaged over the control step (its
substeps), or over the last few steps. Stage 0 must show that *robustly pressing at hand-off ⇒
extraction keeps the socket home*. This is the analogue of "securing predicts extraction 200/200".

**5. The reset with the peg in hand.** The new start places the peg in the right hand above the
socket: the right arm's joint angles from inverse kinematics, the peg between the fingers, then
close and settle. The forward rollouts and the restoration check both depend on this start being
repeatable. The deterministic reset of the current env (rebuild per seed) is reused.

**6. Lateral drag: a real problem in the probe.** Even the successful presses ended with the socket
7–11 mm off home (12 mm depth: 7.1–8.5 mm; 16 mm depth: 9.6–10.7 mm). A phase-by-phase trace
(`scratch/press_shift_trace.py`, 5 scenes, 12 mm press) shows where it comes from:

| Phase | Socket shift |
|---|---|
| insertion and regrasp | ≤ 0.3 mm |
| **the press itself** | **+5.6 to +7.0 mm in y**, away from the left arm |
| the lift | +1 to +3 mm more |

The left hand points 45° down, an orientation chosen for the old pinch grasp. Pushing "straight
down" with that hand drags the socket sideways.

This uses most of the 13 mm margin for a robust `in_region(socket,home)`, and the home fence would
punish it. Stage 0 should try a top-down left hand, if the clearance from the right hand allows it,
before anything else. A learned policy could in principle learn to compensate in y, since the socket
shift is in its observation, but the scripted reference should not depend on that.

### 7.2 Symbolic

1. The choice of the hole depends on the upstream preference (§4). That is the point of the
   experiment, but the paper should say so explicitly.
2. `pressing` must be false in every library-reachable state other than after the hole. `approach`
   must hover clearly above the press point. Check this in Stage 1 and Stage 2.
3. `pressing ⇒ tcp_near(socket,left)` requires `tcp_near`'s radius to cover the press pose. Check
   this in Stage 0.
4. `above(peg,socket)` must be robustly true at the forward start and after the 15 cm lift, and
   robustly false while the peg is inserted.
5. The fence-free ablation may show no difference here: a short vertical press rarely breaks a fence.
   We should report whatever it shows, and not expect it to repeat the old result.
6. With `grasped(peg,right)` scored and `holding(peg,right)` gone, there is no longer any unscored
   bookkeeping literal in the domain.

## 8. Reuse of the existing SocketPeg implementation

| Part | Lines now | Reuse |
|---|---|---|
| Method code (planner, extractor, literals, hole reward, SAC setup) | — | **100 %, unchanged** |
| `socket_env.py` (scene, spring-pad socket, 500 Hz physics, contact forces, deterministic reset) | 270 | about 80 %. Drop the rack; add the peg-in-hand reset; keep the socket. |
| `socket_predicates.py` | 214 | about 50 %. Keep `in_socket`, `home`, `tcp_near` and the pinch scoring; add `above`, `grasped`, `pressing`. |
| `socket_primitives.py` | 273 | about 60 %. Keep `move`, `_over`, `_press_down`, `insert` and the halves of `extract`; drop pick, place and the 45° grasp; add persistent set-points. |
| `socket_domain.py` | 82 | rewritten (small) |
| `socket_executive.py` | 161 | about 90 %. Carry the left set-point across steps. |
| `socket_hole_env.py` | 198 | about 70 %. The new start comes from grasp and approach; drop the curriculum. |
| `socket_skill_io.py` | 62 | about 50 %. Rewritten for the 3-D action and 8-D observation. |
| Stage 0–4 and video scripts | 1580 | about 70 % (structure, evaluation, summaries, figures). Stage 0 gates are new. Training uses the v1 script, without the curriculum. |
| Tests | 4 files | The reset and domain tests carry over as patterns. The curriculum tests do not apply. |

**Estimate:** about 400 to 600 new or changed lines, all in new `press_*` modules and scripts. No
existing file needs to change.

## 9. Proposed stages (for your go; nothing started)

**Stage 0: physics and predicate gate.** Scripted only. The criteria are written down before running.

Checks:
- (a) The peg-in-hand reset and the forward insert succeed in 50/50 scenes.
- (b) Without a press, extraction lifts the socket in 50/50 scenes.
- (c) A press sweep (depth or force) finds the threshold, and F\* is chosen with a margin.
- (d) Robustly `pressing` at hand-off ⇒ extraction keeps the socket home (≥ 49/50). Not pressing
  (and a light press) ⇒ it does not.
- (e) Set-point hold vs re-anchoring hold.
- (f) No left-hand contact with the peg or the right hand.
- (g) The left hand's orientation: does a top-down hand remove the sideways drag (§7.1, item 6)
  while keeping clear of the right hand?

If the margin in (c) is thin, report it before changing the socket.

**Stage 1: forward demonstrations → extractor.** Check that Pre and the effects are exactly as in
§3.2.

**Stage 2: plan.** Check:
- the hole is `pressing`;
- the minimal sets and the effect of the upstream preference are reported;
- the G+ plan is reported.

**Stage 3: learning.** 4 main + 4 fence-free SAC seeds, a 60k budget, and no curriculum, under the
frozen protocol: validation at the hand-off and untouched test scenes.

**Stage 4: execution and comparisons.**
- full execution;
- the scripted press as the reference;
- the no-press baseline;
- the positive-only goal;
- extraction of the learned operator and its reintegration.

Then the results, videos and figures.

**Decisions for you:**
1. Keep the current socket and decide by Stage 0's margin (my recommendation), or widen its base
   from the start?
2. Keep `above(peg,socket)` in the registry? I recommend yes.
3. Accept persistent set-points as a domain rule, disclosed in the paper? Without it, the press
   cannot outlast the learned step.
4. Keep the fence-free ablation, knowing it may show no difference? I recommend keeping it, because
   it is cheap.
5. May Stage 0 change the left hand's orientation (45° → top-down) if that removes the sideways
   drag? I recommend yes. The 45° orientation was only chosen for the old pinch grasp.
