# A minimal real-robot experiment: plan (2026-12-11)

**Status:** a plan only, as you asked. Nothing is implemented and no code is changed. The decisions
I need from you are in §8.

## 0. In brief

- **Recommended:** SlidingDrawer on one FR3. It runs the whole pipeline on hardware with the least new
  hardware and the fewest new risks.
- **The skill:** the hole is filled by the policies already trained in simulation. There is no
  learning on the robot.
- **SocketPeg on two FR3s** would be the stronger result, but it carries three additional risks
  (§6). If you want it, a one-day bench test of the clip should come first.
- **Before any robot time:** three checks run in simulation, with no hardware (§5). They tell us
  whether the existing policies can be deployed as they are or must first be retrained on an
  interface the real gripper supports.

## 1. The scientific claim it would support

**Claim.** On a real robot, with no change to the Method:
1. The restoration goal extracted from real executions of the forward skill is the same as in
   simulation.
2. The planner finds the same missing capability from the measured real state, and the library alone
   has no plan.
3. A skill learned only in simulation, for exactly that capability, fills the hole. The executive
   composes it with the real library and checks every contract on real measurements, and the
   complete signed goal is restored.

**What it tests:** whether the only parts that need a real implementation are the interface, that is,
the predicates (measurement) and the library primitives (motion). The planner, extractor, executive
and robust judging stay as they are.

**What it would not support:**
- learning efficiency: nothing is trained on the robot;
- capability selection: no refused hole is run;
- statistical comparisons: about 20 trials per condition, reported descriptively.

## 2. The experiment: SlidingDrawer, one FR3

Each trial is: the drawer starts open (120–180 mm, as in simulation); the forward skill push_close
shuts it; then the inverse.

| Stage | What | Trials | Pass mark |
|---|---|---|---|
| R1 | **Predicate calibration** on hardware, like Stage 0 in simulation: the opening against a ruler; the standoff; the scripted grasp and pull | 10 | each predicate robust in the expected direction in 10/10; then the thresholds are frozen |
| R2 | **Extraction** from real forward executions | 10 | the goal equals the simulated one: drawer_open, ¬drawer_closed, ¬at_handle_standoff, ¬handle_grasped |
| R3 | **Planning** from each trial's measured state | every trial | approach_handle → HOLE[handle_grasped] → pull_open; library alone: no plan |
| R4 | **Execution:** the learned grasp, 4 simulation seeds × 5 trials (all four, so no seed is hand-picked) | 20 | complete goal, judged robustly |
| R4 | **The scripted grasp as reference** | 10 | separates failures of the policy from failures of the library or perception |
| R4 | **Library only** | 3 | expected: no plan; the library steps run to show where they stop |
| R5 (optional) | **Reuse:** extract the learned operator from R4's executions, replan with no hole, and run | 10 | the extracted effects contain handle_grasped; complete goal |

**Recorded in every trial:**
- the predicate scores at every control step;
- the executive's model-versus-world differences;
- grasp attempts, time, and video.

**Robot time:** roughly 1–2 min per trial and about 60 trials, so 2–3 hours, plus calibration.

## 3. Requirements

### Hardware

| Item | Need | Note |
|---|---|---|
| Robot | one FR3 with the Franka Hand; a real-time PC with FCI | one of your two arms |
| Drawer | a small cabinet with one drawer on low-friction slides, at least 15 cm of travel, fixed to the table | simulation: inner size 25 × 24 × 10 cm, opening to about 147 mm |
| Handle | a rigid vertical fin, about 50 × 12 × 40 mm, high-friction surface | as in simulation (`drawer_env.py`); 3D-printed or aluminium |
| Camera | one fixed RGB or RGB-D camera that sees the drawer front and cabinet | e.g. a RealSense; whatever the lab has |
| Markers | AprilTags: one on the cabinet, one on the drawer front | |
| Safety | the FR3's collision thresholds, workspace limits, an operator at the stop button | |

### Perception: what each predicate needs on hardware

| Predicate | Simulation measures | Real measurement |
|---|---|---|
| drawer_open, drawer_closed | the drawer's opening | the distance between the two tags along the slide. Thresholds: 0.8 at 7 mm (closed) and 94 mm (open), so a few mm of error is enough |
| at_handle_standoff | the TCP against a point 5 cm above the grasp point | TCP from the FR3's kinematics; grasp point from the cabinet tag plus the opening plus a measured offset |
| handle_grasped | the TCP's distance from the grasp point, **and the weaker finger's pinch force** | the distance as above. **The Franka Hand does not measure finger forces.** Substitute: the gripper's grasp report (the width stopped at the fin's 12 mm while closing with a set force) |

**Calibration:**
- camera to robot: a tag on the flange, or by touching tag corners with the TCP;
- the handle's offset from the cabinet tag: measured once.

### Control

| Simulation | Real FR3 |
|---|---|
| the library primitives: Cartesian motions with the fingers down | Cartesian motions through libfranka (directly, or a wrapper such as franky or franka_ros2) |
| the learned skill's action: Δxyz at 20 Hz, at most about 1 cm per step, orientation fixed | a Cartesian impedance controller tracking a target updated at 20 Hz |
| **the gripper command: continuous in [−1, 1] at 20 Hz** | **the Franka Hand takes blocking move and grasp commands**, so it cannot follow a continuous command at 20 Hz. Substitute: a threshold on the command, with hysteresis, mapped to grasp and open |
| contact forces, from the simulator | the FR3 reflexes must allow pushing the drawer shut and pulling it open without stopping |

## 4. What stays the same and what gets a real implementation

**Unchanged:** the planner, the extractor, the executive, robust judging, the restoration goal's
form, the hole spec, and the policies (if §5 passes).

**Real implementations of the domain's interface:**
- the four predicates' measurements;
- the four library primitives;
- the policy's observation and action adapters.

**Recalibrated, as in any new scene:** the predicate thresholds, in R1, frozen before R2.
**To report:** each substitute, the handle_grasped evidence and the gripper mapping.

## 5. Checks in simulation first: no hardware, about a day

Each check runs the 4 existing Drawer policies on Round 2's Stage 4 scenes, with one real-world
limitation imposed in simulation:

1. **Pinch force, observed.** The policy's two pinch-force inputs are replaced by what the real gripper
   can report: the set grasp force once a grasp is detected, otherwise 0. handle_grasped is judged
   with the same substitute.
2. **The gripper.** The command is thresholded, and the fingers move at the real hand's speed, with a
   delay before they respond.
3. **Perception noise.** The grasp point and opening are offset by a few mm, about what tag
   calibration gives.

**Decision rule:**
- if every policy still restores the goal in at least 18/20 under all three checks together, deploy
  them as they are;
- if not, retrain 4 seeds in simulation with the real interface: the gripper width plus a grasp flag,
  and a binary gripper with a delay. About 1 hour of training, plus Stage 4 in simulation.
  - This changes the Drawer skill's interface, not the Method.
  - It is the one piece of environment development I would call essential for the real robot.

## 6. Principal risks

| Risk | Why | What we do about it |
|---|---|---|
| **Grasp sensing** | handle_grasped and the policy both use finger forces the Franka Hand cannot measure | §5 check 1; the gripper's grasp report as the substitute; retrain if needed |
| **Gripper actuation** | continuous 20 Hz control in simulation; blocking commands on the robot | §5 check 2; threshold with hysteresis |
| **Real contact** | the fin's friction, the slides and the handle's stiffness differ from simulation, so the pull may slip | build the fin as in simulation; the executive retries up to 3 times; the scripted reference separates the causes |
| **Calibration and perception** | the standoff tolerance is about 2 cm and the grasp reach 4 cm, so errors over about 5 mm matter | §5 check 3; R1 before any result |
| **Safety reflexes** | pushing the drawer shut can trigger the FR3's collision reflex | set the thresholds in R1; the operator at the stop button |
| **Time** | the stack (control bridge, gripper, tags, calibration, predicates, primitives) is the bulk of the work | keep to one task and one arm. Roughly 1–2 weeks of building by someone who knows the FR3, then 2–3 days of experiments |

## 7. The bimanual alternative: SocketPeg on two FR3s

It would show the paper's most distinctive case on hardware, with capability selection decisive
against cost. Beyond §3, it needs:
- **a spring-clip socket, built to the simulated values:** 0.4 kg, clip retention about 10 N, a
  rounded peg 20 × 20 × 120 mm, a rack;
- **the two arms calibrated to each other to about 2 mm,** for insertion into a 24 × 44 mm hole;
- **perception:**
  - in_socket(peg), from the right hand's kinematics while it holds the peg: the tip inside the
    socket is hidden from a camera;
  - the socket's home, from a tag;
- **secured(socket,left):** it needs two finger forces of at least 6 N; the same substitute as
  handle_grasped.

**Additional risks:**
1. **The premise has to hold physically.** An unsecured extraction must lift the real socket, and a
   secured one must not. If the clip does not grip, no hole is needed and the experiment says nothing.
   - In simulation this premise depended on solver settings (§3.2 of `BIMANUAL_DRAFT.md`).
   - A **bench test** comes first: pull the peg by hand with a spring scale, unsecured and held, 10
     times each.
2. **The learned securing skill also commands its gripper continuously.** Its observation includes
   both pinch forces, so §5's checks apply in full.
3. **Two-arm insertion accuracy and two-robot safety.**

**My recommendation:** do the Drawer first. Consider SocketPeg only if the Drawer runs cleanly, the
bench test passes and the time is there. It is also why the simulated layout should match your FR3
arrangement: it keeps that option open.

## 8. Decisions needed from you

1. **The task:** SlidingDrawer (recommended), or SocketPeg after a bench test.
2. **The checks of §5:** do I run them now? They are simulation only, about a day, with no hardware
   code.
3. **The hardware:** which camera, and whether a drawer unit and the fin handle can be made, or
   bought and fitted.
4. **The software:** who builds the FR3 stack, and on which interface (libfranka directly, franky, or
   franka_ros2).
5. **R5, reuse on hardware:** include it, or leave it out.
