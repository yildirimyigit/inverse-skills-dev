# SocketPeg Stage 3 under the frozen protocol: the securing skill was not learned (2026-12-11)

**In short:**
- Under the frozen protocol (PROTOCOL.md), all 4 main seeds fail Stage 3: the skill's contract at
  the stop is **0% at every checkpoint**, and 0/50 on the test scenes.
- One seed learned to secure the socket, but it shoves the socket off home while doing so.
- **The cause is the protocol's start state, not the Method.** From the handoff, random exploration
  never sees any reward; from within about 15 mm of the grasp point it almost always does.
- A decision is needed (§4). I recommend a start-state curriculum during training only, as Stow's
  approved protocol has. Validation, test and Stage 4 stay unchanged.

**Records:**
- `T_training/with_fences_seed*/summary.json` (checkpoints local);
- `E_stage4/stage4_scripted.json`;
- `diagnostics/exploration_probe.{py,json}`.

## 1. Results of the frozen protocol

| Seed | Validation: target reached at the stop | Validation C_exec, every checkpoint | Selected (earliest among equals) | Test C_exec (1000–1049) |
|---|---|---|---|---|
| 0 | 0/20 at every checkpoint; the hand touches the socket from 20k (largest shift 6–10 mm) | 0% | 2,500 | 0/50 |
| 1 | 0/20 at every checkpoint; first touch at 25k | 0% | 2,500 | 0/50 |
| 2 | 0/20 at every checkpoint; touches at 15k and 22.5k | 0% | 2,500 | 0/50 |
| 3 | **20/20 from 17,500** (in 6–8 steps) | 0%: in 20/20 the socket is off home at the stop | 2,500 | 0/50 |

- **Seed 3's failure is one fence, in_region(socket,home).** Where the skill stops, the socket is
  23–33 mm off home (median score 0.07–0.34; robustly home needs ≤ 13.1 mm). The peg stays robustly
  in the socket throughout.
  - Robust breaches during execution (≥ 26.9 mm) at the checkpoints from 17.5k on: 20, 0, 0, 18, 17
    and 1 of 20.
- **What selection did:** with every checkpoint at 0%, the frozen rule (the highest C_exec, the
  earliest among equals) selects the 2,500-interaction checkpoint in all four runs, a policy that
  does not touch the socket.
- The saved checkpoints reproduce their validation records exactly, and all 50 test handoffs are
  valid.

**The scripted references, on the same test scenes** (`E_stage4/stage4_scripted.json`):

| Condition | Complete goal, robust (Boolean) | G+ | Concealed |
|---|---|---|---|
| The scripted securing grasp in the library | **50/50** (50) | 50 | 0 |
| The same, positive-only plan (P4 A2) | **1/50** (1) | 50 | **49** |
| Library only | 0/50: no plan in 50/50; the steps without the hole stop at extract's precondition | 0 | 0 |

- **The scripted grasp:** extraction succeeded after every accepted securing, 50/50.
- **The positive-only plan:**
  - the 49 concealed scenes leave the right hand at the peg, ¬tcp_near(peg,right) unmet, exactly as
    the planner predicted (P4 A1);
  - in scene 1017 the hand happened to end farther than 57 mm from the peg's grasp point, so the
    complete goal held there by chance.

## 2. Why: the reward is flat from the handoff

**The securing reward is the frozen `hole_reward`:** 2V(secured) − 1, plus the fence terms.
- **The secured score:** its margin is the smaller of a distance term, (25 mm − d)/5 mm, and a pinch
  term, (weaker finger − 5 N)/1.5 N (BIMANUAL_DRAFT §3.5).
- **With the fingers not pressing the socket,** the pinch term is −3.3. So the score stays at 0.001
  anywhere within about 42 mm of the grasp point, and the reward is about −1 everywhere until both
  fingers squeeze the socket's wall.
- **The handoff:** the approach leaves the hand 60 mm back along the 45° approach line.

**The diagnostic** (`diagnostics/exploration_probe.json`): 40 uniformly random actions, the
exploration SAC starts with, from points along the approach line; 8 training scenes per row.

| Start, back from the grasp point | Episodes reaching a secured score ≥ 0.8 (≥ 0.2) | Closest approach |
|---|---|---|
| 0 mm | 8/8 (8/8) | 0 mm |
| 15 mm | 7/8 (8/8) | 3 mm |
| 30 mm | 1/8 (4/8) | 16 mm |
| 45 mm | 0/8 (0/8) | 31 mm |
| **60 mm, the frozen handoff** | **0/8 (0/8)** | 34 mm |

**Why Drawer and Stow learned under the same Method:**
- **Drawer:** its grasp predicate scores 0.5 at 40 mm. Descending onto the fin with the fingers open
  puts the fin between them, so closing at almost any height gives a pinch.
- **Stow:** its approved training protocol includes a start-state curriculum. It starts episodes
  seated on the cube and loosens the seat as training proceeds, "so the first episodes see reward
  gradient immediately" (`stow_hole_env.py`).

**Seed 3's fence breach.**
- **The trade-off in the reward:** securing raises the target term from −1 to +1, while a broken
  fence costs at most 1 per step. So securing while shoving the socket still earns more than not
  securing.
- A grip that leaves the socket home earns more again, but the policy had not found it within
  30,000 interactions.
- This is the reward working as designed: it orders states (no optimality claim). The finite
  budget left the policy at the first ordering it found.

**What the protocol should have checked before freezing:** a random-exploration reference. Drawer's
training script recorded one; SocketPeg's protocol did not. That is my omission.

## 3. What is still running under the frozen protocol

Every approved step continues, so the frozen record is complete whatever you decide:
- the 4 "target only" runs (P4 B), training now;
- then, automatically, Stage 4 for all 8 runs, and the complete-restoration curves of the 4 main
  runs.
- **Expected:** the selected checkpoints do not touch the socket, so these will mostly show 0. Seed 3's
  curve will show whether its securing checkpoints restore anything with the socket off home.

## 4. Decision needed

| Option | What changes | Cost | Assessment |
|---|---|---|---|
| **A. Report the frozen result as final** | nothing | none | Honest, but SocketPeg then has no learned skill. Its evidence stays symbolic plus the scripted reference, and the P4 B ablation cannot be read: no condition learns |
| **B. A start-state curriculum during training (recommended)** | training episodes only. The left hand starts on the approach line d mm back from the grasp point, gripper open, with d uniform in [0, d_max]. d_max grows linearly from 0 to 60 mm (the real handoff) over the first half of training, then stays at 60. Validation, test, selection, Stage 4, the reward, the fences, the observation, the action and the horizon are unchanged | an option in the hole environment with a test; 8 runs at 60,000 interactions (about 70 min per batch of 4, so about 2.5 h), then Stage 4 (about 2 h) | follows Stow's approved precedent; changes no part of the Method; the diagnostic shows it gives a reward signal from the first episodes |
| C. A larger budget only | 30k → e.g. 150k | about 2.5 h per batch | not recommended: in 3 of 4 seeds the reward never appeared in 30k, and nothing makes it more likely later |
| D. Change the predicate or the reward | the secured margin, or extra shaping | — | not recommended: it reopens the frozen Method |

**Details of B, to fix before any run:**
1. **The budget: 60,000 interactions, with the curriculum over the first 30,000.**
   - Seed 3 needed 17,500 just to discover the grip, and then still had to learn to leave the socket
     home.
   - Stow's curriculum spanned half its budget, 60,000 of 120,000.
   - Keeping 30,000 is possible, but it would leave about 15,000 after the curriculum.
2. **Validation every 5,000 interactions** (12 checkpoints, as now), so the validation cost stays
   the same.
3. **Both reward conditions use the same revised protocol,** so P4 B still compares exactly one
   difference.
4. **Reporting:**
   - the frozen protocol's results above stay as they are and are reported as the first attempt;
   - the curriculum is stated as part of the training protocol, as it is for Stow.

## 5. Addendum (2026-12-11): the first attempt completed and archived

Every approved run and evaluation of the frozen protocol ran to the end. You approved option B the
same day; the second attempt is `v2_curriculum/`.

**Records:**
- `T_training/` (8 runs);
- `E_stage4/stage4_*.json`;
- `E_curves/curve_with_fences_seed*.json`;
- `results.json` (`summarize.py`).

**Stage 3, test scenes 1000–1049** (C_exec: target and fences robustly at the stop):

| Run | Selected | Validation C_exec | Test C_exec | Fence broken at the stop | Largest socket shift |
|---|---|---|---|---|---|
| with fences, seeds 0–3 | 2,500, all four | 0 | 0/50, all four | 0 | 0.9 mm |
| target only, seed 0 | 30,000 | 1.00 | **50/50** | 0 | 9.8 mm |
| target only, seed 1 | 17,500 | 0.15 | 8/50 | 37 | 106 mm |
| target only, seed 2 | 30,000 | 0.50 | 24/50 | 0 | 21 mm |
| target only, seed 3 | 25,000 | 0.70 | 38/50 | 11 | 97 mm |

**Stage 4 "full", the complete goal, robust (Boolean):**

| Runs | Complete goal |
|---|---|
| with fences | 0/50 for all four, in every condition: the selected policies never touch the socket |
| target only | **50/50** (50), 0/50 (1), 9/50 (46), 36/50 (37) |
| scripted reference | 50/50 |

**The fence-free result, stated plainly because it does not favour the method:**
- under the first protocol, removing the fence terms let 3 of 4 seeds learn a usable securing skill,
  and one restores 50/50;
- with the fence terms, none did.

**Why, as far as the records show:**
- the fence penalty punishes the contact that discovering the grip requires (pushing the socket);
- the fence-free policies discovered it by pushing hard: during training, validation shifts of
  70–124 mm.

**But fence-free learning was unstable:** validation C_exec jumped between checkpoints (seed 0: 0.3,
0, 1.0; seed 3: 0.7, 0, 0). Two of its four selected policies break the home fence robustly, in 37
and 11 of 50 test scenes.

**Does secured predict extraction? Flagged, as §3.7 requires.** Of the learned grips the executive
accepted, these were robustly secured with the socket still robustly home when securing ended:

| Fence-free seed | Such grips | Extraction succeeded (peg out, socket robustly home) |
|---|---|---|
| 0 | 50 | 50 |
| 3 | 38 | 38 |
| 2 | 24 | 9 |
| 1 | 8 | 1 |

- **Seed 2's 15 failures are displacement at the fence's edge,** not a failed grip:
  - securing pushed the socket about 12 mm (the robust limit is 13.1 mm);
  - after extraction the home score is 0.75–0.80;
  - the peg is out in every one.
- **Seed 1's 7 failures are real mispredictions:**
  - the grip ended just robustly secured (0.80–0.92);
  - extraction then pulled the socket away with the peg still inside it (home 0.00, peg in socket
    0.91–0.97).
  - Stage 0's scripted grips never did this (153/153). So for learned grips at the threshold,
    `secured` can over-predict. The second attempt records the same check.
