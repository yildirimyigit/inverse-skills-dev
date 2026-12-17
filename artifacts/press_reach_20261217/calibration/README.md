# Calibration record (2026-12-17, before the freeze)

These are scratch scripts, kept exactly as they ran, with their outputs. They chose the waiting pose and
the learned skill's interface (PROTOCOL.md §1, §3). They are not gates or results.

**Scenes:** debugging scenes 8000–8004 (probes) and calibration scenes 8010–8029 (the exploration study).
No evaluation scene was used.

| File | What |
|---|---|
| `geometry.py` | the left arm's bounding boxes around its TCP at the 5 mm hover (scene 6000): link6 reaches 45 mm toward the plate, the hand 32 mm, the fingers 11 mm; 104 mm either side along x |
| `probe1.py`, `probe1_8000.txt`–`probe1_8004.txt` | the waiting pose 165 mm back: the clearance; the unsupported lift from it against the hand at rest, with every substep's left arm–socket contact; the scripted slide and 8 mm press |
| `kinematic_explore.py`, `kinematic_repeat.py` | a kinematic toy of random exploration, used only to choose which candidates to simulate. It overestimated the rates (it has no lag in the arm, no fences and no collisions). |
| `explore2.py`, `explore2_K*_8010-8029.jsonl`, `summarize2.py` | the exploration study in simulation, 200 episodes per candidate. The table in PROTOCOL.md §3 is computed from these files. |
| `slide_diag.py` | the scripted slide makes no contact. The 3.4 mm sideways shift in the pilot (scene 8000) happens when the hand presses at the press point: SocketPress's own press primitive, unchanged. |

**About `explore2.py`'s history:**
- K0–K4 ran with the first version, which had no hold and no set-point limit. It is the current file with
  `hold = 1` and no limit; those lines were added afterwards.
- The first launch crashed on a JSON type (numpy integers in the fence counts) before writing results,
  and was fixed and relaunched.
- K5–K7's first launch crashed at once on a name clash (the held action and a loop variable) and was
  fixed and relaunched.
- K8 was defined but never run.
- **The `tcp_near` fence:** the study computed it with the 20 cm radius inline (`near_score`), because
  `press_reach.py` did not exist yet. The other fences were read from SocketPress's registry, which they
  share with `press_reach.registry`.
