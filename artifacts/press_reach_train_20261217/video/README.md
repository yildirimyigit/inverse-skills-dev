# SocketPress reaching handoff, option A: videos (local only; not in git)

Made by `scripts/press_reach_learned_video.py` on test scene 9200, the choice fixed in PROTOCOL.md §8
before any result:

```
PYTHONNOUSERSITE=1 PYTHONPATH=scripts python scripts/press_reach_learned_video.py \
  --main artifacts/press_reach_train_20261217/A/with_fences_seed0_1797535165 \
  --fence-free artifacts/press_reach_train_20261217/A/fence_free_seed0_1797576298 \
  --out-dir artifacts/press_reach_train_20261217/video --option A \
  --records artifacts/press_reach_train_20261217/A/stage4/{with_fences_seed0,fence_free_seed0}.json \
            artifacts/press_reach_train_20261217/stage4/references_{scripted,baselines}.json
```

Its output is in `logs/video_a.log`, which stays local.

| File | SHA-256 | What |
|---|---|---|
| `learned_forward_inverse_seed9200.mp4` | `e331fad88afd1b3ee49191f3df54282d80b5e22b958fc3124cef29a14bee1585` | 15.6 s, 640×480, 20 fps. From the reset, with the peg in the right hand: the forward skill (SCRIPTED); then the planned inverse run by the press executive, `grasp → approach → LEARNED press → extract → withdraw`; then the forward skill again. The press is the main run's (with fences), SAC seed 0, selected checkpoint (225,000 decisions). |
| `learned_forward_inverse_seed9200_sheet.png` | `e0703ed40a8581d05ae57683e0584af6e3c7c4c709f27cdc20f3e672927bc873` | one still at the end of each step |
| `comparison_seed9200.mp4` | `502be1f4babe9c78556b04dc8d1e3cecf49363cd3fd1adbc99736971780660f5` | 7.3 s, 1920×960, 20 fps, a 2×3 grid (the sixth cell blank), from the handoff. Each panel shows its skill, then the lift at half speed; the lifts start together. |
| `comparison_seed9200_sheet.png` | `762f9a7740858bf911d9bbcc8cba130299c6b990518b466fc126940f8d15fea3` | each panel at its largest rise |

The five comparison panels:
- **top left:** SCRIPTED, unsupported extraction, the left hand at rest;
- **top middle:** SCRIPTED, the left hand at the waiting pose outside the plate, no skill;
- **top right:** SCRIPTED, the slide and 8 mm press from the waiting pose;
- **bottom left:** LEARNED, the main run's press (with fences), SAC seed 0, checkpoint 225,000;
- **bottom middle:** LEARNED, the fence-free run's press, SAC seed 0, checkpoint 25,000.

**What every frame shows:** whether it is LEARNED or SCRIPTED; which arm acts and what the other does;
the six predicate scores, in green once robustly true (`tcp_near` is the 20 cm vicinity); the press
force that `pressing` reads; the left arm–socket contact force; the socket's rise (and its largest in
the current step), sideways shift and tilt; the left arm's clearance from the plate's footprint.

**Checked against the Stage 4 records of scene 9200** (from the log):

| | Video | Record |
|---|---|---|
| Learned run (video 1) | complete goal met; rise 0.0 mm (stabilized); forward again | `with_fences_seed0.json` "full": complete goal met; rise 0.0 mm |
| Unsupported | rise 147.27 mm | `references_baselines.json` "unsupported": 147.27 mm |
| Waiting pose, no skill | rise 147.27 mm | `references_baselines.json` "waiting_only": 147.27 mm |
| Scripted press | rise 0.0 mm | `references_scripted.json` "scripted": 0.0 mm |
| Learned, main | rise 0.0 mm | `with_fences_seed0.json` "full": 0.0 mm |
| Learned, fence-free | rise 0.71 mm | `fence_free_seed0.json` "full": 0.71 mm, complete goal not met |

**The fence-free panel shows the home/extraction mismatch** (REPORT §6). On this scene the fence-free
press ends with its contract met: every fence robustly held, `in_region(socket,home)` 0.90 with the socket
8.0 mm from home. The socket stays down during the lift, but it is dragged further sideways (11.8 mm at the
largest rise), the peg does not come out above the socket (`above(peg,socket)` 0.24), and the executive
stops at `extract` after its retries.
