# Execution videos for the RA-L manuscript (2026-12-12)

One representative episode per task, each through the final pipeline: the exact planner, the
min_max extractor, signed literals and robust judging. The videos are local, not in Git; the
checksums below identify them.

**How each scene was chosen.** The first scene of each task's final Stage 4 evaluation set, with the
first SAC seed that passes. No scene was picked for looking good.

**Checked against the evaluation.** Each video replays a recorded evaluation episode of the same
scene and policy, and each was compared with that record. The comparison covers the plan, every
step's outcome and attempts, and that the forward skill needed no re-roll. All match.
- Drawer: the same final opening (147.1 mm) and 42 inverse control steps.
- Each log in `logs/` ends with its comparison.

| Video | Task, condition | Policy | Record it matches | Length | sha256 |
|---|---|---|---|---|---|
| `stow_stage4_seed5000.mp4` | StowCube, scene 5000: full plan, then library only, then without the interference model | Round 2 Stow policy (`round2_20261112/R1_training/stow/1794476593/sac_hole_best`) | `round2_20261112/R2_stage4/stow_stage4.json`: goal met / not met / not met | 49.8 s | `87c0837ca79d3bdc7e8ee8576d37209e0a13bdb01f5611c7bb19bb6ab8dfcc12` |
| `drawer_stage4_seed2000.mp4` | SlidingDrawer, scene 2000: full plan | Round 2 targeted grasp, SAC seed 0 (`R1_training/drawer/seed0_1794476593/sac_hole_best`) | `round2_20261112/R2_stage4/drawer_stage4.json`: restored | 12.7 s | `bbb401948c71a20832c6056be52aadc2797b32aee7733a86b0ec61358dba752a` |
| `socketpeg_full_seed4000.mp4` | SocketPeg, test scene 4000: full plan | v2 main run, SAC seed 1, `ckpt_50000` (selected) | `socketpeg_20261211/v2_curriculum/E_stage4/stage4_with_fences_seed1.json`: complete goal met | 39.9 s | `f68cd69e1b5ae509fad1909292304387bd4ce5da9c9ee6b5ec3b26d7a3eeedd3` |
| `socketpeg_scripted_seed4000.mp4` | SocketPeg, scene 4000: the scripted securing grasp (reference) | none | `.../E_stage4/stage4_scripted.json`: complete goal met | 41.8 s | `7a6e334810943b0b2719f6a22ce07c9ee99f075f0b0109db58ae6ae13ff8402c` |
| `socketpeg_unsecured_seed4000.mp4` | SocketPeg, scene 4000: extraction without securing, why the hole exists | none | not an evaluated condition (Stage 0 part B); the socket ends 139 mm off home | 26.1 s | `a40e08ce01567d4471dc90afa6f249352b8ab9ea50a4169b0c01ff9113c2e24c` |

**What is on screen.**
- **Caption:** what is running, and whether each step is the library's or the learned policy's.
- **Stow:** a panel with the signed goal literals, green once robustly held.
- **Drawer and SocketPeg:** every predicate's score, green at ≥ 0.8.
- **SocketPeg also shows** the socket's shift from home and the left fingers' pinch forces.

The `*_sheet.png` and `*.png` files are stills from the same runs.

**Scripts:**
- `scripts/stow_stage4_video.py`, updated 2026-12-12 to follow `stow_stage4_execute.py`:
  - the Stage 2 measured start, and the evaluation's forward check;
  - the policy passed as the executive's learned skill for its signed target;
  - the signed goal panel, and the comparison with the record.
- `scripts/drawer_stage4_video.py`: the learned policy keyed by its signed target, as the current
  executive expects.
- `scripts/socket_stage4_video.py`:
  - `--checkpoint`, for the selected checkpoint;
  - the policy on CUDA, as in the evaluation;
  - the re-roll check.

**Kept aside:** `superseded_caption_overlap/` holds the first Stow render (the same episode). In it,
the goal panel's last row overlapped the caption; the panel was moved up.

**The commands** (from the repository root, with `PYTHONNOUSERSITE=1`):
```
python scripts/stow_stage4_video.py artifacts/round2_20261112/R1_training/stow/1794476593/sac_hole_best --seed 5000 \
  --operator artifacts/signed_literals_20261111/E1_stage1/stow_stage1_operator.json \
  --spec artifacts/signed_literals_20261111/E2_stage2/stow_hole_spec.json \
  --plan artifacts/signed_literals_20261111/E2_stage2/stow_stage2_plan.json \
  --evaluation artifacts/round2_20261112/R2_stage4/stow_stage4.json --out-dir artifacts/manuscript_20261210/videos
python scripts/drawer_stage4_video.py --seed 2000 --run artifacts/round2_20261112/R1_training/drawer/seed0_1794476593 \
  --operator artifacts/signed_literals_20261111/E1_stage1/drawer_stage1_operator.json \
  --spec artifacts/signed_literals_20261111/E2_stage2/drawer_hole_spec.json \
  --evaluation artifacts/round2_20261112/R2_stage4/drawer_stage4.json --out-dir artifacts/manuscript_20261210/videos
python scripts/socket_stage4_video.py full --run artifacts/socketpeg_20261211/v2_curriculum/T_training/with_fences_seed1_1797012249 \
  --checkpoint ckpt_50000 --seed 4000 --evaluation artifacts/socketpeg_20261211/v2_curriculum/E_stage4/stage4_with_fences_seed1.json \
  --out-dir artifacts/manuscript_20261210/videos
python scripts/socket_stage4_video.py scripted --seed 4000 \
  --evaluation artifacts/socketpeg_20261211/v2_curriculum/E_stage4/stage4_scripted.json --out-dir artifacts/manuscript_20261210/videos
python scripts/socket_stage4_video.py unsecured --seed 4000 --out-dir artifacts/manuscript_20261210/videos
```
