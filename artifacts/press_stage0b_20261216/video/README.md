# Stage 0b video: the complete scripted forward and inverse

`socketpress_scripted_seed6300.mp4` (17.1 s, 341 frames at 20 fps, 640 × 480) shows evaluation
scene 6300. It plays E2's sequence:
- **the forward skill:** insert the peg, open, rise;
- **the inverse, from the library:** grasp(peg,right) and approach(socket,left), then the scripted
  8 mm reference press standing in for the missing skill, then extract(peg,right) with the left
  hand still pressing, then withdraw(left);
- **the forward skill again,** from the restored state.

**What is on screen:**
- the caption names the running step;
- below it, the six predicate scores, green once robustly true (≥ 0.8);
- the last line shows the left hand's press force (as `pressing` reads it, over 3 steps), and the
  socket's rise and sideways shift from home.

**Checked against the evaluation.** The filmed run was compared with E2's record of the same scene
(`../evaluation/E12.json`): restored, a rise of 0.0 mm during `extract`, and the forward skill
working again. They match. The script prints the comparison.

`socketpress_scripted_seed6300_sheet.png` holds one still per step.

The video and the sheet stay local, not in Git. Their checksums identify them:

| File | sha256 |
|---|---|
| `socketpress_scripted_seed6300.mp4` | `b2ad81132af8d86e837b23416da6e5f2c757eaad03e8a81733583ea40d8a219f` |
| `socketpress_scripted_seed6300_sheet.png` | `2ec081fc8c470aa968b9b38f1aecb792aa71d90312cf5931bc6ac87d251811cb` |

Command, from the repository root, after the evaluation:

    PYTHONNOUSERSITE=1 python scripts/press_stage0b_video.py --seed 6300
